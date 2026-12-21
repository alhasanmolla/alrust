// SPDX-License-Identifier: MIT OR Apache-2.0
//! Element-wise recurrences against plain float64 loops and finite differences.

use alrust_core::scan::{
    Lanes, complex_scan_backward, complex_scan_columns_backward, complex_scan_columns_forward,
    complex_scan_forward, linear_scan_backward, linear_scan_forward,
};

fn lcg(seed: u64, len: usize, lo: f64, hi: f64) -> Vec<f64> {
    let mut s = seed;
    (0..len)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            lo + (hi - lo) * ((s >> 11) as f64 / (1u64 << 53) as f64)
        })
        .collect()
}

/// For each step, (first value of the step, number of rows); rows continue across steps.
fn rows(bs: &[usize]) -> Vec<usize> {
    let mut off = vec![0];
    for &b in bs {
        off.push(off.last().unwrap() + b);
    }
    off
}

/// The recurrence `step(prev, t, row, column) -> new` run one value at a time, as a reference.
/// Returns all states and the final state of every sequence.
fn reference(
    bs: &[usize],
    w: usize,
    h0: &[f64],
    step: impl Fn(f64, usize, usize) -> f64,
) -> (Vec<f64>, Vec<f64>) {
    let off = rows(bs);
    let mut h = vec![0.0; off[bs.len()] * w];
    let mut last = h0.to_vec();
    for (t, &b) in bs.iter().enumerate() {
        for r in 0..b {
            for j in 0..w {
                let idx = (off[t] + r) * w + j;
                let v = step(last[r * w + j], idx, j);
                h[idx] = v;
                last[r * w + j] = v;
            }
        }
    }
    (h, last)
}

/// sum(h * gy) + sum(h_n * gn): a scalar loss whose gradient is (gy, gn).
fn loss(h: &[f64], hn: &[f64], gy: &[f64], gn: &[f64]) -> f64 {
    h.iter().zip(gy).map(|(a, b)| a * b).sum::<f64>()
        + hn.iter().zip(gn).map(|(a, b)| a * b).sum::<f64>()
}

/// Central differences of `f` with respect to every value of `x`.
fn numeric(x: &[f64], f: impl Fn(&[f64]) -> f64) -> Vec<f64> {
    let eps = 1e-6;
    (0..x.len())
        .map(|i| {
            let (mut p, mut m) = (x.to_vec(), x.to_vec());
            p[i] += eps;
            m[i] -= eps;
            (f(&p) - f(&m)) / (2.0 * eps)
        })
        .collect()
}

fn close(got: &[f64], want: &[f64], tol: f64, what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!(
            (g - w).abs() <= tol * (1.0 + w.abs()),
            "{what}[{i}]: {g} vs {w}"
        );
    }
}

const PACKED: [usize; 5] = [4, 4, 3, 1, 1];

#[test]
fn linear_scan_matches_reference_and_finite_differences() {
    for bs in [&PACKED[..], &[3, 3, 3][..], &[1][..]] {
        let w = 5;
        let lanes = Lanes::new(bs, w).unwrap();
        let (n, s) = (lanes.tokens() * w, bs[0] * w);
        let a = lcg(1, n, -1.2, 1.2);
        let b = lcg(2, n, -1.0, 1.0);
        let h0 = lcg(3, s, -1.0, 1.0);
        let run = |a: &[f64], b: &[f64], h0: &[f64]| {
            let (mut h, mut hn) = (vec![0.0; n], vec![0.0; s]);
            linear_scan_forward(&lanes, a, b, h0, &mut h, &mut hn).unwrap();
            (h, hn)
        };
        let (h, hn) = run(&a, &b, &h0);
        let (rh, rn) = reference(bs, w, &h0, |p, i, _| a[i] * p + b[i]);
        close(&h, &rh, 1e-14, "h");
        close(&hn, &rn, 1e-14, "h_n");

        let gy = lcg(4, n, -1.0, 1.0);
        let gn = lcg(5, s, -1.0, 1.0);
        let (mut ga, mut gb, mut g0) = (vec![0.0; n], vec![0.0; n], vec![0.0; s]);
        linear_scan_backward(&lanes, &a, &h0, &h, &gy, &gn, &mut ga, &mut gb, &mut g0).unwrap();
        let l = |a: &[f64], b: &[f64], h0: &[f64]| {
            let (h, hn) = run(a, b, h0);
            loss(&h, &hn, &gy, &gn)
        };
        close(&ga, &numeric(&a, |a| l(a, &b, &h0)), 1e-6, "grad a");
        close(&gb, &numeric(&b, |b| l(&a, b, &h0)), 1e-6, "grad b");
        close(&g0, &numeric(&h0, |h0| l(&a, &b, h0)), 1e-6, "grad h0");
    }
}

#[test]
fn complex_scan_matches_reference_and_finite_differences() {
    let (bs, w) = (&PACKED[..], 6); // three complex values per row
    let lanes = Lanes::new(bs, w).unwrap();
    let (n, s) = (lanes.tokens() * w, bs[0] * w);
    let a = lcg(11, n, -0.9, 0.9);
    let b = lcg(12, n, -1.0, 1.0);
    let h0 = lcg(13, s, -1.0, 1.0);
    let run = |a: &[f64], b: &[f64], h0: &[f64]| {
        let (mut h, mut hn) = (vec![0.0; n], vec![0.0; s]);
        complex_scan_forward(&lanes, a, b, h0, &mut h, &mut hn).unwrap();
        (h, hn)
    };
    let (h, hn) = run(&a, &b, &h0);
    // Reference with complex arithmetic, one pair at a time.
    let off = rows(bs);
    let mut want = vec![0.0; n];
    let mut last = h0.clone();
    for (t, &bt) in bs.iter().enumerate() {
        for r in 0..bt {
            for p in (0..w).step_by(2) {
                let i = (off[t] + r) * w + p;
                let (hr, hi) = (last[r * w + p], last[r * w + p + 1]);
                let re = a[i] * hr - a[i + 1] * hi + b[i];
                let im = a[i] * hi + a[i + 1] * hr + b[i + 1];
                want[i] = re;
                want[i + 1] = im;
                last[r * w + p] = re;
                last[r * w + p + 1] = im;
            }
        }
    }
    close(&h, &want, 1e-14, "h");
    close(&hn, &last, 1e-14, "h_n");
    let gy = lcg(14, n, -1.0, 1.0);
    let gn = lcg(15, s, -1.0, 1.0);
    let (mut ga, mut gb, mut g0) = (vec![0.0; n], vec![0.0; n], vec![0.0; s]);
    complex_scan_backward(&lanes, &a, &h0, &h, &gy, &gn, &mut ga, &mut gb, &mut g0).unwrap();
    let l = |a: &[f64], b: &[f64], h0: &[f64]| {
        let (h, hn) = run(a, b, h0);
        loss(&h, &hn, &gy, &gn)
    };
    close(&ga, &numeric(&a, |a| l(a, &b, &h0)), 1e-6, "grad a");
    close(&gb, &numeric(&b, |b| l(&a, b, &h0)), 1e-6, "grad b");
    close(&g0, &numeric(&h0, |h0| l(&a, &b, h0)), 1e-6, "grad h0");
    assert!(Lanes::new(bs, 5).is_ok());
    let odd = Lanes::new(bs, 5).unwrap();
    let e = complex_scan_forward(
        &odd,
        &[0.0; 65],
        &[0.0; 65],
        &[0.0; 20],
        &mut [0.0; 65],
        &mut [0.0; 20],
    );
    assert!(e.is_err());
}

#[test]
fn complex_scan_columns_matches_the_scan_with_repeated_a() {
    let (bs, w) = (&PACKED[..], 6);
    let lanes = Lanes::new(bs, w).unwrap();
    let (n, s) = (lanes.tokens() * w, bs[0] * w);
    let a_col = lcg(51, w, -0.9, 0.9);
    let a: Vec<f64> = (0..n).map(|i| a_col[i % w]).collect();
    let b = lcg(52, n, -1.0, 1.0);
    let h0 = lcg(53, s, -1.0, 1.0);
    let (mut h1, mut n1, mut h2, mut n2) = (vec![0.0; n], vec![0.0; s], vec![0.0; n], vec![0.0; s]);
    complex_scan_forward(&lanes, &a, &b, &h0, &mut h1, &mut n1).unwrap();
    complex_scan_columns_forward(&lanes, &a_col, &b, &h0, &mut h2, &mut n2).unwrap();
    close(&h2, &h1, 1e-14, "h");
    close(&n2, &n1, 1e-14, "h_n");
    let gy = lcg(54, n, -1.0, 1.0);
    let gn = lcg(55, s, -1.0, 1.0);
    let (mut ga1, mut gb1, mut g01) = (vec![0.0; n], vec![0.0; n], vec![0.0; s]);
    complex_scan_backward(&lanes, &a, &h0, &h1, &gy, &gn, &mut ga1, &mut gb1, &mut g01).unwrap();
    let (mut ga2, mut gb2, mut g02) = (vec![0.0; s], vec![0.0; n], vec![0.0; s]);
    complex_scan_columns_backward(
        &lanes, &a_col, &h0, &h2, &gy, &gn, &mut ga2, &mut gb2, &mut g02,
    )
    .unwrap();
    close(&gb2, &gb1, 1e-14, "grad b");
    close(&g02, &g01, 1e-14, "grad h0");
    // Per-lane sums of the per-token gradients of `a`, then the sum over sequences per column.
    let per_column = |g: &[f64], rows: usize| -> Vec<f64> {
        (0..w)
            .map(|j| (0..rows).map(|r| g[r * w + j]).sum())
            .collect()
    };
    close(
        &per_column(&ga2, bs[0]),
        &per_column(&ga1, lanes.tokens()),
        1e-12,
        "grad a",
    );
}

#[test]
fn bad_layouts_are_errors_not_panics() {
    assert!(Lanes::new(&[2, 3], 4).is_err());
    assert!(Lanes::new(&[2, 0], 4).is_err());
    assert!(Lanes::dense(3, 0, 4).is_err());
    let lanes = Lanes::dense(2, 2, 3).unwrap();
    let r = linear_scan_forward(
        &lanes,
        &[0.0f32; 11],
        &[0.0; 12],
        &[0.0; 6],
        &mut [0.0; 12],
        &mut [0.0; 6],
    );
    assert!(r.is_err());
    let empty = Lanes::new(&[], 3).unwrap();
    linear_scan_forward::<f32>(&empty, &[], &[], &[], &mut [], &mut []).unwrap();
}

/// Lengths that do not increase, from a list of positive lengths.
#[cfg(feature = "rayon")]
fn batch_sizes(lengths: &[usize]) -> Vec<usize> {
    let max = lengths.iter().copied().max().unwrap_or(0);
    (0..max)
        .map(|t| lengths.iter().filter(|&&l| l > t).count())
        .collect()
}

#[cfg(feature = "rayon")]
mod threads {
    use super::*;
    use proptest::prelude::*;

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(48))]

        /// Large batches go through the multi-threaded path; the result must not change with the
        /// split, so compare with one lane range computed serially through a one-thread pool.
        #[test]
        fn threads_do_not_change_results(
            lengths in proptest::collection::vec(1usize..40, 1..40),
            w in 1usize..300,
            seed in 0u64..1000,
        ) {
            let bs = {
                let mut l = lengths.clone();
                l.sort_unstable_by(|a, b| b.cmp(a));
                batch_sizes(&l)
            };
            let lanes = Lanes::new(&bs, w).unwrap();
            let (n, s) = (lanes.tokens() * w, bs[0] * w);
            let a: Vec<f32> = lcg(seed, n, -1.0, 1.0).into_iter().map(|v| v as f32).collect();
            let b: Vec<f32> = lcg(seed + 1, n, -1.0, 1.0).into_iter().map(|v| v as f32).collect();
            let h0 = vec![0.5f32; s];
            let run = || {
                let (mut h, mut hn) = (vec![0.0f32; n], vec![0.0f32; s]);
                linear_scan_forward(&lanes, &a, &b, &h0, &mut h, &mut hn).unwrap();
                (h, hn)
            };
            let one = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap().install(run);
            let four = rayon::ThreadPoolBuilder::new().num_threads(4).build().unwrap().install(run);
            prop_assert_eq!(one, four);
        }
    }
}

/// Small enough for Miri, which checks the unsafe writes of the lane ranges.
#[test]
fn miri_safe_scans() {
    let bs = [3usize, 2, 2, 1];
    let w = 3;
    let lanes = Lanes::new(&bs, w).unwrap();
    let (n, s) = (lanes.tokens() * w, bs[0] * w);
    let v = lcg(41, n * 3, -1.0, 1.0);
    let (mut h, mut hn) = (vec![0.0; n], vec![0.0; s]);
    linear_scan_forward(&lanes, &v[..n], &v[n..2 * n], &v[..s], &mut h, &mut hn).unwrap();
    let (mut ga, mut gb, mut g0) = (vec![0.0; n], vec![0.0; n], vec![0.0; s]);
    linear_scan_backward(
        &lanes,
        &v[..n],
        &v[..s],
        &h,
        &v[n..2 * n],
        &v[..s],
        &mut ga,
        &mut gb,
        &mut g0,
    )
    .unwrap();
    let even = Lanes::new(&bs, 2).unwrap();
    let m = even.tokens() * 2;
    let (mut c, mut cn) = (vec![0.0; m], vec![0.0; 6]);
    complex_scan_forward(&even, &v[..m], &v[m..2 * m], &v[..6], &mut c, &mut cn).unwrap();
    let (mut ga2, mut gb2, mut g02) = (vec![0.0; 6], vec![0.0; m], vec![0.0; 6]);
    complex_scan_columns_forward(&even, &v[..2], &v[m..2 * m], &v[..6], &mut c, &mut cn).unwrap();
    complex_scan_columns_backward(
        &even,
        &v[..2],
        &v[..6],
        &c,
        &v[..m],
        &v[..6],
        &mut ga2,
        &mut gb2,
        &mut g02,
    )
    .unwrap();
    assert!(c.iter().all(|x: &f64| x.is_finite()));
}
