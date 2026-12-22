// SPDX-License-Identifier: MIT OR Apache-2.0
//! Batch B2 kernels against independent float64 references and finite differences.

use alrust_core::glu::{GluKind, glu_backward, glu_forward};
use alrust_core::rms_norm::{rms_norm_backward, rms_norm_forward};
use alrust_core::sparsemax::{sparsemax_backward, sparsemax_forward};

const KINDS: [GluKind; 5] = [
    GluKind::Sigmoid,
    GluKind::Silu,
    GluKind::Gelu,
    GluKind::GeluTanh,
    GluKind::Relu,
];

/// Deterministic values in about [-4, 4], without a random number crate.
fn values(n: usize, seed: u64) -> Vec<f64> {
    let mut s = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((s >> 11) as f64 / (1u64 << 53) as f64) * 8.0 - 4.0
        })
        .collect()
}

fn erf(x: f64) -> f64 {
    // Abramowitz and Stegun 7.1.26 is too coarse; integrate exp(-t^2) with Simpson's rule.
    let n = 2000;
    let h = x / n as f64;
    let f = |t: f64| (-t * t).exp();
    let mut s = f(0.0) + f(x);
    for i in 1..n {
        s += if i % 2 == 1 { 4.0 } else { 2.0 } * f(i as f64 * h);
    }
    s * h / 3.0 * 2.0 / std::f64::consts::PI.sqrt()
}

fn act(kind: GluKind, a: f64) -> f64 {
    match kind {
        GluKind::Sigmoid => 1.0 / (1.0 + (-a).exp()),
        GluKind::Silu => a / (1.0 + (-a).exp()),
        GluKind::Gelu => 0.5 * a * (1.0 + erf(a / 2f64.sqrt())),
        GluKind::GeluTanh => {
            let k = (2.0 / std::f64::consts::PI).sqrt();
            0.5 * a * (1.0 + (k * (a + 0.044_715 * a * a * a)).tanh())
        }
        GluKind::Relu => a.max(0.0),
    }
}

fn glu_reference(kind: GluKind, rows: usize, width: usize, x: &[f64]) -> Vec<f64> {
    let mut y = Vec::with_capacity(rows * width);
    for r in x.chunks(2 * width) {
        for j in 0..width {
            y.push(r[j] * act(kind, r[width + j]));
        }
    }
    y
}

#[test]
fn glu_forward_matches_reference() {
    let (rows, width) = (7, 37);
    let x = values(rows * 2 * width, 1);
    for kind in KINDS {
        let mut y = vec![0.0; rows * width];
        glu_forward(kind, rows, width, &x, &mut y).unwrap();
        let want = glu_reference(kind, rows, width, &x);
        for (a, b) in y.iter().zip(&want) {
            assert!(
                (a - b).abs() <= 1e-12 * (1.0 + b.abs()),
                "{kind:?}: {a} vs {b}"
            );
        }
        let x32: Vec<f32> = x.iter().map(|&v| v as f32).collect();
        let mut y32 = vec![0.0f32; rows * width];
        glu_forward(kind, rows, width, &x32, &mut y32).unwrap();
        for (a, b) in y32.iter().zip(&want) {
            assert!(
                (*a as f64 - b).abs() <= 2e-6 * (1.0 + b.abs()),
                "{kind:?} f32: {a} vs {b}"
            );
        }
    }
}

#[test]
fn glu_backward_matches_finite_differences() {
    let (rows, width) = (3, 9);
    let mut x = values(rows * 2 * width, 2);
    for v in x.iter_mut() {
        if v.abs() < 1e-3 {
            *v += 0.01; // keep ReLU away from its kink
        }
    }
    let g = values(rows * width, 3);
    for kind in KINDS {
        let mut gx = vec![0.0; x.len()];
        glu_backward(kind, rows, width, &x, &g, &mut gx).unwrap();
        let loss = |x: &[f64]| -> f64 {
            let y = glu_reference(kind, rows, width, x);
            y.iter().zip(&g).map(|(a, b)| a * b).sum()
        };
        for i in 0..x.len() {
            let h = 1e-6;
            let (mut up, mut down) = (x.clone(), x.clone());
            up[i] += h;
            down[i] -= h;
            let fd = (loss(&up) - loss(&down)) / (2.0 * h);
            assert!(
                (gx[i] - fd).abs() <= 1e-5 * (1.0 + fd.abs()),
                "{kind:?}[{i}]: {} vs {fd}",
                gx[i]
            );
        }
    }
}

#[test]
fn glu_large_inputs_match_row_by_row() {
    // Large enough to split across threads; every row must equal the single-row result.
    let (rows, width) = (300, 512);
    let x: Vec<f32> = values(rows * 2 * width, 4)
        .iter()
        .map(|&v| v as f32)
        .collect();
    let g: Vec<f32> = values(rows * width, 5).iter().map(|&v| v as f32).collect();
    for kind in KINDS {
        let mut y = vec![0.0f32; rows * width];
        let mut gx = vec![0.0f32; rows * 2 * width];
        glu_forward(kind, rows, width, &x, &mut y).unwrap();
        glu_backward(kind, rows, width, &x, &g, &mut gx).unwrap();
        for r in [0, 1, 150, 299] {
            let xr = &x[r * 2 * width..(r + 1) * 2 * width];
            let mut y1 = vec![0.0f32; width];
            let mut gx1 = vec![0.0f32; 2 * width];
            glu_forward(kind, 1, width, xr, &mut y1).unwrap();
            glu_backward(kind, 1, width, xr, &g[r * width..(r + 1) * width], &mut gx1).unwrap();
            assert_eq!(&y[r * width..(r + 1) * width], &y1[..], "{kind:?} row {r}");
            assert_eq!(
                &gx[r * 2 * width..(r + 1) * 2 * width],
                &gx1[..],
                "{kind:?} row {r}"
            );
        }
    }
}

#[test]
fn glu_special_values() {
    // a = [2, 3, 4, 5], gate b = [NaN, -1, 1e30, -1e30].
    let x = [2.0, 3.0, 4.0, 5.0, f32::NAN, -1.0, 1e30, -1e30];
    for kind in KINDS {
        let mut y = [0.0f32; 4];
        glu_forward(kind, 1, 4, &x, &mut y).unwrap();
        assert!(y[0].is_nan(), "{kind:?}: NaN in the gate must give NaN");
        assert!(y.iter().skip(1).all(|v| v.is_finite()), "{kind:?}: {y:?}");
    }
    let mut y = [0.0f32; 4];
    glu_forward(GluKind::Sigmoid, 1, 4, &x, &mut y).unwrap();
    assert_eq!(y[2], 4.0); // sigmoid(1e30) = 1
    // sigmoid(-1e30): the fast exp clamps its input at 88, so the result is about 3e-38, not 0.
    assert!(y[3] >= 0.0 && y[3] < 1e-37, "{}", y[3]);
}

#[test]
fn glu_rejects_wrong_sizes_and_accepts_empty() {
    let x = [0.0f32; 8];
    let mut y = [0.0f32; 3];
    assert!(glu_forward(GluKind::Silu, 1, 4, &x, &mut y).is_err());
    let mut gx = [0.0f32; 7];
    assert!(glu_backward(GluKind::Silu, 1, 4, &x, &[0.0; 4], &mut gx).is_err());
    assert!(glu_forward::<f32>(GluKind::Silu, 0, 4, &[], &mut []).is_ok());
    assert!(glu_forward::<f32>(GluKind::Silu, 3, 0, &[], &mut []).is_ok());
}

/// Sparsemax by bisection on tau: a different method from the kernel's sort.
fn sparsemax_bisection(z: &[f64]) -> Vec<f64> {
    let hi = z.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let (mut lo, mut hi) = (hi - 1.0, hi);
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        let s: f64 = z.iter().map(|&v| (v - mid).max(0.0)).sum();
        if s > 1.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let tau = 0.5 * (lo + hi);
    z.iter().map(|&v| (v - tau).max(0.0)).collect()
}

#[test]
fn sparsemax_known_values() {
    let mut y = [0.0f64; 3];
    sparsemax_forward(1, 3, &[1.0, 2.0, 3.0], &mut y).unwrap();
    assert_eq!(y, [0.0, 0.0, 1.0]);
    let mut y = [0.0f64; 2];
    sparsemax_forward(1, 2, &[0.1, 0.2], &mut y).unwrap();
    assert!(
        (y[0] - 0.45).abs() < 1e-12 && (y[1] - 0.55).abs() < 1e-12,
        "{y:?}"
    );
}

#[test]
fn sparsemax_matches_bisection_and_sums_to_one() {
    for (rows, width, scale) in [(5, 1, 1.0), (6, 17, 1.0), (4, 300, 0.05), (3, 64, 30.0)] {
        let z: Vec<f64> = values(rows * width, 6).iter().map(|&v| v * scale).collect();
        let mut y = vec![0.0; z.len()];
        sparsemax_forward(rows, width, &z, &mut y).unwrap();
        for (zr, yr) in z.chunks(width).zip(y.chunks(width)) {
            let want = sparsemax_bisection(zr);
            for (a, b) in yr.iter().zip(&want) {
                assert!((a - b).abs() < 1e-9, "{a} vs {b}");
            }
            assert!((yr.iter().sum::<f64>() - 1.0).abs() < 1e-12);
            assert!(yr.iter().all(|&v| v >= 0.0));
        }
        let z32: Vec<f32> = z.iter().map(|&v| v as f32).collect();
        let mut y32 = vec![0.0f32; z.len()];
        sparsemax_forward(rows, width, &z32, &mut y32).unwrap();
        for (a, b) in y32.iter().zip(&y) {
            assert!((*a as f64 - b).abs() < 1e-5 * scale.max(1.0), "{a} vs {b}");
        }
    }
}

#[test]
fn sparsemax_backward_matches_finite_differences() {
    let (rows, width) = (4, 11);
    let z = values(rows * width, 7);
    let g = values(rows * width, 8);
    let mut y = vec![0.0; z.len()];
    sparsemax_forward(rows, width, &z, &mut y).unwrap();
    let mut gz = vec![0.0; z.len()];
    sparsemax_backward(rows, width, &y, &g, &mut gz).unwrap();
    let loss = |z: &[f64]| -> f64 {
        let mut y = vec![0.0; z.len()];
        sparsemax_forward(rows, width, z, &mut y).unwrap();
        y.iter().zip(&g).map(|(a, b)| a * b).sum()
    };
    for i in 0..z.len() {
        let h = 1e-7;
        let (mut up, mut down) = (z.clone(), z.clone());
        up[i] += h;
        down[i] -= h;
        let fd = (loss(&up) - loss(&down)) / (2.0 * h);
        assert!((gz[i] - fd).abs() < 1e-6, "[{i}]: {} vs {fd}", gz[i]);
    }
}

#[test]
fn sparsemax_bad_rows_and_threads() {
    let z = [1.0f32, f32::NAN, 0.0, f32::INFINITY, 1.0, f32::NEG_INFINITY];
    let mut y = [0.0f32; 6];
    sparsemax_forward(3, 2, &z, &mut y).unwrap();
    assert!(y[0].is_nan() && y[1].is_nan() && y[2].is_nan() && y[3].is_nan());
    assert_eq!([y[4], y[5]], [1.0, 0.0]); // -inf is never in the support
    let mut gz = [0.0f32; 6];
    sparsemax_backward(3, 2, &y, &[1.0; 6], &mut gz).unwrap();
    assert!(gz[0].is_nan() && gz[3].is_nan() && gz[4] == 0.0 && gz[5] == 0.0);
    // Many rows (several threads) give the same rows as one row at a time.
    let (rows, width) = (500, 100);
    let z: Vec<f32> = values(rows * width, 9).iter().map(|&v| v as f32).collect();
    let mut y = vec![0.0f32; z.len()];
    sparsemax_forward(rows, width, &z, &mut y).unwrap();
    for r in [0, 250, 499] {
        let mut y1 = vec![0.0f32; width];
        sparsemax_forward(1, width, &z[r * width..(r + 1) * width], &mut y1).unwrap();
        assert_eq!(&y[r * width..(r + 1) * width], &y1[..]);
    }
    assert!(sparsemax_forward::<f32>(2, 3, &[0.0; 5], &mut [0.0; 6]).is_err());
}

fn rms_reference(width: usize, eps: f64, w: &[f64], x: &[f64]) -> Vec<f64> {
    let mut y = Vec::with_capacity(x.len());
    for r in x.chunks(width) {
        let ms = r.iter().map(|v| v * v).sum::<f64>() / width as f64;
        let rs = 1.0 / (ms + eps).sqrt();
        for (j, &v) in r.iter().enumerate() {
            y.push(v * rs * if w.is_empty() { 1.0 } else { w[j] });
        }
    }
    y
}

#[test]
fn rms_norm_forward_matches_reference() {
    for (rows, width) in [(1, 1), (5, 7), (3, 64), (2, 1000)] {
        let x = values(rows * width, 10);
        let w: Vec<f64> = values(width, 11).iter().map(|v| v + 0.5).collect();
        for weight in [&w[..], &[][..]] {
            let (mut y, mut r) = (vec![0.0; x.len()], vec![0.0; rows]);
            rms_norm_forward(rows, width, 1e-6, weight, &x, &mut y, &mut r).unwrap();
            let want = rms_reference(width, 1e-6, weight, &x);
            for (a, b) in y.iter().zip(&want) {
                assert!((a - b).abs() <= 1e-12 * (1.0 + b.abs()), "{a} vs {b}");
            }
            let x32: Vec<f32> = x.iter().map(|&v| v as f32).collect();
            let w32: Vec<f32> = weight.iter().map(|&v| v as f32).collect();
            let (mut y32, mut r32) = (vec![0.0f32; x.len()], vec![0.0f32; rows]);
            rms_norm_forward(rows, width, 1e-6, &w32, &x32, &mut y32, &mut r32).unwrap();
            for (a, b) in y32.iter().zip(&want) {
                assert!(
                    (*a as f64 - b).abs() <= 2e-6 * (1.0 + b.abs()),
                    "f32 {a} vs {b}"
                );
            }
        }
    }
}

#[test]
fn rms_norm_backward_matches_finite_differences() {
    let (rows, width, eps) = (3, 6, 1e-5);
    let x = values(rows * width, 12);
    let w: Vec<f64> = values(width, 13).iter().map(|v| v + 0.5).collect();
    let g = values(rows * width, 14);
    for weighted in [true, false] {
        let wt: &[f64] = if weighted { &w } else { &[] };
        let (mut y, mut r) = (vec![0.0; x.len()], vec![0.0; rows]);
        rms_norm_forward(rows, width, eps, wt, &x, &mut y, &mut r).unwrap();
        let mut gx = vec![0.0; x.len()];
        let mut gw = vec![0.0; wt.len()];
        rms_norm_backward(rows, width, wt, &x, &r, &g, &mut gx, &mut gw).unwrap();
        let loss = |x: &[f64], w: &[f64]| -> f64 {
            rms_reference(width, eps, w, x)
                .iter()
                .zip(&g)
                .map(|(a, b)| a * b)
                .sum()
        };
        let h = 1e-6;
        for i in 0..x.len() {
            let (mut up, mut down) = (x.clone(), x.clone());
            up[i] += h;
            down[i] -= h;
            let fd = (loss(&up, wt) - loss(&down, wt)) / (2.0 * h);
            assert!(
                (gx[i] - fd).abs() < 1e-6 * (1.0 + fd.abs()),
                "x[{i}]: {} vs {fd}",
                gx[i]
            );
        }
        for j in 0..wt.len() {
            let (mut up, mut down) = (w.clone(), w.clone());
            up[j] += h;
            down[j] -= h;
            let fd = (loss(&x, &up) - loss(&x, &down)) / (2.0 * h);
            assert!(
                (gw[j] - fd).abs() < 1e-6 * (1.0 + fd.abs()),
                "w[{j}]: {} vs {fd}",
                gw[j]
            );
        }
    }
}

#[test]
fn rms_norm_large_inputs_and_errors() {
    // Large enough for several tasks: rows equal one-row calls, and the weight gradient equals
    // a float64 sum.
    let (rows, width) = (400, 300);
    let x: Vec<f32> = values(rows * width, 15).iter().map(|&v| v as f32).collect();
    let w: Vec<f32> = values(width, 16).iter().map(|&v| v as f32 + 0.5).collect();
    let g: Vec<f32> = values(rows * width, 17).iter().map(|&v| v as f32).collect();
    let (mut y, mut r) = (vec![0.0f32; x.len()], vec![0.0f32; rows]);
    rms_norm_forward(rows, width, 1e-6, &w, &x, &mut y, &mut r).unwrap();
    let (mut gx, mut gw) = (vec![0.0f32; x.len()], vec![0.0f32; width]);
    rms_norm_backward(rows, width, &w, &x, &r, &g, &mut gx, &mut gw).unwrap();
    for row in [0, 200, 399] {
        let s = row * width..(row + 1) * width;
        let (mut y1, mut r1) = (vec![0.0f32; width], vec![0.0f32; 1]);
        rms_norm_forward(1, width, 1e-6, &w, &x[s.clone()], &mut y1, &mut r1).unwrap();
        assert_eq!(&y[s.clone()], &y1[..]);
        let (mut gx1, mut gw1) = (vec![0.0f32; width], vec![0.0f32; width]);
        rms_norm_backward(
            1,
            width,
            &w,
            &x[s.clone()],
            &r1,
            &g[s.clone()],
            &mut gx1,
            &mut gw1,
        )
        .unwrap();
        assert_eq!(&gx[s], &gx1[..]);
    }
    for j in [0, 150, 299] {
        let want: f64 = (0..rows)
            .map(|i| g[i * width + j] as f64 * x[i * width + j] as f64 * r[i] as f64)
            .sum();
        assert!(
            (gw[j] as f64 - want).abs() < 1e-3 * (1.0 + want.abs()),
            "{} vs {want}",
            gw[j]
        );
    }
    let (mut y, mut r) = (vec![0.0f32; 6], vec![0.0f32; 2]);
    assert!(rms_norm_forward(2, 3, 1e-6, &[1.0; 2], &[0.0; 6], &mut y, &mut r).is_err());
    assert!(rms_norm_forward(2, 3, 1e-6, &[], &[0.0; 5], &mut y, &mut r).is_err());
    assert!(rms_norm_forward::<f32>(0, 3, 1e-6, &[], &[], &mut [], &mut []).is_ok());
    // Zero rows give zeros, not NaN: eps keeps the root positive.
    rms_norm_forward(2, 3, 1e-6, &[], &[0.0; 6], &mut y, &mut r).unwrap();
    assert!(y.iter().all(|&v| v == 0.0));
}

/// Small cases for Miri (CI runs the tests whose names contain `miri_safe`).
#[test]
fn miri_safe_b2() {
    let x = [0.5f64, -1.0, 2.0, 0.25, -0.5, 1.5];
    let g = [1.0f64, -2.0, 0.5];
    for kind in [
        GluKind::Sigmoid,
        GluKind::Silu,
        GluKind::GeluTanh,
        GluKind::Relu,
    ] {
        let mut y = [0.0f64; 3];
        glu_forward(kind, 1, 3, &x, &mut y).unwrap();
        let mut gx = [0.0f64; 6];
        glu_backward(kind, 1, 3, &x, &g, &mut gx).unwrap();
        assert!(y.iter().chain(&gx).all(|v| v.is_finite()));
    }
    let mut y = [0.0f64; 6];
    sparsemax_forward(2, 3, &x, &mut y).unwrap();
    let mut gz = [0.0f64; 6];
    sparsemax_backward(2, 3, &y, &x, &mut gz).unwrap();
    assert!((y[..3].iter().sum::<f64>() - 1.0).abs() < 1e-12);
    let (mut y, mut r) = ([0.0f64; 6], [0.0f64; 2]);
    rms_norm_forward(2, 3, 1e-6, &[1.0, 2.0, 0.5], &x, &mut y, &mut r).unwrap();
    let (mut gx, mut gw) = ([0.0f64; 6], [0.0f64; 3]);
    rms_norm_backward(2, 3, &[1.0, 2.0, 0.5], &x, &r, &x, &mut gx, &mut gw).unwrap();
    assert!(gx.iter().chain(&gw).all(|v| v.is_finite()));
}
