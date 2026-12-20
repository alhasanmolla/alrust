// SPDX-License-Identifier: MIT OR Apache-2.0
use alrust_core::gemm::KernelFloat;
use alrust_core::gru::{
    GruGradsMut, GruInput, GruTape, packed_gru_backward_into, packed_gru_forward_into,
};
use proptest::prelude::*;

/// Repeatable values in `[-scale, scale]`.
fn values(seed: u64, len: usize, scale: f64) -> Vec<f64> {
    let mut s = seed;
    (0..len)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (((s >> 11) as f64) / ((1u64 << 53) as f64) * 2.0 - 1.0) * scale
        })
        .collect()
}

/// `(x, h_0, w_ih, w_hh, b_ih, b_hh)` and the gradients of `(y, h_n)`.
struct Case {
    sizes: Vec<usize>,
    i: usize,
    h: usize,
    data: [Vec<f64>; 8],
}

impl Case {
    fn new(sizes: &[usize], i: usize, h: usize, seed: u64) -> Self {
        let (tokens, state) = (sizes.iter().sum::<usize>(), sizes[0] * h);
        let weights = [3 * h * i, 3 * h * h, 3 * h, 3 * h];
        let [w_ih, w_hh, b_ih, b_hh] = weights;
        let lens = [tokens * i, state, w_ih, w_hh, b_ih, b_hh, tokens * h, state];
        let data = std::array::from_fn(|k| {
            let scale = if (2..4).contains(&k) { 0.4 } else { 1.0 };
            values(seed + k as u64, lens[k], scale)
        });
        Self {
            sizes: sizes.to_vec(),
            i,
            h,
            data,
        }
    }

    /// `[y, h_n]` and `[dx, dh_0, dw_ih, dw_hh, db_ih, db_hh]` computed in `T`.
    fn run<T: KernelFloat>(&self) -> (Vec<Vec<f64>>, Vec<Vec<f64>>) {
        let d: Vec<Vec<T>> = self
            .data
            .iter()
            .map(|v| v.iter().map(|&x| T::from_f64(x)).collect())
            .collect();
        let input = GruInput {
            x: &d[0],
            batch_sizes: &self.sizes,
            h_0: &d[1],
            w_ih: &d[2],
            w_hh: &d[3],
            b_ih: Some(&d[4]),
            b_hh: Some(&d[5]),
            input_size: self.i,
            hidden_size: self.h,
        };
        let nans = |len: usize| vec![T::from_f64(f64::NAN); len];
        let (mut y, mut h_n, mut gates) =
            (nans(d[6].len()), nans(d[7].len()), nans(d[6].len() * 4));
        packed_gru_forward_into(&input, &mut y, &mut h_n, None).unwrap();
        let without_tape = y.clone();
        packed_gru_forward_into(&input, &mut y, &mut h_n, Some(&mut gates)).unwrap();
        assert!(y.iter().zip(&without_tape).all(|(a, b)| a == b));

        let mut g: Vec<Vec<T>> = (0..6).map(|k| nans(d[k].len())).collect();
        let [dx, dh_0, dw_ih, dw_hh, db_ih, db_hh] = g.as_mut_slice() else {
            unreachable!()
        };
        let grads = GruGradsMut {
            dx: Some(dx),
            dh_0: Some(dh_0),
            dw_ih: Some(dw_ih),
            dw_hh: Some(dw_hh),
            db_ih: Some(db_ih),
            db_hh: Some(db_hh),
        };
        let tape = GruTape {
            y: &y,
            gates: &gates,
        };
        packed_gru_backward_into(&input, &tape, &d[6], &d[7], grads).unwrap();
        let f64s = |v: Vec<T>| v.into_iter().map(T::to_f64).collect::<Vec<_>>();
        ([y, h_n].map(f64s).into(), g.into_iter().map(f64s).collect())
    }
}

#[test]
fn miri_safe_gru_gradients_match_finite_differences() {
    for (sizes, i, h) in [(vec![3, 3, 1], 2, 3), (vec![1], 1, 1), (vec![2, 1], 3, 2)] {
        let mut case = Case::new(&sizes, i, h, 11);
        let (_, grads) = case.run::<f64>();
        let loss = |case: &Case| -> f64 {
            let (out, _) = case.run::<f64>();
            out.iter()
                .zip(&case.data[6..])
                .flat_map(|(a, b)| a.iter().zip(b))
                .map(|(a, b)| a * b)
                .sum()
        };
        for (k, grad) in grads.iter().enumerate() {
            for at in (0..grad.len()).step_by(3) {
                let (value, eps) = (case.data[k][at], 1e-6);
                case.data[k][at] = value + eps;
                let up = loss(&case);
                case.data[k][at] = value - eps;
                let down = loss(&case);
                case.data[k][at] = value;
                let numeric = (up - down) / (2.0 * eps);
                assert!(
                    (numeric - grad[at]).abs() < 1e-7,
                    "input {k}[{at}]: {numeric} vs {}",
                    grad[at]
                );
            }
        }
    }
}

fn check_f32_against_f64(case: &Case) {
    let (reference, got) = (case.run::<f64>(), case.run::<f32>());
    let pairs = reference.0.iter().chain(&reference.1);
    for (k, (want, got)) in pairs.zip(got.0.iter().chain(&got.1)).enumerate() {
        let scale = want.iter().fold(1.0f64, |m, v| m.max(v.abs()));
        for (at, (w, g)) in want.iter().zip(got).enumerate() {
            assert!(
                (w - g).abs() <= 3e-5 * scale,
                "output {k}[{at}]: {g} vs {w} (sizes {:?}, i {}, h {})",
                case.sizes,
                case.i,
                case.h
            );
        }
    }
}

#[test]
fn f32_engine_matches_f64_reference() {
    let ragged: Vec<usize> = (0..40).map(|t| 13 - t / 4).collect();
    for (sizes, i, h) in [
        (vec![1], 3, 5),            // one token, unpacked weights
        (vec![2, 2, 1], 7, 16),     // unpacked weights, several rows
        (vec![1; 160], 9, 33),      // one sequence, longer than a window
        (ragged, 31, 24),           // ragged
        (vec![64; 12], 70, 100),    // large enough for several threads
        (vec![90, 70, 3], 130, 72), // steps larger than a window, uneven threads
    ] {
        check_f32_against_f64(&Case::new(&sizes, i, h, 5));
    }
}

#[test]
fn gru_rejects_bad_shapes() {
    let w = [0.0f32; 16];
    let ok = GruInput {
        x: &w[..3],
        batch_sizes: &[2, 1],
        h_0: &w[..2],
        w_ih: &w[..3],
        w_hh: &w[..3],
        b_ih: None,
        b_hh: None,
        input_size: 1,
        hidden_size: 1,
    };
    let (mut y, mut h) = ([0.0; 3], [0.0; 2]);
    let mut run = |input: GruInput<'_, f32>| packed_gru_forward_into(&input, &mut y, &mut h, None);
    assert!(run(ok).is_ok());
    assert!(
        run(GruInput {
            batch_sizes: &[2],
            ..ok
        })
        .is_err()
    );
    assert!(
        run(GruInput {
            batch_sizes: &[1, 2],
            ..ok
        })
        .is_err()
    );
    assert!(run(GruInput { h_0: &w[..1], ..ok }).is_err());
    assert!(
        run(GruInput {
            w_hh: &w[..4],
            ..ok
        })
        .is_err()
    );
    assert!(
        run(GruInput {
            b_hh: Some(&w[..2]),
            ..ok
        })
        .is_err()
    );
    assert!(
        run(GruInput {
            hidden_size: 0,
            ..ok
        })
        .is_err()
    );
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(40))]
    #[test]
    fn f32_engine_matches_f64_on_random_shapes(
        mut sizes in prop::collection::vec(1usize..30, 1..25),
        i in 1usize..40,
        h in 1usize..40,
        seed in 0u64..1000,
    ) {
        sizes.sort_unstable_by(|a, b| b.cmp(a));
        check_f32_against_f64(&Case::new(&sizes, i, h, seed));
    }
}
