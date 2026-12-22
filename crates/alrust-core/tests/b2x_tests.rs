// SPDX-License-Identifier: MIT OR Apache-2.0
//! B2 backfill kernels against float64 references: closed-form values, central finite differences
//! for every gradient, and a brute-force sum over alignments for CTC.

use alrust_core::ctc::{CtcShape, ctc};
use alrust_core::dropout::{dropout_backward, dropout_forward, scale_rows};
use alrust_core::losses::{
    ClassKind, PointKind, class_loss_backward, class_loss_forward, cosine_embedding_backward,
    cosine_embedding_forward, point_loss_backward, point_loss_forward, triplet_backward,
    triplet_forward, tversky_backward, tversky_forward,
};
use alrust_core::norms::{
    batch_norm_backward, batch_norm_train_forward, group_norm_backward, group_norm_forward,
    layer_norm_backward, layer_norm_forward, lrn_backward, lrn_forward, weight_norm_backward,
    weight_norm_forward,
};
use alrust_core::softmax::{softmax_backward, softmax_forward};
use alrust_core::spectral::{spectral_norm_backward, spectral_norm_forward};
use alrust_core::ssl::{VicregCoeffs, barlow_twins, dino, vicreg};
use alrust_core::unary::{
    UnaryKind, prelu_backward, prelu_forward, unary_backward, unary_backward_from_output,
    unary_forward,
};

/// Deterministic values in roughly [-2, 2].
fn vals(n: usize, seed: u64) -> Vec<f64> {
    let mut s = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 11) as f64 / (1u64 << 53) as f64) * 4.0 - 2.0
        })
        .collect()
}

/// Central difference of a scalar function at `x`, component by component.
fn fd(x: &[f64], f: &dyn Fn(&[f64]) -> f64) -> Vec<f64> {
    let h = 1e-6;
    (0..x.len())
        .map(|i| {
            let mut p = x.to_vec();
            let mut m = x.to_vec();
            p[i] += h;
            m[i] -= h;
            (f(&p) - f(&m)) / (2.0 * h)
        })
        .collect()
}

fn close(got: &[f64], want: &[f64], tol: f64, what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    for (i, (a, b)) in got.iter().zip(want).enumerate() {
        assert!(
            (a - b).abs() <= tol * (1.0 + b.abs()),
            "{what}[{i}]: {a} vs {b}"
        );
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// A point-loss case: kind, its two parameters and its three inputs.
type PointCase = (PointKind, f64, f64, Vec<f64>, Vec<f64>, Vec<f64>);

#[test]
fn fast_math_f32_accuracy() {
    use alrust_core::gemm::KernelFloat;
    let mut worst = (0.0f64, 0.0f64, 0.0f64);
    let mut v = 1e-30f32;
    while v < 1e30 {
        for x in [v, -v] {
            let x64 = f64::from(x);
            if x > 0.0 {
                let e = (f64::from(x.ln_fast()) - x64.ln()).abs() / x64.ln().abs().max(1e-30);
                worst.0 = worst.0.max(if x64.ln().abs() < 1e-3 {
                    (f64::from(x.ln_fast()) - x64.ln()).abs()
                } else {
                    e
                });
            }
            if x > -1.0 {
                let want = x64.ln_1p();
                let e = (f64::from(x.ln_1p_fast()) - want).abs() / want.abs().max(1e-38);
                worst.1 = worst.1.max(e);
            }
            let want = x64.tanh();
            worst.2 = worst
                .2
                .max((f64::from(x.tanh_fast()) - want).abs() / want.abs().max(1e-38));
        }
        v *= 1.37;
    }
    assert!(worst.0 < 5e-7, "ln {worst:?}");
    assert!(worst.1 < 5e-7, "ln_1p {worst:?}");
    assert!(worst.2 < 5e-7, "tanh {worst:?}");
    assert_eq!(0.0f32.ln_fast(), f32::NEG_INFINITY);
    assert!(
        (-1.0f32).ln_fast().is_nan()
            && f32::NAN.ln_fast().is_nan()
            && f32::NAN.tanh_fast().is_nan()
    );
    assert_eq!(f32::INFINITY.ln_fast(), f32::INFINITY);
    assert_eq!(f32::INFINITY.tanh_fast(), 1.0);
    // ln(1 + exp(-|x|)) over |x| up to 87 (exp's clamp), against f64
    let mut worst_sp = 0.0f64;
    let mut x = -90.0f32;
    while x < 90.0 {
        let x64 = f64::from(x);
        let want = (-x64.abs()).exp().ln_1p();
        let got = f64::from(x.ln1p_exp_neg_abs());
        if x64.abs() <= 87.0 {
            worst_sp = worst_sp.max((got - want).abs() / want);
        } else {
            // past exp's clamp the result stays at exp(-87), about 1.6e-38: absolute error only
            assert!((got - want).abs() < 2e-38, "{x} {got} {want}");
        }
        x += 0.0137;
    }
    assert!(worst_sp < 5e-7, "ln1p_exp_neg_abs {worst_sp}");
    assert!(f32::NAN.ln1p_exp_neg_abs().is_nan());
    assert!((0.0f32.ln1p_exp_neg_abs() - std::f32::consts::LN_2).abs() < 1e-7);
    assert!((f64::from(1e-40f32.ln_fast()) - f64::from(1e-40f32).ln()).abs() < 2e-5);
}

#[test]
fn unary_values_and_gradients() {
    let kinds = [
        (UnaryKind::Relu, 0.0, 0.0),
        (UnaryKind::LeakyRelu, 0.2, 0.0),
        (UnaryKind::Elu, 1.3, 0.0),
        (UnaryKind::Selu, 0.0, 0.0),
        (UnaryKind::Celu, 0.5, 0.0),
        (UnaryKind::Hardswish, 0.0, 0.0),
        (UnaryKind::Hardsigmoid, 0.0, 0.0),
        (UnaryKind::Softplus, 2.0, 3.0),
        (UnaryKind::Softsign, 0.0, 0.0),
        (UnaryKind::Tanh, 0.0, 0.0),
        (UnaryKind::Sigmoid, 0.0, 0.0),
        (UnaryKind::LogSigmoid, 0.0, 0.0),
    ];
    // away from the kinks at 0 and +-3 so that finite differences are exact enough
    let x: Vec<f64> = vals(64, 1)
        .iter()
        .map(|v| v * 2.0 + 0.0137)
        .filter(|v| (v.abs() - 3.0).abs() > 1e-3)
        .collect();
    let g = vals(x.len(), 2);
    for (k, p0, p1) in kinds {
        let f = |z: &[f64]| {
            let mut y = vec![0.0; z.len()];
            unary_forward(k, p0, p1, z, &mut y).unwrap();
            dot(&y, &g)
        };
        let mut gx = vec![0.0; x.len()];
        unary_backward(k, p0, p1, &x, &g, &mut gx).unwrap();
        // Hardsigmoid's PyTorch gradient uses the f32 constant 1/6
        let tol = if k == UnaryKind::Hardsigmoid || k == UnaryKind::Celu {
            1e-6
        } else {
            1e-7
        };
        close(&gx, &fd(&x, &f), tol, &format!("{k:?}"));
        if matches!(k, UnaryKind::Tanh | UnaryKind::Sigmoid) {
            // the gradient from the output agrees with the one from the input
            let mut y = vec![0.0; x.len()];
            unary_forward(k, p0, p1, &x, &mut y).unwrap();
            let mut gy = vec![0.0; x.len()];
            unary_backward_from_output(k, &y, &g, &mut gy).unwrap();
            close(&gy, &gx, 1e-13, &format!("{k:?} from the output"));
        }
    }
    let mut gy = vec![0.0; 2];
    assert!(
        unary_backward_from_output(UnaryKind::Relu, &[1.0, 2.0], &[1.0, 1.0], &mut gy).is_err()
    );
    let mut y = vec![0.0; 3];
    unary_forward(UnaryKind::Sigmoid, 0.0, 0.0, &[0.0, 50.0, -50.0], &mut y).unwrap();
    close(&y, &[0.5, 1.0, 0.0], 1e-15, "sigmoid values");
}

#[test]
fn prelu_gradients() {
    let (o, c, i) = (3, 4, 5);
    let x = vals(o * c * i, 3);
    let w = vec![0.1, -0.3, 0.5, 0.25];
    let g = vals(x.len(), 4);
    let (mut gx, mut gw) = (vec![0.0; x.len()], vec![0.0; c]);
    prelu_backward(o, c, i, &w, &x, &g, &mut gx, &mut gw).unwrap();
    let fx = |z: &[f64]| {
        let mut y = vec![0.0; z.len()];
        prelu_forward(o, c, i, &w, z, &mut y).unwrap();
        dot(&y, &g)
    };
    let fw = |ww: &[f64]| {
        let mut y = vec![0.0; x.len()];
        prelu_forward(o, c, i, ww, &x, &mut y).unwrap();
        dot(&y, &g)
    };
    close(&gx, &fd(&x, &fx), 1e-7, "prelu dx");
    close(&gw, &fd(&w, &fw), 1e-7, "prelu dw");
}

#[test]
fn softmax_rows() {
    let (r, w) = (5, 9);
    let x = vals(r * w, 5);
    let g = vals(r * w, 6);
    for (log, scale) in [(false, 1.0), (true, 1.0), (false, 2.5)] {
        let f = |z: &[f64]| {
            let mut y = vec![0.0; z.len()];
            softmax_forward(r, w, log, scale, z, &mut y).unwrap();
            dot(&y, &g)
        };
        let mut y = vec![0.0; r * w];
        softmax_forward(r, w, log, scale, &x, &mut y).unwrap();
        if !log {
            for row in y.chunks(w) {
                assert!((row.iter().sum::<f64>() - 1.0).abs() < 1e-12);
            }
        }
        let mut gx = vec![0.0; r * w];
        softmax_backward(r, w, log, scale, &y, &g, &mut gx).unwrap();
        close(&gx, &fd(&x, &f), 1e-7, "softmax");
    }
}

#[test]
fn layer_norm_gradients() {
    let (r, w) = (4, 7);
    let x = vals(r * w, 7);
    let (wt, b) = (vals(w, 8), vals(w, 9));
    let g = vals(r * w, 10);
    let run = |xx: &[f64], ww: &[f64], bb: &[f64]| {
        let (mut y, mut m, mut s) = (vec![0.0; r * w], vec![0.0; r], vec![0.0; r]);
        layer_norm_forward(r, w, 1e-5, ww, bb, xx, &mut y, &mut m, &mut s).unwrap();
        (y, m, s)
    };
    let (_, m, s) = run(&x, &wt, &b);
    let (mut gx, mut gw, mut gb) = (vec![0.0; r * w], vec![0.0; w], vec![0.0; w]);
    layer_norm_backward(r, w, &wt, &x, &m, &s, &g, &mut gx, &mut gw, &mut gb).unwrap();
    close(
        &gx,
        &fd(&x, &|z| dot(&run(z, &wt, &b).0, &g)),
        1e-6,
        "ln dx",
    );
    close(
        &gw,
        &fd(&wt, &|z| dot(&run(&x, z, &b).0, &g)),
        1e-6,
        "ln dw",
    );
    close(
        &gb,
        &fd(&b, &|z| dot(&run(&x, &wt, z).0, &g)),
        1e-6,
        "ln db",
    );
}

#[test]
fn group_and_batch_norm_gradients() {
    let (n, c, s, groups) = (3, 4, 5, 2);
    let x = vals(n * c * s, 11);
    let (wt, b) = (vals(c, 12), vals(c, 13));
    let g = vals(x.len(), 14);
    let gn = |xx: &[f64], ww: &[f64]| {
        let (mut y, mut m, mut r) = (
            vec![0.0; xx.len()],
            vec![0.0; n * groups],
            vec![0.0; n * groups],
        );
        group_norm_forward(n, c, s, groups, 1e-5, ww, &b, xx, &mut y, &mut m, &mut r).unwrap();
        (y, m, r)
    };
    let (_, m, r) = gn(&x, &wt);
    let (mut gx, mut gw, mut gb) = (vec![0.0; x.len()], vec![0.0; c], vec![0.0; c]);
    group_norm_backward(
        n, c, s, groups, &wt, &x, &m, &r, &g, &mut gx, &mut gw, &mut gb,
    )
    .unwrap();
    close(&gx, &fd(&x, &|z| dot(&gn(z, &wt).0, &g)), 1e-6, "gn dx");
    close(&gw, &fd(&wt, &|z| dot(&gn(&x, z).0, &g)), 1e-6, "gn dw");

    let bn = |xx: &[f64], ww: &[f64]| {
        let (mut y, mut m, mut is) = (vec![0.0; xx.len()], vec![0.0; c], vec![0.0; c]);
        batch_norm_train_forward(
            n,
            c,
            s,
            1e-5,
            0.1,
            ww,
            &b,
            xx,
            &mut y,
            &mut m,
            &mut is,
            &mut [],
            &mut [],
        )
        .unwrap();
        (y, m, is)
    };
    let (_, m, is) = bn(&x, &wt);
    batch_norm_backward(
        n, c, s, true, &wt, &x, &m, &is, &g, &mut gx, &mut gw, &mut gb,
    )
    .unwrap();
    close(&gx, &fd(&x, &|z| dot(&bn(z, &wt).0, &g)), 1e-6, "bn dx");
    close(&gw, &fd(&wt, &|z| dot(&bn(&x, z).0, &g)), 1e-6, "bn dw");
}

#[test]
fn lrn_weight_norm_spectral_gradients() {
    let (n, c, s) = (2, 6, 3);
    let x = vals(n * c * s, 15);
    let g = vals(x.len(), 16);
    for size in [3, 4] {
        let f = |z: &[f64]| {
            let mut y = vec![0.0; z.len()];
            lrn_forward(n, c, s, size, 0.3, 0.75, 1.0, z, &mut y).unwrap();
            dot(&y, &g)
        };
        let mut gx = vec![0.0; x.len()];
        lrn_backward(n, c, s, size, 0.3, 0.75, 1.0, &x, &g, &mut gx).unwrap();
        close(&gx, &fd(&x, &f), 1e-6, "lrn");
    }
    let (r, k) = (4, 5);
    let v = vals(r * k, 17);
    let gg: Vec<f64> = vals(r, 18).iter().map(|q| q + 3.0).collect();
    let gw = vals(r * k, 19);
    let wn = |vv: &[f64], ggg: &[f64]| {
        let (mut w, mut nr) = (vec![0.0; r * k], vec![0.0; r]);
        weight_norm_forward(r, k, vv, ggg, &mut w, &mut nr).unwrap();
        (w, nr)
    };
    let (_, nr) = wn(&v, &gg);
    let (mut gv, mut dg) = (vec![0.0; r * k], vec![0.0; r]);
    weight_norm_backward(r, k, &v, &gg, &nr, &gw, &mut gv, &mut dg).unwrap();
    close(&gv, &fd(&v, &|z| dot(&wn(z, &gg).0, &gw)), 1e-6, "wn dv");
    close(&dg, &fd(&gg, &|z| dot(&wn(&v, z).0, &gw)), 1e-6, "wn dg");
    // spectral norm with u, v held fixed (iters = 0), as PyTorch's gradient
    let (mut u, mut vv) = (vals(r, 20), vals(k, 21));
    let mut out = vec![0.0; r * k];
    let sigma = spectral_norm_forward(r, k, 0, 1e-12, &v, &mut u, &mut vv, &mut out).unwrap();
    let mut gs = vec![0.0; r * k];
    spectral_norm_backward(r, k, sigma, &v, &u, &vv, &gw, &mut gs).unwrap();
    let f = |z: &[f64]| {
        let (mut uu, mut v2, mut o) = (u.clone(), vv.clone(), vec![0.0; r * k]);
        spectral_norm_forward(r, k, 0, 1e-12, z, &mut uu, &mut v2, &mut o).unwrap();
        dot(&o, &gw)
    };
    close(&gs, &fd(&v, &f), 1e-6, "spectral");
}

#[test]
fn dropout_masks() {
    let x = vec![1.0f64; 100_000];
    let (mut y, mut m) = (vec![0.0; x.len()], vec![0u8; x.len()]);
    dropout_forward(0.25, 42, &x, &mut y, &mut m).unwrap();
    let kept = m.iter().filter(|&&v| v == 1).count() as f64 / x.len() as f64;
    assert!((kept - 0.75).abs() < 0.01, "kept {kept}");
    let (mut y2, mut m2) = (vec![0.0; x.len()], vec![0u8; x.len()]);
    dropout_forward(0.25, 42, &x, &mut y2, &mut m2).unwrap();
    assert_eq!(m, m2, "same seed, same mask");
    let mut gx = vec![0.0; x.len()];
    dropout_backward(0.25, &m, &x, &mut gx).unwrap();
    assert_eq!(gx, y);
    let mut z = vec![0.0; 6];
    scale_rows(3, &[2.0, 0.0], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &mut z).unwrap();
    assert_eq!(z, vec![2.0, 4.0, 6.0, 0.0, 0.0, 0.0]);
}

#[test]
fn point_losses_gradients() {
    let n = 40;
    let a = vals(n, 22);
    let b = vals(n, 23);
    let probs: Vec<f64> = vals(n, 24).iter().map(|v| 0.5 + v * 0.2).collect();
    let bits: Vec<f64> = vals(n, 25)
        .iter()
        .map(|v| if *v > 0.0 { 1.0 } else { 0.0 })
        .collect();
    let signs: Vec<f64> = bits.iter().map(|v| v * 2.0 - 1.0).collect();
    let pos: Vec<f64> = vals(n, 26).iter().map(|v| v.abs() + 0.3).collect();
    let cases: Vec<PointCase> = vec![
        (PointKind::Mse, 0.0, 0.0, a.clone(), b.clone(), vec![]),
        (PointKind::L1, 0.0, 0.0, a.clone(), b.clone(), vec![]),
        (PointKind::SmoothL1, 0.7, 0.0, a.clone(), b.clone(), vec![]),
        (PointKind::Huber, 0.7, 0.0, a.clone(), b.clone(), vec![]),
        (
            PointKind::Bce,
            0.0,
            0.0,
            probs.clone(),
            bits.clone(),
            vec![],
        ),
        (
            PointKind::BceLogits,
            0.0,
            0.0,
            a.clone(),
            bits.clone(),
            vec![],
        ),
        (PointKind::Quantile, 0.3, 0.0, a.clone(), b.clone(), vec![]),
        (PointKind::Kl, 0.0, 0.0, a.clone(), probs.clone(), vec![]),
        (PointKind::Kl, 1.0, 0.0, a.clone(), b.clone(), vec![]),
        (
            PointKind::PoissonNll,
            1.0,
            1e-8,
            a.clone(),
            pos.clone(),
            vec![],
        ),
        (
            PointKind::PoissonNll,
            0.0,
            1e-8,
            pos.clone(),
            probs.clone(),
            vec![],
        ),
        (
            PointKind::HingeEmbedding,
            0.8,
            0.0,
            a.clone(),
            signs.clone(),
            vec![],
        ),
        (
            PointKind::MarginRanking,
            0.3,
            0.0,
            a.clone(),
            b.clone(),
            signs.clone(),
        ),
        (
            PointKind::GaussianNll,
            0.0,
            1e-6,
            a.clone(),
            b.clone(),
            pos.clone(),
        ),
        (
            PointKind::SigmoidFocal,
            0.25,
            2.0,
            a.clone(),
            bits.clone(),
            vec![],
        ),
    ];
    for (k, p0, p1, x, y, c) in cases {
        let three = !c.is_empty();
        let (mut ga, mut gb, mut gc) = (
            vec![0.0; n],
            vec![0.0; n],
            vec![0.0; if three { n } else { 0 }],
        );
        point_loss_backward(k, p0, p1, &x, &y, &c, 1.0, &mut ga, &mut gb, &mut gc).unwrap();
        let fa = |z: &[f64]| point_loss_forward(k, p0, p1, z, &y, &c, 1.0).unwrap();
        close(&ga, &fd(&x, &fa), 1e-5, &format!("{k:?} da"));
        if matches!(
            k,
            PointKind::Mse
                | PointKind::L1
                | PointKind::SmoothL1
                | PointKind::Huber
                | PointKind::Quantile
                | PointKind::MarginRanking
                | PointKind::GaussianNll
        ) {
            let fb = |z: &[f64]| point_loss_forward(k, p0, p1, &x, z, &c, 1.0).unwrap();
            close(&gb, &fd(&y, &fb), 1e-5, &format!("{k:?} db"));
        }
        if k == PointKind::GaussianNll {
            let fc = |z: &[f64]| point_loss_forward(k, p0, p1, &x, &y, z, 1.0).unwrap();
            close(&gc, &fd(&c, &fc), 1e-5, "gaussian dvar");
        }
    }
}

#[test]
fn class_and_row_losses_gradients() {
    let (r, w) = (6, 5);
    let x = vals(r * w, 27);
    let t: Vec<i64> = vec![0, 4, 2, 2, 1, 3];
    for (k, p0, p1) in [
        (ClassKind::CrossEntropy, 0.0, 0.0),
        (ClassKind::CrossEntropy, 0.1, 0.0),
        (ClassKind::Focal, 2.0, 0.0),
        (ClassKind::Nll, 0.0, 0.0),
        (ClassKind::MultiMargin, 1.0, 0.5),
        (ClassKind::MultiMargin, 2.0, 1.0),
    ] {
        let mut gx = vec![0.0; r * w];
        class_loss_backward(k, p0, p1, r, w, &x, &t, 1.0, &mut gx).unwrap();
        let f = |z: &[f64]| class_loss_forward(k, p0, p1, r, w, z, &t, 1.0).unwrap();
        close(&gx, &fd(&x, &f), 1e-5, &format!("{k:?}"));
    }
    let p: Vec<f64> = vals(r * w, 28).iter().map(|v| 0.5 + v * 0.2).collect();
    let tt: Vec<f64> = vals(r * w, 29)
        .iter()
        .map(|v| if *v > 0.0 { 1.0 } else { 0.0 })
        .collect();
    let gl = vals(r, 30);
    let mut gp = vec![0.0; r * w];
    tversky_backward(r, w, 0.3, 0.7, 0.5, &p, &tt, &gl, &mut gp).unwrap();
    let f = |z: &[f64]| {
        let mut l = vec![0.0; r];
        tversky_forward(r, w, 0.3, 0.7, 0.5, z, &tt, &mut l).unwrap();
        dot(&l, &gl)
    };
    close(&gp, &fd(&p, &f), 1e-6, "tversky");
    let (x1, x2) = (vals(r * w, 31), vals(r * w, 32));
    let y = vec![1.0, -1.0, 1.0, -1.0, -1.0, 1.0];
    let (mut g1, mut g2) = (vec![0.0; r * w], vec![0.0; r * w]);
    cosine_embedding_backward(r, w, -0.2, &x1, &x2, &y, &gl, &mut g1, &mut g2).unwrap();
    let f1 = |z: &[f64]| {
        let mut l = vec![0.0; r];
        cosine_embedding_forward(r, w, -0.2, z, &x2, &y, &mut l).unwrap();
        dot(&l, &gl)
    };
    close(&g1, &fd(&x1, &f1), 1e-6, "cosine d1");
    let x3 = vals(r * w, 33);
    for swap in [false, true] {
        let (mut ga, mut gpp, mut gn) = (vec![0.0; r * w], vec![0.0; r * w], vec![0.0; r * w]);
        triplet_backward(
            r, w, 1.5, 1e-6, swap, &x1, &x2, &x3, &gl, &mut ga, &mut gpp, &mut gn,
        )
        .unwrap();
        let fa = |z: &[f64]| {
            let mut l = vec![0.0; r];
            triplet_forward(r, w, 1.5, 1e-6, swap, z, &x2, &x3, &mut l).unwrap();
            dot(&l, &gl)
        };
        let fnn = |z: &[f64]| {
            let mut l = vec![0.0; r];
            triplet_forward(r, w, 1.5, 1e-6, swap, &x1, &x2, z, &mut l).unwrap();
            dot(&l, &gl)
        };
        close(&ga, &fd(&x1, &fa), 1e-6, "triplet da");
        close(&gn, &fd(&x3, &fnn), 1e-6, "triplet dn");
    }
}

#[test]
fn ssl_losses_gradients() {
    let (n, d) = (7, 4);
    let za = vals(n * d, 34);
    let zb = vals(n * d, 35);
    let k = VicregCoeffs {
        sim: 25.0,
        std: 25.0,
        cov: 1.0,
        gamma: 1.0,
        eps: 1e-4,
    };
    let (mut ga, mut gb) = (vec![0.0; n * d], vec![0.0; n * d]);
    vicreg(n, d, k, &za, &zb, true, &mut ga, &mut gb).unwrap();
    let f = |z: &[f64]| vicreg(n, d, k, z, &zb, false, &mut [], &mut []).unwrap();
    close(&ga, &fd(&za, &f), 1e-5, "vicreg da");
    barlow_twins(n, d, 0.0051, 1e-5, &za, &zb, true, &mut ga, &mut gb).unwrap();
    let fb = |z: &[f64]| barlow_twins(n, d, 0.0051, 1e-5, &za, z, false, &mut [], &mut []).unwrap();
    close(&gb, &fd(&zb, &fb), 1e-5, "barlow db");
    let (vs, vt, kk) = (3, 2, 5);
    let s = vals(vs * n * kk, 36);
    let t = vals(vt * n * kk, 37);
    let c = vals(kk, 38);
    let mut gs = vec![0.0; s.len()];
    dino(vs, vt, n, kk, 0.1, 0.04, &s, &t, &c, true, &mut gs).unwrap();
    let fd_ = |z: &[f64]| dino(vs, vt, n, kk, 0.1, 0.04, z, &t, &c, false, &mut []).unwrap();
    close(&gs, &fd(&s, &fd_), 1e-5, "dino");
}

/// Probability of the label sequence by summing over every alignment (tiny problems only).
fn ctc_brute(lp: &[f64], t: usize, c: usize, blank: usize, label: &[usize]) -> f64 {
    let mut total = 0.0;
    let mut path = vec![0usize; t];
    loop {
        // collapse repeats, then drop blanks
        let mut out = Vec::new();
        let mut prev = usize::MAX;
        for &k in &path {
            if k != prev && k != blank {
                out.push(k);
            }
            prev = k;
        }
        if out == label {
            total += path
                .iter()
                .enumerate()
                .map(|(i, &k)| lp[i * c + k].exp())
                .product::<f64>();
        }
        let mut i = 0;
        loop {
            if i == t {
                return -total.ln();
            }
            path[i] += 1;
            if path[i] < c {
                break;
            }
            path[i] = 0;
            i += 1;
        }
    }
}

#[test]
fn ctc_against_brute_force() {
    let (t, c) = (5, 3);
    let raw = vals(t * c, 39);
    let mut lp = raw.clone();
    for row in lp.chunks_mut(c) {
        let m = row.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let s: f64 = row.iter().map(|v| (v - m).exp()).sum::<f64>().ln() + m;
        row.iter_mut().for_each(|v| *v -= s);
    }
    for label in [vec![1usize, 2], vec![1, 1], vec![2], vec![]] {
        let targets: Vec<i64> = label.iter().map(|&v| v as i64).collect();
        let sh = CtcShape {
            t,
            n: 1,
            c,
            blank: 0,
        };
        let mut nll = vec![0.0];
        let mut grad = vec![0.0; t * c];
        ctc(
            sh,
            &lp,
            &targets,
            &[t as i64],
            &[label.len() as i64],
            &mut nll,
            &[1.0],
            false,
            Some(&mut grad),
        )
        .unwrap();
        let want = ctc_brute(&lp, t, c, 0, &label);
        assert!(
            (nll[0] - want).abs() < 1e-10,
            "{label:?}: {} vs {want}",
            nll[0]
        );
        // PyTorch's gradient is the one with respect to the logits behind log_softmax
        let f = |z: &[f64]| {
            let mut l = z.to_vec();
            for row in l.chunks_mut(c) {
                let m = row.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                let s: f64 = row.iter().map(|v| (v - m).exp()).sum::<f64>().ln() + m;
                row.iter_mut().for_each(|v| *v -= s);
            }
            ctc_brute(&l, t, c, 0, &label)
        };
        close(&grad, &fd(&raw, &f), 1e-6, &format!("ctc grad {label:?}"));
    }
}

/// Small calls of every kernel, for Miri (`cargo miri test -- miri_safe`).
#[test]
fn miri_safe_b2x() {
    let x = [0.5f32, -1.0, 2.0, -0.25];
    let mut y = [0.0f32; 4];
    let mut gx = [0.0f32; 4];
    unary_forward(UnaryKind::Elu, 1.0, 0.0, &x, &mut y).unwrap();
    unary_backward(UnaryKind::Elu, 1.0, 0.0, &x, &x, &mut gx).unwrap();
    softmax_forward(2, 2, false, 1.0, &x, &mut y).unwrap();
    softmax_backward(2, 2, true, 1.0, &y, &x, &mut gx).unwrap();
    let (mut m, mut r) = ([0.0f32; 2], [0.0f32; 2]);
    layer_norm_forward(2, 2, 1e-5, &[], &[], &x, &mut y, &mut m, &mut r).unwrap();
    let (mut a, mut b) = ([0.0f32; 2], [0.0f32; 2]);
    layer_norm_backward(2, 2, &[], &x, &m, &r, &x, &mut gx, &mut a, &mut b).unwrap();
    let l = point_loss_forward(PointKind::Huber, 1.0, 0.0, &x, &y, &[], 4.0).unwrap();
    assert!(l.is_finite());
    let mut mask = [0u8; 4];
    dropout_forward(0.5, 1, &x, &mut y, &mut mask).unwrap();
    let mut loss = [0.0f32; 2];
    tversky_forward(
        2,
        2,
        0.5,
        0.5,
        1.0,
        &[0.5f32, 0.5, 0.2, 0.9],
        &[1.0f32, 0.0, 0.0, 1.0],
        &mut loss,
    )
    .unwrap();
    let c = class_loss_forward(ClassKind::CrossEntropy, 0.0, 0.0, 2, 2, &x, &[0, 1], 2.0).unwrap();
    assert!(c.is_finite());
}
