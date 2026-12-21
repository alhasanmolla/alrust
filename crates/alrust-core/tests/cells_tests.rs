// SPDX-License-Identifier: MIT OR Apache-2.0
//! Fused cells against plain float64 equations and finite differences.

use alrust_core::cells::{
    Cell, CellGrads, CellInput, IndRnn, MinGru, MinLstm, Qrnn, RgLru, Sru, cell_backward,
    cell_forward,
};
use alrust_core::scan::Lanes;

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

fn sig(v: f64) -> f64 {
    1.0 / (1.0 + (-v).exp())
}

const BS: [usize; 5] = [4, 4, 3, 1, 1];
const W: usize = 3;

/// The equations of one cell, written out independently of `alrust_core::cells`.
/// `(gates of this value, x, prev, column) -> (state, output)`.
type Reference = fn(&[f64], f64, f64, usize, &[f64], &[f64]) -> (f64, f64);

fn reference_run(
    k: usize,
    eq: Reference,
    u: &[f64],
    x: &[f64],
    s0: &[f64],
    p1: &[f64],
    p2: &[f64],
) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let mut off = vec![0];
    for &b in &BS {
        off.push(off.last().unwrap() + b);
    }
    let n = off[BS.len()] * W;
    let (mut s, mut y, mut last) = (vec![0.0; n], vec![0.0; n], s0.to_vec());
    for (t, &b) in BS.iter().enumerate() {
        for r in 0..b {
            for j in 0..W {
                let row = off[t] + r;
                let gates: Vec<f64> = (0..k).map(|m| u[(row * k + m) * W + j]).collect();
                let xv = if x.is_empty() { 0.0 } else { x[row * W + j] };
                let (sv, yv) = eq(&gates, xv, last[r * W + j], j, p1, p2);
                s[row * W + j] = sv;
                y[row * W + j] = yv;
                last[r * W + j] = sv;
            }
        }
    }
    (s, y, last)
}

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

/// Runs one cell kernel, compares it with `eq`, and checks every gradient by finite differences.
/// `make(p1, p2)` builds the cell from its per-column parameters.
fn check<C: Cell<f64>>(name: &str, eq: Reference, make: impl Fn(&[f64], &[f64]) -> C) {
    let lanes = Lanes::new(&BS, W).unwrap();
    let (n, s) = (lanes.tokens() * W, BS[0] * W);
    let u = lcg(1, C::K * n, -2.0, 2.0);
    let x = if C::X { lcg(2, n, -1.0, 1.0) } else { vec![] };
    let s0 = lcg(3, s, -1.0, 1.0);
    let p1 = if C::PARAMS >= 1 {
        lcg(4, W, -1.0, 1.0)
    } else {
        vec![]
    };
    let p2 = if C::PARAMS >= 2 {
        lcg(5, W, -1.0, 1.0)
    } else {
        vec![]
    };
    let run = |u: &[f64], x: &[f64], s0: &[f64], p1: &[f64], p2: &[f64]| {
        let cell = make(p1, p2);
        let (mut st, mut y, mut sn) = (
            vec![0.0; n],
            vec![0.0; if C::OUTPUT { n } else { 0 }],
            vec![0.0; s],
        );
        cell_forward(
            &cell,
            &lanes,
            CellInput { u, x, s_0: s0 },
            &mut st,
            &mut y,
            &mut sn,
        )
        .unwrap();
        let out = if C::OUTPUT { y } else { st.clone() };
        (st, out, sn)
    };
    let (st, out, sn) = run(&u, &x, &s0, &p1, &p2);
    let (rs, ry, rn) = reference_run(C::K, eq, &u, &x, &s0, &p1, &p2);
    close(&st, &rs, 1e-12, &format!("{name} state"));
    close(&out, &ry, 1e-12, &format!("{name} output"));
    close(&sn, &rn, 1e-12, &format!("{name} final state"));

    let gy = lcg(6, n, -1.0, 1.0);
    let gn = lcg(7, s, -1.0, 1.0);
    let loss = |u: &[f64], x: &[f64], s0: &[f64], p1: &[f64], p2: &[f64]| {
        let (_, out, sn) = run(u, x, s0, p1, p2);
        out.iter().zip(&gy).map(|(a, b)| a * b).sum::<f64>()
            + sn.iter().zip(&gn).map(|(a, b)| a * b).sum::<f64>()
    };
    let cell = make(&p1, &p2);
    let mut gu = vec![0.0; C::K * n];
    let mut gx = vec![0.0; x.len()];
    let mut g1 = vec![0.0; if C::PARAMS >= 1 { s } else { 0 }];
    let mut g2 = vec![0.0; if C::PARAMS >= 2 { s } else { 0 }];
    let mut g0 = vec![0.0; s];
    let grads = CellGrads {
        u: &mut gu,
        x: &mut gx,
        p1: &mut g1,
        p2: &mut g2,
        s_0: &mut g0,
    };
    cell_backward(
        &cell,
        &lanes,
        CellInput {
            u: &u,
            x: &x,
            s_0: &s0,
        },
        &st,
        &gy,
        &gn,
        grads,
    )
    .unwrap();
    let per_column = |g: &[f64]| -> Vec<f64> {
        (0..W)
            .map(|j| (0..BS[0]).map(|r| g[r * W + j]).sum())
            .collect()
    };
    let tol = 1e-6;
    close(
        &gu,
        &numeric(&u, |v| loss(v, &x, &s0, &p1, &p2)),
        tol,
        &format!("{name} grad u"),
    );
    close(
        &g0,
        &numeric(&s0, |v| loss(&u, &x, v, &p1, &p2)),
        tol,
        &format!("{name} grad s0"),
    );
    if C::X {
        close(
            &gx,
            &numeric(&x, |v| loss(&u, v, &s0, &p1, &p2)),
            tol,
            &format!("{name} grad x"),
        );
    }
    if C::PARAMS >= 1 {
        close(
            &per_column(&g1),
            &numeric(&p1, |v| loss(&u, &x, &s0, v, &p2)),
            tol,
            &format!("{name} grad p1"),
        );
    }
    if C::PARAMS >= 2 {
        close(
            &per_column(&g2),
            &numeric(&p2, |v| loss(&u, &x, &s0, &p1, v)),
            tol,
            &format!("{name} grad p2"),
        );
    }
}

#[test]
fn min_gru() {
    check(
        "minGRU",
        |g, _, p, _, _, _| {
            let z = sig(g[0]);
            let s = (1.0 - z) * p + z * g[1];
            (s, s)
        },
        |_, _| MinGru,
    );
}

#[test]
fn min_lstm() {
    check(
        "minLSTM",
        |g, _, p, _, _, _| {
            let (f, i) = (sig(g[0]), sig(g[1]));
            let s = f / (f + i) * p + i / (f + i) * g[2];
            (s, s)
        },
        |_, _| MinLstm,
    );
}

#[test]
fn qrnn() {
    check(
        "QRNN",
        |g, _, p, _, _, _| {
            let (z, f, o) = (g[0].tanh(), sig(g[1]), sig(g[2]));
            let c = f * p + (1.0 - f) * z;
            (c, o * c)
        },
        |_, _| Qrnn,
    );
}

#[test]
fn rg_lru() {
    const C: f64 = 8.0;
    check(
        "RG-LRU",
        |g, x, p, j, lambda, _| {
            let (r, i) = (sig(g[0]), sig(g[1]));
            let a = sig(lambda[j]).powf(C * r);
            let s = a * p + (1.0 - a * a).sqrt() * (i * x);
            (s, s)
        },
        |p1, _| RgLru::new(p1, C),
    );
}

#[test]
fn indrnn() {
    check(
        "IndRNN relu",
        |g, _, p, j, v, _| {
            let s = (g[0] + v[j] * p).max(0.0);
            (s, s)
        },
        |p1, _| IndRnn {
            v: p1.to_vec(),
            relu: true,
        },
    );
    check(
        "IndRNN tanh",
        |g, _, p, j, v, _| {
            let s = (g[0] + v[j] * p).tanh();
            (s, s)
        },
        |p1, _| IndRnn {
            v: p1.to_vec(),
            relu: false,
        },
    );
}

#[test]
fn sru() {
    check(
        "SRU",
        |g, x, p, j, vf, vr| {
            let f = sig(g[1] + vf[j] * p);
            let r = sig(g[2] + vr[j] * p);
            let c = f * p + (1.0 - f) * g[0];
            (c, r * c + (1.0 - r) * x)
        },
        |p1, p2| Sru {
            v_f: p1.to_vec(),
            v_r: p2.to_vec(),
        },
    );
}

#[test]
fn f32_cells_match_f64() {
    // The f32 kernels use a polynomial exp: their error must stay at the level of f32 rounding.
    let lanes = Lanes::new(&BS, W).unwrap();
    let (n, s) = (lanes.tokens() * W, BS[0] * W);
    let u64_ = lcg(9, 3 * n, -6.0, 6.0);
    let s064 = lcg(10, s, -1.0, 1.0);
    let u32_: Vec<f32> = u64_.iter().map(|&v| v as f32).collect();
    let s032: Vec<f32> = s064.iter().map(|&v| v as f32).collect();
    let (mut a, mut ya, mut na) = (vec![0.0f64; n], vec![0.0f64; n], vec![0.0f64; s]);
    let (mut b, mut yb, mut nb) = (vec![0.0f32; n], vec![0.0f32; n], vec![0.0f32; s]);
    cell_forward(
        &Qrnn,
        &lanes,
        CellInput {
            u: &u64_,
            x: &[],
            s_0: &s064,
        },
        &mut a,
        &mut ya,
        &mut na,
    )
    .unwrap();
    cell_forward(
        &Qrnn,
        &lanes,
        CellInput {
            u: &u32_,
            x: &[],
            s_0: &s032,
        },
        &mut b,
        &mut yb,
        &mut nb,
    )
    .unwrap();
    for (x, y) in ya.iter().zip(&yb) {
        assert!((x - f64::from(*y)).abs() < 2e-6, "{x} vs {y}");
    }
    for v in [
        -100.0f32, -87.5, -20.0, -1e-3, 0.0, 1e-3, 0.5, 20.0, 87.5, 100.0,
    ] {
        let want = f64::from(v).exp();
        let got = f64::from(alrust_core::gemm::KernelFloat::exp_fast(v));
        let ok = if want < 1.2e-38 {
            got < 2e-38
        } else if want > 3.0e38 {
            got > 1e38
        } else {
            ((got - want) / want).abs() < 3e-7
        };
        assert!(ok, "exp({v}) = {got}, expected {want}");
    }
    assert!(alrust_core::gemm::KernelFloat::exp_fast(f32::NAN).is_nan());
}

#[test]
fn wrong_sizes_are_errors() {
    let lanes = Lanes::new(&BS, W).unwrap();
    let (n, s) = (lanes.tokens() * W, BS[0] * W);
    let u = vec![0.0f64; 2 * n - 1];
    let r = cell_forward(
        &MinGru,
        &lanes,
        CellInput {
            u: &u,
            x: &[],
            s_0: &vec![0.0; s],
        },
        &mut vec![0.0; n],
        &mut [],
        &mut vec![0.0; s],
    );
    assert!(r.is_err());
    let u = vec![0.0f64; 3 * n];
    let r = cell_forward(
        &Qrnn,
        &lanes,
        CellInput {
            u: &u,
            x: &[],
            s_0: &vec![0.0; s],
        },
        &mut vec![0.0; n],
        &mut [],
        &mut vec![0.0; s],
    );
    assert!(r.is_err(), "QRNN needs an output buffer");
}

/// Small enough for Miri, which checks the unsafe writes.
#[test]
fn miri_safe_cells() {
    let bs = [3usize, 2, 1];
    let lanes = Lanes::new(&bs, 2).unwrap();
    let (n, s) = (lanes.tokens() * 2, 6);
    let u = lcg(11, 3 * n, -1.0, 1.0);
    let x = lcg(12, n, -1.0, 1.0);
    let p = lcg(13, 2, -1.0, 1.0);
    let s0 = vec![0.1; s];
    let cell = Sru {
        v_f: p.clone(),
        v_r: p.clone(),
    };
    let (mut st, mut y, mut sn) = (vec![0.0; n], vec![0.0; n], vec![0.0; s]);
    cell_forward(
        &cell,
        &lanes,
        CellInput {
            u: &u,
            x: &x,
            s_0: &s0,
        },
        &mut st,
        &mut y,
        &mut sn,
    )
    .unwrap();
    let (mut gu, mut gx, mut g1, mut g2, mut g0) = (
        vec![0.0; 3 * n],
        vec![0.0; n],
        vec![0.0; s],
        vec![0.0; s],
        vec![0.0; s],
    );
    let grads = CellGrads {
        u: &mut gu,
        x: &mut gx,
        p1: &mut g1,
        p2: &mut g2,
        s_0: &mut g0,
    };
    cell_backward(
        &cell,
        &lanes,
        CellInput {
            u: &u,
            x: &x,
            s_0: &s0,
        },
        &st,
        &y,
        &sn,
        grads,
    )
    .unwrap();
    assert!(gu.iter().all(|v| v.is_finite()));
}
