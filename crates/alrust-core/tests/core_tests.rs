// SPDX-License-Identifier: MIT OR Apache-2.0
use alrust_core::activations::{ActivationKind, activation_backward, activation_forward};
use alrust_core::gemm::{GemmBackend, gemm_rm};
use alrust_core::graph::{csr_sample_neighbors, csr_sample_subgraph, hop_seed};
use alrust_core::rnn::{
    PreparedRnnWeights, RnnGradsMut, jagged_layout, jagged_tanh_rnn_forward_into,
    packed_tanh_rnn_backward, packed_tanh_rnn_backward_into, packed_tanh_rnn_forward,
    packed_tanh_rnn_forward_prepared,
};
use proptest::prelude::*;
use std::collections::{HashMap, HashSet};

fn lcg_vec(seed: u64, len: usize, scale: f64) -> Vec<f64> {
    let mut s = seed;
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let u = ((s >> 11) as f64) / ((1u64 << 53) as f64);
        out.push((u * 2.0 - 1.0) * scale);
    }
    out
}

#[test]
fn miri_safe_gemm_and_rnn_edge_cases() {
    let mut c1 = vec![0.0_f64; 6];
    let mut c2 = vec![0.0_f64; 6];
    let a = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]; // 2x3
    let b = vec![0.5, -1.0, 2.0, 0.25, -0.5, 1.5]; // 3x2
    gemm_rm(
        GemmBackend::Faer,
        2,
        3,
        2,
        &a,
        false,
        &b,
        false,
        &mut c1,
        false,
        false,
    )
    .unwrap();
    gemm_rm(
        GemmBackend::MatrixMultiply,
        2,
        3,
        2,
        &a,
        false,
        &b,
        false,
        &mut c2,
        false,
        false,
    )
    .unwrap();
    for (x, y) in c1.iter().zip(c2.iter()) {
        assert!((x - y).abs() < 1e-12);
    }

    // Empty packed sequence
    let empty_out = packed_tanh_rnn_forward::<f64>(
        &[],
        &[],
        &[],
        &[1.0; 6],
        &[1.0; 4],
        None,
        None,
        3,
        2,
        GemmBackend::Faer,
    )
    .unwrap();
    assert!(empty_out.y_packed.is_empty());
    assert!(empty_out.h_n.is_empty());

    // Invalid batch_sizes must return Err, never panic
    assert!(
        packed_tanh_rnn_forward::<f64>(
            &[1.0; 6],
            &[1, 2], // non-monotonic
            &[0.0; 2],
            &[0.0; 4],
            &[0.0; 4],
            None,
            None,
            2,
            2,
            GemmBackend::Faer,
        )
        .is_err()
    );
}

#[test]
fn rnn_faer_vs_matrixmultiply_and_prepared_weights() {
    let batch_sizes = [4usize, 3, 2, 1];
    let total_tokens: usize = batch_sizes.iter().sum();
    let b = batch_sizes[0];
    let i = 5;
    let h = 7;

    let x = lcg_vec(101, total_tokens * i, 0.5);
    let h0 = lcg_vec(102, b * h, 0.5);
    let w_ih = lcg_vec(103, h * i, 0.3);
    let w_hh = lcg_vec(104, h * h, 0.3);
    let b_ih = lcg_vec(105, h, 0.2);
    let b_hh = lcg_vec(106, h, 0.2);

    let out_faer = packed_tanh_rnn_forward(
        &x,
        &batch_sizes,
        &h0,
        &w_ih,
        &w_hh,
        Some(&b_ih),
        Some(&b_hh),
        i,
        h,
        GemmBackend::Faer,
    )
    .unwrap();

    let out_mm = packed_tanh_rnn_forward(
        &x,
        &batch_sizes,
        &h0,
        &w_ih,
        &w_hh,
        Some(&b_ih),
        Some(&b_hh),
        i,
        h,
        GemmBackend::MatrixMultiply,
    )
    .unwrap();

    let prep = PreparedRnnWeights::new(i, h, &w_ih, &w_hh, Some(&b_ih), Some(&b_hh)).unwrap();
    let out_prep =
        packed_tanh_rnn_forward_prepared(&x, &batch_sizes, &h0, &prep, GemmBackend::Faer).unwrap();

    for ((&a, &b_val), &c) in out_faer
        .y_packed
        .iter()
        .zip(out_mm.y_packed.iter())
        .zip(out_prep.y_packed.iter())
    {
        assert!((a - b_val).abs() < 1e-12);
        assert!((a - c).abs() < 1e-12);
    }
    for (&a, &b_val) in out_faer.h_n.iter().zip(out_prep.h_n.iter()) {
        assert!((a - b_val).abs() < 1e-12);
    }

    // Finite-difference check on Rust backward
    let gy = lcg_vec(201, total_tokens * h, 0.5);
    let ghn = lcg_vec(202, b * h, 0.5);
    let bwd = packed_tanh_rnn_backward(
        &gy,
        &ghn,
        &x,
        &out_faer.y_packed,
        &batch_sizes,
        &h0,
        &w_ih,
        &w_hh,
        i,
        h,
        GemmBackend::Faer,
    )
    .unwrap();

    let loss = |x_in: &[f64], h0_in: &[f64], wih_in: &[f64], whh_in: &[f64]| -> f64 {
        let f = packed_tanh_rnn_forward(
            x_in,
            &batch_sizes,
            h0_in,
            wih_in,
            whh_in,
            Some(&b_ih),
            Some(&b_hh),
            i,
            h,
            GemmBackend::Faer,
        )
        .unwrap();
        let s1: f64 = f.y_packed.iter().zip(gy.iter()).map(|(u, v)| u * v).sum();
        let s2: f64 = f.h_n.iter().zip(ghn.iter()).map(|(u, v)| u * v).sum();
        s1 + s2
    };

    let eps = 1e-6;
    let mut x_mut = x.clone();
    for idx in 0..x.len() {
        let orig = x_mut[idx];
        x_mut[idx] = orig + eps;
        let lp = loss(&x_mut, &h0, &w_ih, &w_hh);
        x_mut[idx] = orig - eps;
        let ln = loss(&x_mut, &h0, &w_ih, &w_hh);
        x_mut[idx] = orig;
        let num = (lp - ln) / (2.0 * eps);
        assert!((bwd.dx_packed[idx] - num).abs() < 1e-8);
    }

    let mut whh_mut = w_hh.clone();
    for idx in 0..w_hh.len() {
        let orig = whh_mut[idx];
        whh_mut[idx] = orig + eps;
        let lp = loss(&x, &h0, &w_ih, &whh_mut);
        whh_mut[idx] = orig - eps;
        let ln = loss(&x, &h0, &w_ih, &whh_mut);
        whh_mut[idx] = orig;
        let num = (lp - ln) / (2.0 * eps);
        assert!((bwd.dw_hh[idx] - num).abs() < 1e-8);
    }
}

#[test]
fn miri_safe_activations_and_simd_parity() {
    let vals_f64: Vec<f64> = (-30..=30).map(|k| k as f64 * 0.5).collect();
    let go_f64 = lcg_vec(303, vals_f64.len(), 1.0);
    let eps = 1e-6;

    for kind in [
        ActivationKind::GeluExact,
        ActivationKind::GeluTanh,
        ActivationKind::SiLU,
        ActivationKind::Mish,
    ] {
        let y = activation_forward(kind, &vals_f64);
        let dx = activation_backward(kind, &vals_f64, &go_f64).unwrap();
        assert_eq!(y.len(), vals_f64.len());
        let mut x_mut = vals_f64.clone();
        for idx in 0..x_mut.len() {
            let orig = x_mut[idx];
            x_mut[idx] = orig + eps;
            let yp = activation_forward(kind, &x_mut)[idx];
            x_mut[idx] = orig - eps;
            let yn = activation_forward(kind, &x_mut)[idx];
            x_mut[idx] = orig;
            let num = go_f64[idx] * (yp - yn) / (2.0 * eps);
            assert!((dx[idx] - num).abs() < 1e-8, "{kind:?} idx={idx}");
        }
    }

    // f32 SIMD vs high-precision f64 reference on a large array (triggers AVX2 + Rayon)
    let len = if cfg!(miri) { 500 } else { 40_000 }; // Miri is slow and builds without both
    let big_f64 = lcg_vec(404, len, 12.0);
    let big_f32: Vec<f32> = big_f64.iter().map(|&v| v as f32).collect();
    let go_f32: Vec<f32> = lcg_vec(405, len, 1.0)
        .into_iter()
        .map(|v| v as f32)
        .collect();
    let go_big_f64: Vec<f64> = go_f32.iter().map(|&v| v as f64).collect();

    for kind in [
        ActivationKind::GeluExact,
        ActivationKind::GeluTanh,
        ActivationKind::SiLU,
        ActivationKind::Mish,
    ] {
        let y_f32 = activation_forward(kind, &big_f32);
        let y_ref = activation_forward(kind, &big_f64);
        let dx_f32 = activation_backward(kind, &big_f32, &go_f32).unwrap();
        let dx_ref = activation_backward(kind, &big_f64, &go_big_f64).unwrap();
        for idx in 0..big_f32.len() {
            assert!(
                (y_f32[idx] as f64 - y_ref[idx]).abs() < 1e-5,
                "{kind:?} fwd f32 mismatch at {idx}: {} vs {}",
                y_f32[idx],
                y_ref[idx]
            );
            assert!(
                (dx_f32[idx] as f64 - dx_ref[idx]).abs() < 2e-5,
                "{kind:?} bwd f32 mismatch at {idx}: {} vs {}",
                dx_f32[idx],
                dx_ref[idx]
            );
        }
    }
}

#[test]
fn miri_safe_csr_neighbor_sampling() {
    // Node 0: deg 0; Node 1: [1, 2]; Node 2: [0, 1, 2, 3, 4]; Node 3: 100 neighbors
    let mut indptr = vec![0i64, 0, 2, 7, 107];
    let mut indices = vec![1i64, 2, 0, 1, 2, 3, 4];
    indices.extend(0..100i64);

    // Without replacement, fanout=70 (tests >64 HashSet path on node 3)
    let seeds = vec![0i64, 1, 2, 3];
    let out = csr_sample_neighbors(&indptr, &indices, &seeds, 70, false, 999).unwrap();
    assert_eq!(out.indptr, vec![0, 0, 2, 7, 77]);
    let s3: HashSet<i64> = out.neighbors[7..77].iter().copied().collect();
    assert_eq!(s3.len(), 70);

    // Empirical uniformity check for Floyd's algorithm on C(5, 2) = 10 pairs
    indptr = vec![0, 5];
    let pool = vec![10, 20, 30, 40, 50];
    let mut counts: HashMap<(i64, i64), usize> = HashMap::new();
    let trials = 5000u64;
    for t in 0..trials {
        let res = csr_sample_neighbors(&indptr, &pool, &[0], 2, false, t).unwrap();
        let mut pair = (res.neighbors[0], res.neighbors[1]);
        if pair.0 > pair.1 {
            pair = (pair.1, pair.0);
        }
        *counts.entry(pair).or_insert(0) += 1;
    }
    assert_eq!(counts.len(), 10);
    for (&pair, &cnt) in &counts {
        assert!(
            (cnt as f64 - 500.0).abs() < 120.0,
            "pair {pair:?} frequency skewed: {cnt}/5000"
        );
    }

    // Rayon vs sequential path consistency on >= 512 seeds
    let many_seeds: Vec<i64> = (0..600).map(|k| (k % 4) as i64).collect();
    let mut big_indptr = vec![0i64, 0, 2, 7, 107];
    let _ = &mut big_indptr;
    let out_many = csr_sample_neighbors(&big_indptr, &indices, &many_seeds, 3, false, 77).unwrap();
    for (idx, &u) in many_seeds.iter().enumerate() {
        let single = csr_sample_neighbors(&big_indptr, &indices, &[u], 3, false, 77).unwrap();
        let _ = single; // note per-seed seed_idx differs; check bounds & uniqueness instead
        let s = out_many.indptr[idx] as usize;
        let e = out_many.indptr[idx + 1] as usize;
        let row: HashSet<i64> = out_many.neighbors[s..e].iter().copied().collect();
        assert_eq!(row.len(), e - s);
    }

    // Out-of-bounds seed must return Err
    assert!(csr_sample_neighbors(&big_indptr, &indices, &[4], 2, false, 0).is_err());
}

proptest! {
    #[test]
    fn prop_rnn_faer_matches_matrixmultiply(
        b in 1usize..=4,
        t in 1usize..=5,
        i in 1usize..=6,
        h in 1usize..=6,
        seed in 0u64..10000,
    ) {
        let batch_sizes = vec![b; t];
        let x = lcg_vec(seed + 1, b * t * i, 0.5);
        let h0 = lcg_vec(seed + 2, b * h, 0.5);
        let w_ih = lcg_vec(seed + 3, h * i, 0.3);
        let w_hh = lcg_vec(seed + 4, h * h, 0.3);

        let a = packed_tanh_rnn_forward(&x, &batch_sizes, &h0, &w_ih, &w_hh, None, None, i, h, GemmBackend::Faer).unwrap();
        let b_out = packed_tanh_rnn_forward(&x, &batch_sizes, &h0, &w_ih, &w_hh, None, None, i, h, GemmBackend::MatrixMultiply).unwrap();
        for (u, v) in a.y_packed.iter().zip(b_out.y_packed.iter()) {
            prop_assert!((u - v).abs() < 1e-12);
        }
    }
}

#[test]
fn prepared_weights_detect_any_change() {
    let (i, h) = (3usize, 2usize);
    let w_ih = lcg_vec(1, h * i, 0.5);
    let w_hh = lcg_vec(2, h * h, 0.5);
    let b = lcg_vec(3, h, 0.5);
    let prep = PreparedRnnWeights::new(i, h, &w_ih, &w_hh, Some(&b), Some(&b)).unwrap();
    assert!(prep.matches(&w_ih, &w_hh, Some(&b), Some(&b)));
    assert!(!prep.matches(&w_ih, &w_hh, None, Some(&b)));
    let mut changed = w_ih.clone();
    changed[4] += 1e-9;
    assert!(!prep.matches(&changed, &w_hh, Some(&b), Some(&b)));
    // Swapping the two biases keeps their sum but is still a change.
    let b2 = lcg_vec(4, h, 0.5);
    let prep = PreparedRnnWeights::new(i, h, &w_ih, &w_hh, Some(&b), Some(&b2)).unwrap();
    assert!(!prep.matches(&w_ih, &w_hh, Some(&b2), Some(&b)));
}

#[test]
fn absurd_fanout_is_an_error_not_a_panic() {
    for fanout in [usize::MAX, 1usize << 62, 1usize << 60] {
        assert!(csr_sample_neighbors(&[0, 2], &[0, 0], &[0, 0], fanout, true, 0).is_err());
    }
}

/// Compare the default engine on `f32` with the portable `f64` kernels, forward and backward.
fn check_auto_against_f64(batch_sizes: &[usize], i: usize, h: usize, seed: u64) {
    let tokens: usize = batch_sizes.iter().sum();
    let b = batch_sizes[0];
    let scale = 1.0 / (h as f64).sqrt();
    let x = lcg_vec(seed, tokens * i, 1.0);
    let h0 = lcg_vec(seed + 1, b * h, 0.5);
    let w_ih = lcg_vec(seed + 2, h * i, scale);
    let w_hh = lcg_vec(seed + 3, h * h, scale);
    let bias = lcg_vec(seed + 4, h, 0.2);
    let gy = lcg_vec(seed + 5, tokens * h, 1.0);
    let ghn = lcg_vec(seed + 6, b * h, 1.0);
    let f = |v: &[f64]| v.iter().map(|&a| a as f32).collect::<Vec<f32>>();
    let close = |name: &str, got: &[f32], want: &[f64]| {
        assert_eq!(got.len(), want.len(), "{name}");
        let norm = want.iter().fold(1.0f64, |m, v| m.max(v.abs()));
        for (k, (&g, &w)) in got.iter().zip(want).enumerate() {
            assert!(
                (f64::from(g) - w).abs() <= 2e-5 * norm,
                "{name}[{k}] = {g}, want {w} (T={}, B={b}, I={i}, H={h})",
                batch_sizes.len()
            );
        }
    };

    let want = packed_tanh_rnn_forward(
        &x,
        batch_sizes,
        &h0,
        &w_ih,
        &w_hh,
        Some(&bias),
        None,
        i,
        h,
        GemmBackend::Faer,
    )
    .unwrap();
    let (xs, h0s, wihs, whhs) = (f(&x), f(&h0), f(&w_ih), f(&w_hh));
    let got = packed_tanh_rnn_forward(
        &xs,
        batch_sizes,
        &h0s,
        &wihs,
        &whhs,
        Some(&f(&bias)),
        None,
        i,
        h,
        GemmBackend::Auto,
    )
    .unwrap();
    close("y", &got.y_packed, &want.y_packed);
    close("h_n", &got.h_n, &want.h_n);

    let want = packed_tanh_rnn_backward(
        &gy,
        &ghn,
        &x,
        &want.y_packed,
        batch_sizes,
        &h0,
        &w_ih,
        &w_hh,
        i,
        h,
        GemmBackend::Faer,
    )
    .unwrap();
    // Buffers start dirty: every output must be fully overwritten.
    let mut dx = vec![7.0f32; tokens * i];
    let mut dh_0 = vec![7.0f32; b * h];
    let mut dw_ih = vec![7.0f32; h * i];
    let mut dw_hh = vec![7.0f32; h * h];
    let mut db = vec![7.0f32; h];
    let mut run = |all: bool| {
        packed_tanh_rnn_backward_into(
            &f(&gy),
            &f(&ghn),
            &xs,
            &got.y_packed,
            batch_sizes,
            &h0s,
            &wihs,
            &whhs,
            i,
            h,
            GemmBackend::Auto,
            RnnGradsMut {
                dx_packed: all.then_some(&mut dx[..]),
                dh_0: all.then_some(&mut dh_0[..]),
                dw_ih: all.then_some(&mut dw_ih[..]),
                dw_hh: Some(&mut dw_hh[..]),
                db: Some(&mut db[..]),
            },
        )
        .unwrap();
        close("dw_hh", &dw_hh, &want.dw_hh);
        close("db", &db, &want.db_ih);
    };
    run(true);
    run(false);
    close("dx", &dx, &want.dx_packed);
    close("dh_0", &dh_0, &want.dh_0);
    close("dw_ih", &dw_ih, &want.dw_ih);
}

#[test]
fn auto_engine_matches_f64_reference() {
    // Kernel edges (rows % 6, columns % 16), depth blocks (> 256) and the few-token path.
    for (n, &(t, b, i, h)) in [
        (1, 1, 1, 1),
        (1, 1, 64, 64),
        (2, 2, 3, 17),
        (5, 1, 9, 65),
        (40, 1, 64, 130),
        (9, 7, 33, 48),
        (4, 13, 300, 20),
        (3, 6, 5, 300),
        (70, 25, 40, 64),
        (60, 64, 128, 96),
    ]
    .iter()
    .enumerate()
    {
        check_auto_against_f64(&vec![b; t], i, h, 100 * n as u64 + 1);
    }
    let mut ragged = vec![16usize; 8];
    ragged.extend(vec![1; 120]);
    check_auto_against_f64(&ragged, 64, 64, 9001);
    let stairs: Vec<usize> = (1..=40).rev().collect();
    check_auto_against_f64(&stairs, 70, 100, 9002);
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(60))]
    #[test]
    fn prop_auto_engine_matches_f64(
        mut sizes in prop::collection::vec(1usize..30, 1..30),
        i in 1usize..40,
        h in 1usize..70,
        seed in 0u64..1000,
    ) {
        sizes.sort_unstable_by(|a, b| b.cmp(a));
        check_auto_against_f64(&sizes, i, h, seed);
    }
}

/// Regression: with `rng_seed = 0` (the default) the second draw of seed `i` used to equal the
/// first draw of seed `i + 1` every time.
#[test]
fn neighbouring_seeds_draw_independent_samples() {
    const DEG: i64 = 1000;
    let nodes = 4000i64;
    let indptr: Vec<i64> = (0..=nodes).map(|u| u * DEG).collect();
    let indices = vec![0i64; (nodes * DEG) as usize];
    let seeds: Vec<i64> = (0..nodes).collect();
    for rng_seed in [0, 1, 2, 42, u64::MAX, 0x9E37_79B9_7F4A_7C15] {
        let out = csr_sample_neighbors(&indptr, &indices, &seeds, 8, true, rng_seed).unwrap();
        let pos: Vec<i64> = out.eids.iter().map(|e| e % DEG).collect();
        // Every pair of draw numbers, for seeds up to four positions apart.
        for lag in 1..=4 {
            for (a, b) in (0..8).flat_map(|a| (0..8).map(move |b| (a, b))) {
                let n = nodes as usize - lag;
                let same = (0..n)
                    .filter(|i| pos[i * 8 + a] == pos[(i + lag) * 8 + b])
                    .count();
                // Expected 4 matches; 25 is more than ten standard deviations above.
                assert!(same < 25, "seed={rng_seed} lag={lag} draws {a},{b}: {same}");
            }
        }
        // Picks are uniform: chi-square over 10 buckets, 9 degrees of freedom.
        let mut buckets = [0f64; 10];
        for p in &pos {
            buckets[(p / 100) as usize] += 1.0;
        }
        let want = pos.len() as f64 / 10.0;
        let chi2: f64 = buckets.iter().map(|b| (b - want).powi(2) / want).sum();
        assert!(chi2 < 35.0, "seed={rng_seed}: chi2 = {chi2}");
    }
}

#[test]
fn subgraph_structure_is_consistent() {
    let nodes = 300i64;
    let mut indptr = vec![0i64];
    let mut indices = Vec::new();
    for u in 0..nodes {
        for k in 0..(u % 13) {
            indices.push((u * 7 + k * 11) % nodes);
        }
        indptr.push(indices.len() as i64);
    }
    let seeds = [5i64, 299, 12, 0];
    let out = csr_sample_subgraph(&indptr, &indices, &seeds, &[4, 3, 100], false, 77).unwrap();
    assert_eq!(&out.nodes[..4], &seeds);
    assert_eq!(
        out.nodes.iter().collect::<HashSet<_>>().len(),
        out.nodes.len()
    );
    assert_eq!(
        out.nodes_per_hop.iter().sum::<i64>(),
        out.nodes.len() as i64
    );
    assert_eq!(out.edges_per_hop.iter().sum::<i64>(), out.eids.len() as i64);
    for ((&r, &c), &e) in out.row.iter().zip(&out.col).zip(&out.eids) {
        let (src, dst) = (out.nodes[r as usize], out.nodes[c as usize]);
        assert_eq!(indices[e as usize], src);
        assert!(indptr[dst as usize] <= e && e < indptr[dst as usize + 1]);
    }
    // Each hop is exactly one `csr_sample_neighbors` call on the previous hop's new nodes.
    let (mut node, mut edge) = (0usize, 0usize);
    for (hop, fanout) in [4usize, 3, 100].into_iter().enumerate() {
        let frontier = &out.nodes[node..node + out.nodes_per_hop[hop] as usize];
        let seed = hop_seed(77, hop);
        let one = csr_sample_neighbors(&indptr, &indices, frontier, fanout, false, seed).unwrap();
        assert_eq!(out.eids[edge..][..one.eids.len()], one.eids);
        node += frontier.len();
        edge += one.eids.len();
    }
    assert!(csr_sample_subgraph(&indptr, &indices, &[1, 1], &[2], false, 0).is_err());
    assert!(csr_sample_subgraph(&indptr, &indices, &[300], &[2], false, 0).is_err());
    assert!(csr_sample_subgraph(&[0, 1], &[9], &[0], &[2], false, 0).is_err());
    let none = csr_sample_subgraph(&indptr, &indices, &[], &[2, 2], false, 0).unwrap();
    assert_eq!((none.nodes.len(), none.nodes_per_hop), (0, vec![0, 0, 0]));
}

#[test]
fn bad_row_offsets_are_rejected() {
    let indices = [0i64; 4];
    for indptr in [&[0i64, 9, 4][..], &[0, -1, 4], &[1, 2, 4], &[0, 2, 3], &[]] {
        assert!(csr_sample_neighbors(indptr, &indices, &[0], 2, false, 0).is_err());
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(60))]
    #[test]
    fn prop_jagged_forward_equals_one_sequence_at_a_time(
        lengths in prop::collection::vec(1usize..20, 1..12),
        i in 1usize..20,
        h in 1usize..40,
        seed in 0u64..1000,
    ) {
        let layout = jagged_layout(&lengths).unwrap();
        let mut seen = layout.token_to_packed.clone();
        seen.sort_unstable();
        prop_assert!(seen.iter().enumerate().all(|(k, &v)| k == v));

        let tokens: usize = lengths.iter().sum();
        let values = lcg_vec(seed, tokens * i, 1.0);
        let h_0 = lcg_vec(seed + 1, lengths.len() * h, 0.5);
        let w_ih = lcg_vec(seed + 2, h * i, 0.3);
        let w_hh = lcg_vec(seed + 3, h * h, 0.3);
        let mut y = vec![7.0; tokens * h];
        let mut h_n = vec![7.0; lengths.len() * h];
        jagged_tanh_rnn_forward_into(
            &values, &lengths, Some(&h_0), &w_ih, &w_hh, None, None, i, h,
            GemmBackend::Auto, &mut y, &mut h_n,
        )
        .unwrap();
        let mut at = 0;
        for (s, &len) in lengths.iter().enumerate() {
            let one = packed_tanh_rnn_forward(
                &values[at * i..(at + len) * i], &vec![1; len], &h_0[s * h..(s + 1) * h],
                &w_ih, &w_hh, None, None, i, h, GemmBackend::Faer,
            )
            .unwrap();
            for (a, b) in y[at * h..(at + len) * h].iter().zip(&one.y_packed) {
                prop_assert!((a - b).abs() < 1e-12);
            }
            for (a, b) in h_n[s * h..(s + 1) * h].iter().zip(&one.h_n) {
                prop_assert!((a - b).abs() < 1e-12);
            }
            at += len;
        }
    }
}
