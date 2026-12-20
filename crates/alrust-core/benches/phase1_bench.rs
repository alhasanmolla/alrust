// SPDX-License-Identifier: MIT OR Apache-2.0
use alrust_core::activations::{ActivationKind, activation_forward};
use alrust_core::gemm::GemmBackend;
use alrust_core::graph::csr_sample_neighbors;
use alrust_core::rnn::{
    PreparedRnnWeights, packed_tanh_rnn_forward, packed_tanh_rnn_forward_prepared,
};
use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};
use std::hint::black_box;

fn make_vec(len: usize, scale: f32) -> Vec<f32> {
    (0..len)
        .map(|i| (((i * 37) % 101) as f32 / 50.0 - 1.0) * scale)
        .collect()
}

fn bench_rnn_backends(c: &mut Criterion) {
    let mut group = c.benchmark_group("rnn_gemm_backend");
    for &(b, t, i, h) in &[
        (1usize, 32usize, 64usize, 64usize),
        (1, 32, 256, 256),
        (16, 32, 128, 128),
        (64, 64, 256, 256),
    ] {
        let batch_sizes = vec![b; t];
        let x = make_vec(b * t * i, 0.5);
        let h0 = make_vec(b * h, 0.5);
        let w_ih = make_vec(h * i, 0.2);
        let w_hh = make_vec(h * h, 0.2);
        let b_ih = make_vec(h, 0.1);
        let b_hh = make_vec(h, 0.1);
        let prep = PreparedRnnWeights::new(i, h, &w_ih, &w_hh, Some(&b_ih), Some(&b_hh)).unwrap();

        group.bench_with_input(
            BenchmarkId::new("auto", format!("B{b}_T{t}_H{h}")),
            &b,
            |bencher, _| {
                bencher.iter(|| {
                    packed_tanh_rnn_forward(
                        black_box(&x),
                        black_box(&batch_sizes),
                        black_box(&h0),
                        black_box(&w_ih),
                        black_box(&w_hh),
                        Some(black_box(&b_ih)),
                        Some(black_box(&b_hh)),
                        i,
                        h,
                        GemmBackend::Auto,
                    )
                    .unwrap()
                })
            },
        );

        group.bench_with_input(
            BenchmarkId::new("faer_raw", format!("B{b}_T{t}_H{h}")),
            &b,
            |bencher, _| {
                bencher.iter(|| {
                    packed_tanh_rnn_forward(
                        black_box(&x),
                        black_box(&batch_sizes),
                        black_box(&h0),
                        black_box(&w_ih),
                        black_box(&w_hh),
                        Some(black_box(&b_ih)),
                        Some(black_box(&b_hh)),
                        i,
                        h,
                        GemmBackend::Faer,
                    )
                    .unwrap()
                })
            },
        );

        group.bench_with_input(
            BenchmarkId::new("faer_prepared", format!("B{b}_T{t}_H{h}")),
            &b,
            |bencher, _| {
                bencher.iter(|| {
                    packed_tanh_rnn_forward_prepared(
                        black_box(&x),
                        black_box(&batch_sizes),
                        black_box(&h0),
                        black_box(&prep),
                        GemmBackend::Faer,
                    )
                    .unwrap()
                })
            },
        );

        group.bench_with_input(
            BenchmarkId::new("matrixmultiply_raw", format!("B{b}_T{t}_H{h}")),
            &b,
            |bencher, _| {
                bencher.iter(|| {
                    packed_tanh_rnn_forward(
                        black_box(&x),
                        black_box(&batch_sizes),
                        black_box(&h0),
                        black_box(&w_ih),
                        black_box(&w_hh),
                        Some(black_box(&b_ih)),
                        Some(black_box(&b_hh)),
                        i,
                        h,
                        GemmBackend::MatrixMultiply,
                    )
                    .unwrap()
                })
            },
        );
    }
    group.finish();
}

fn bench_activations(c: &mut Criterion) {
    let mut group = c.benchmark_group("activations_f32");
    for &n in &[256usize, 65_536usize] {
        let x = make_vec(n, 3.0);
        for (name, kind) in [
            ("silu", ActivationKind::SiLU),
            ("gelu_tanh", ActivationKind::GeluTanh),
            ("mish", ActivationKind::Mish),
        ] {
            group.bench_with_input(BenchmarkId::new(name, n), &n, |bencher, _| {
                bencher.iter(|| activation_forward(kind, black_box(&x)))
            });
        }
    }
    group.finish();
}

fn bench_csr_sampling(c: &mut Criterion) {
    let num_nodes = 20_000usize;
    let deg = 20usize;
    let mut indptr = Vec::with_capacity(num_nodes + 1);
    let mut indices = Vec::with_capacity(num_nodes * deg);
    indptr.push(0i64);
    for u in 0..num_nodes {
        for d in 0..deg {
            indices.push(((u + d * 17 + 1) % num_nodes) as i64);
        }
        indptr.push(indices.len() as i64);
    }
    let seeds: Vec<i64> = (0..1024).map(|k| (k * 13 % num_nodes) as i64).collect();

    c.bench_function("csr_sample_20k_fanout10_seeds1024", |bencher| {
        bencher.iter(|| {
            csr_sample_neighbors(
                black_box(&indptr),
                black_box(&indices),
                black_box(&seeds),
                10,
                false,
                42,
            )
            .unwrap()
        })
    });
}

criterion_group!(
    benches,
    bench_rnn_backends,
    bench_activations,
    bench_csr_sampling
);
criterion_main!(benches);
