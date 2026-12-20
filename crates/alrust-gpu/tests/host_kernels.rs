// SPDX-License-Identifier: MIT OR Apache-2.0
//! Checks the CUDA kernel source without a GPU, by running it as C++ (see `host_shim.cpp`) and
//! comparing with the CPU kernels. Needs only the C++ compiler that the Rust toolchain already
//! requires on Windows: `cargo test -p alrust-gpu --features host-test`.
#![cfg(feature = "host-test")]

use alrust_core::activations::{ActivationKind, activation_forward};
use alrust_core::graph::{NeighborSampleOutput, csr_sample_neighbors};
use proptest::prelude::*;
use std::ffi::c_int;

#[link(name = "alrust_host_kernels", kind = "static")]
unsafe extern "C" {
    fn host_count_samples(
        indptr: *const i64,
        seeds: *const i64,
        counts: *mut i64,
        error: *mut i64,
        num_seeds: i64,
        num_nodes: i64,
        num_edges: i64,
        fanout: i64,
        replace: c_int,
    );
    fn host_sample_neighbors(
        indptr: *const i64,
        indices: *const i64,
        seeds: *const i64,
        offsets: *const i64,
        neighbors: *mut i64,
        eids: *mut i64,
        num_seeds: i64,
        fanout: i64,
        replace: c_int,
        rng_seed: u64,
    );
    fn host_mish(x: *const f32, out: *mut f32, n: i64);
}

fn count(indptr: &[i64], edges: i64, seeds: &[i64], fanout: i64, replace: bool) -> (Vec<i64>, i64) {
    let mut counts = vec![-1; seeds.len()];
    let mut error = 0;
    // SAFETY: every pointer covers the length passed with it.
    unsafe {
        host_count_samples(
            indptr.as_ptr(),
            seeds.as_ptr(),
            counts.as_mut_ptr(),
            &mut error,
            seeds.len() as i64,
            indptr.len() as i64 - 1,
            edges,
            fanout,
            c_int::from(replace),
        );
    }
    (counts, error)
}

fn sample(
    indptr: &[i64],
    indices: &[i64],
    seeds: &[i64],
    fanout: usize,
    replace: bool,
    rng_seed: u64,
) -> NeighborSampleOutput {
    let (counts, error) = count(indptr, indices.len() as i64, seeds, fanout as i64, replace);
    assert_eq!(error, 0);
    let mut offsets = vec![0];
    offsets.extend(counts.iter().scan(0, |sum, c| {
        *sum += c;
        Some(*sum)
    }));
    let total = *offsets.last().unwrap() as usize;
    let (mut neighbors, mut eids) = (vec![-1; total], vec![-1; total]);
    // SAFETY: outputs hold `total` values, the last offset.
    unsafe {
        host_sample_neighbors(
            indptr.as_ptr(),
            indices.as_ptr(),
            seeds.as_ptr(),
            offsets.as_ptr(),
            neighbors.as_mut_ptr(),
            eids.as_mut_ptr(),
            seeds.len() as i64,
            fanout as i64,
            c_int::from(replace),
            rng_seed,
        );
    }
    NeighborSampleOutput {
        indptr: offsets,
        neighbors,
        eids,
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(200))]
    #[test]
    fn gpu_kernel_gives_the_same_samples_as_the_cpu(
        degrees in prop::collection::vec(0i64..80, 1..60),
        picks in prop::collection::vec(any::<prop::sample::Index>(), 0..700),
        fanout in 0usize..90,
        replace in any::<bool>(),
        rng_seed in any::<u64>(),
    ) {
        let mut indptr = vec![0];
        for d in &degrees {
            indptr.push(indptr.last().unwrap() + d);
        }
        let edges = *indptr.last().unwrap();
        let indices: Vec<i64> = (0..edges).map(|e| (e * 31) % degrees.len() as i64).collect();
        let seeds: Vec<i64> = picks.iter().map(|p| p.index(degrees.len()) as i64).collect();
        let cpu = csr_sample_neighbors(&indptr, &indices, &seeds, fanout, replace, rng_seed).unwrap();
        prop_assert_eq!(sample(&indptr, &indices, &seeds, fanout, replace, rng_seed), cpu);
    }
}

#[test]
fn gpu_kernel_reports_bad_input() {
    for (indptr, seed, want) in [
        ([0, 2], 1, 1),
        ([0, 2], -1, 1),
        ([0, 9], 0, 2),
        ([5, 2], 0, 2),
    ] {
        assert_eq!(count(&indptr, 2, &[seed], 4, false), (vec![0], want));
    }
}

#[test]
fn gpu_mish_matches_the_cpu() {
    let x: Vec<f32> = (-10_000..=10_000).map(|i| i as f32 * 0.01).collect();
    let x64: Vec<f64> = x.iter().map(|&v| f64::from(v)).collect();
    let mut out = vec![0.0f32; x.len()];
    // SAFETY: both buffers hold `x.len()` values.
    unsafe { host_mish(x.as_ptr(), out.as_mut_ptr(), x.len() as i64) };
    for (got, want) in out
        .iter()
        .zip(activation_forward(ActivationKind::Mish, &x64))
    {
        assert!((f64::from(*got) - want).abs() <= 1e-6 * (1.0 + want.abs()));
    }
}
