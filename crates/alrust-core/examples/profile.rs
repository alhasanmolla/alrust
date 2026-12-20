// SPDX-License-Identifier: MIT OR Apache-2.0
//! One kernel in a loop, for a profiler. One thread, so that the counts are easy to read.
//!
//! ```text
//! cargo build --profile bench -p alrust-core --example profile
//! valgrind --tool=callgrind --cache-sim=yes --LL=524288,8,64 target/release/examples/profile lstm 256 5
//! ```
//!
//! `--LL=524288,8,64` makes the last simulated cache as large as the L2 cache of one Zen 3 core.

use alrust_core::gru::{GruInput, packed_gru_forward_into};
use alrust_core::lstm::{LstmInput, packed_lstm_forward_into};

const BATCH: usize = 4;
const STEPS: usize = 64;

fn values(seed: u64, len: usize, scale: f32) -> Vec<f32> {
    let mut s = seed;
    let mut next = || {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((s >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0) * scale
    };
    (0..len).map(|_| next()).collect()
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let [_, kernel, hidden, calls] = args.as_slice() else {
        eprintln!("usage: profile lstm|gru HIDDEN CALLS");
        std::process::exit(2);
    };
    let h: usize = hidden.parse().expect("HIDDEN is a number");
    let calls: usize = calls.parse().expect("CALLS is a number");
    let gates = if kernel == "lstm" { 4 } else { 3 };
    let tokens = STEPS * BATCH;
    let scale = 1.0 / (h as f32).sqrt();
    let (x, w_ih) = (values(1, tokens * h, 1.0), values(2, gates * h * h, scale));
    let (w_hh, zeros) = (values(3, gates * h * h, scale), vec![0.0; BATCH * h]);
    let sizes = [BATCH; STEPS];
    let (mut y, mut h_n) = (vec![0.0; tokens * h], vec![0.0; BATCH * h]);
    let mut c_n = vec![0.0; BATCH * h];
    #[cfg(feature = "rayon")]
    rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build_global()
        .expect("first use of the thread pool");
    for _ in 0..calls {
        if kernel == "lstm" {
            let input = LstmInput {
                x: &x,
                batch_sizes: &sizes,
                h_0: &zeros,
                c_0: &zeros,
                w_ih: &w_ih,
                w_hh: &w_hh,
                b_ih: None,
                b_hh: None,
                input_size: h,
                hidden_size: h,
            };
            packed_lstm_forward_into(&input, &mut y, &mut h_n, &mut c_n, None)
        } else {
            let input = GruInput {
                x: &x,
                batch_sizes: &sizes,
                h_0: &zeros,
                w_ih: &w_ih,
                w_hh: &w_hh,
                b_ih: None,
                b_hh: None,
                input_size: h,
                hidden_size: h,
            };
            packed_gru_forward_into(&input, &mut y, &mut h_n, None)
        }
        .expect("valid shapes");
    }
    println!(
        "{kernel} H={h}: {calls} calls, last value {}",
        y[y.len() - 1]
    );
}
