// SPDX-License-Identifier: MIT OR Apache-2.0
//! Rust-to-Rust comparison of `alrust-core` with Candle and Burn (no Python involved).
//!
//! Every contender gets the same weights and inputs, and its result is checked against
//! `alrust-core` before anything is timed. Neither framework has packed sequences, so for ragged
//! batches they compute the padded batch, as a user of those frameworks would have to.
//!
//! Run from the repository root:
//!     cargo run --release --manifest-path competitors/Cargo.toml -- reports/competitors.json

use alrust_core::activations::{ActivationKind, activation_forward_into};
use alrust_core::gemm::GemmBackend;
use alrust_core::rnn::{jagged_layout, packed_tanh_rnn_forward_into};
use burn::module::Param;
use burn::nn::{Rnn, RnnConfig};
use burn::tensor::{Device as BurnDevice, Tensor as BurnTensor, TensorData, activation};
use candle_core::{Device, Tensor};
use std::hint::black_box;
use std::time::{Duration, Instant};

type R<T> = Result<T, Box<dyn std::error::Error>>;

fn data(len: usize, scale: f32, seed: usize) -> Vec<f32> {
    (0..len)
        .map(|i| (((i * 7919 + seed * 104_729) % 2003) as f32 / 1001.5 - 1.0) * scale)
        .collect()
}

/// Median milliseconds per call. Contenders take turns, so drift hits all of them.
fn time_all(fns: &mut [(&str, Box<dyn FnMut() + '_>)]) -> Vec<f64> {
    let mut samples = vec![Vec::new(); fns.len()];
    for (_, f) in fns.iter_mut() {
        for _ in 0..5 {
            f();
        }
    }
    for _ in 0..9 {
        for ((_, f), out) in fns.iter_mut().zip(&mut samples) {
            let start = Instant::now();
            let mut n = 0u32;
            while n < 3 || start.elapsed() < Duration::from_millis(40) {
                f();
                n += 1;
            }
            out.push(start.elapsed().as_secs_f64() * 1e3 / f64::from(n));
        }
    }
    samples
        .into_iter()
        .map(|mut s| {
            s.sort_by(f64::total_cmp);
            s[s.len() / 2]
        })
        .collect()
}

fn assert_close(name: &str, got: &[f32], want: &[f32]) {
    assert_eq!(got.len(), want.len(), "{name}");
    let worst = got
        .iter()
        .zip(want)
        .fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
    assert!(worst < 1e-4, "{name} disagrees with alrust-core by {worst}");
}

struct Weights {
    i: usize,
    h: usize,
    w_ih: Vec<f32>,
    w_hh: Vec<f32>,
    bias: Vec<f32>,
}

fn transposed(w: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    (0..cols)
        .flat_map(|c| (0..rows).map(move |r| w[r * cols + c]))
        .collect()
}

/// Candle has no tanh RNN, so this is the fastest straightforward one on its tensor API: one
/// matmul for all input projections, then one matmul per step.
struct CandleRnn {
    w_ih_t: Tensor,
    w_hh_t: Tensor,
    bias: Tensor,
}

impl CandleRnn {
    fn new(w: &Weights) -> R<Self> {
        let dev = Device::Cpu;
        Ok(Self {
            w_ih_t: Tensor::from_vec(transposed(&w.w_ih, w.h, w.i), (w.i, w.h), &dev)?,
            w_hh_t: Tensor::from_vec(transposed(&w.w_hh, w.h, w.h), (w.h, w.h), &dev)?,
            bias: Tensor::from_vec(w.bias.clone(), w.h, &dev)?,
        })
    }

    /// `x` is `[T, B, I]`; returns `[T, B, H]`.
    fn forward(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        let (t, b, i) = x.dims3()?;
        let proj = x
            .reshape((t * b, i))?
            .matmul(&self.w_ih_t)?
            .broadcast_add(&self.bias)?;
        let mut h = Tensor::zeros((b, self.bias.dims1()?), x.dtype(), x.device())?;
        let mut out = Vec::with_capacity(t);
        for step in 0..t {
            h = (proj.narrow(0, step * b, b)? + h.matmul(&self.w_hh_t)?)?.tanh()?;
            out.push(h.clone());
        }
        Tensor::stack(&out, 0)
    }
}

fn burn_rnn(w: &Weights, dev: &BurnDevice) -> Rnn {
    let mut rnn = RnnConfig::new(w.i, w.h, true)
        .with_batch_first(false)
        .init(dev);
    let matrix = |v: Vec<f32>, r, c| BurnTensor::<2>::from_data(TensorData::new(v, [r, c]), dev);
    let vector = |v: Vec<f32>| BurnTensor::<1>::from_data(TensorData::new(v, [w.h]), dev);
    let gate = &mut rnn.gate;
    gate.input_transform.weight =
        Param::from_tensor(matrix(transposed(&w.w_ih, w.h, w.i), w.i, w.h));
    gate.hidden_transform.weight =
        Param::from_tensor(matrix(transposed(&w.w_hh, w.h, w.h), w.h, w.h));
    gate.input_transform.bias = Some(Param::from_tensor(vector(w.bias.clone())));
    gate.hidden_transform.bias = Some(Param::from_tensor(vector(vec![0.0; w.h])));
    rnn
}

fn row(op: &str, regime: &str, names: &[&str], ms: &[f64]) -> serde_json::Value {
    let best = ms[1..].iter().copied().fold(f64::INFINITY, f64::min);
    println!(
        "{op:6} {regime:40} {}  speedup vs best {:.2}x",
        names
            .iter()
            .zip(ms)
            .map(|(n, v)| format!("{n} {v:.4} ms"))
            .collect::<Vec<_>>()
            .join("  "),
        best / ms[0]
    );
    let mut out = serde_json::Map::new();
    out.insert("op".into(), op.into());
    out.insert("regime".into(), regime.into());
    out.insert("speedup".into(), (best / ms[0]).into());
    for (name, v) in names.iter().zip(ms) {
        out.insert((*name).into(), (*v).into());
    }
    out.into()
}

fn bench_rnn(regime: &str, lengths: &[usize], i: usize, h: usize) -> R<serde_json::Value> {
    let layout = jagged_layout(lengths)?;
    let (t, b) = (layout.batch_sizes.len(), lengths.len());
    let tokens: usize = lengths.iter().sum();
    let scale = 1.0 / (h as f32).sqrt();
    let w = Weights {
        i,
        h,
        w_ih: data(h * i, scale, 1),
        w_hh: data(h * h, scale, 2),
        bias: data(h, 0.2, 3),
    };
    // Packed rows are the longest sequences first, so row r of step t exists if r < batch_sizes[t].
    let x_packed = data(tokens * i, 1.0, 4);
    let mut x_padded = vec![0.0f32; t * b * i];
    let mut at = 0;
    for (step, &bt) in layout.batch_sizes.iter().enumerate() {
        x_padded[step * b * i..][..bt * i].copy_from_slice(&x_packed[at * i..][..bt * i]);
        at += bt;
    }
    let only_real = |padded: &[f32]| -> Vec<f32> {
        let rows = layout.batch_sizes.iter().enumerate();
        rows.flat_map(|(s, &bt)| padded[s * b * h..][..bt * h].to_vec())
            .collect()
    };

    let h_0 = vec![0.0f32; b * h];
    let (mut y, mut h_n) = (vec![0.0f32; tokens * h], vec![0.0f32; b * h]);
    let mut ours = || {
        packed_tanh_rnn_forward_into(
            black_box(&x_packed),
            &layout.batch_sizes,
            &h_0,
            &w.w_ih,
            &w.w_hh,
            Some(&w.bias),
            None,
            i,
            h,
            GemmBackend::Auto,
            &mut y,
            &mut h_n,
        )
        .expect("valid input");
    };
    ours();

    let candle = CandleRnn::new(&w)?;
    let x_c = Tensor::from_vec(x_padded.clone(), (t, b, i), &Device::Cpu)?;
    let dev = BurnDevice::default();
    let burn = burn_rnn(&w, &dev);
    let x_b = BurnTensor::<3>::from_data(TensorData::new(x_padded, [t, b, i]), &dev);
    let from_candle = candle.forward(&x_c)?.flatten_all()?.to_vec1::<f32>()?;
    let from_burn = burn
        .forward(x_b.clone(), None)
        .0
        .into_data()
        .to_vec::<f32>();
    let from_burn = from_burn.map_err(|e| format!("{e:?}"))?;
    let want = {
        let (mut y, mut h_n) = (vec![0.0f32; tokens * h], vec![0.0f32; b * h]);
        packed_tanh_rnn_forward_into(
            &x_packed,
            &layout.batch_sizes,
            &h_0,
            &w.w_ih,
            &w.w_hh,
            Some(&w.bias),
            None,
            i,
            h,
            GemmBackend::Auto,
            &mut y,
            &mut h_n,
        )?;
        y
    };
    assert_close("Candle", &only_real(&from_candle), &want);
    assert_close("Burn", &only_real(&from_burn), &want);

    let ms = time_all(&mut [
        ("alrust", Box::new(ours)),
        (
            "candle",
            Box::new(|| drop(black_box(candle.forward(&x_c).unwrap()))),
        ),
        (
            "burn",
            Box::new(|| drop(black_box(burn.forward(x_b.clone(), None).0.into_data()))),
        ),
    ]);
    Ok(row("RNN", regime, &["alrust", "candle", "burn"], &ms))
}

fn bench_activation(name: &str, n: usize) -> R<serde_json::Value> {
    let x = data(n, 4.0, 9);
    let kind = match name {
        "SiLU" => ActivationKind::SiLU,
        "GELU" => ActivationKind::GeluExact,
        _ => ActivationKind::Mish,
    };
    let candle = move |x: &Tensor| match name {
        "SiLU" => x.silu(),
        "GELU" => x.gelu_erf(),
        _ => candle_nn::ops::mish(x),
    };
    let burn = move |x: BurnTensor<1>| match name {
        "SiLU" => activation::silu(x),
        "GELU" => activation::gelu(x),
        _ => activation::mish(x),
    };
    let dev = BurnDevice::default();
    let x_c = Tensor::from_vec(x.clone(), n, &Device::Cpu)?;
    let x_b = BurnTensor::<1>::from_data(TensorData::new(x.clone(), [n]), &dev);
    let mut want = vec![0.0f32; n];
    activation_forward_into(kind, &x, &mut want)?;
    assert_close("Candle", &candle(&x_c)?.to_vec1::<f32>()?, &want);
    let from_burn = burn(x_b.clone()).into_data().to_vec::<f32>();
    assert_close("Burn", &from_burn.map_err(|e| format!("{e:?}"))?, &want);

    let ms = time_all(&mut [
        (
            "alrust",
            Box::new(|| {
                // Allocate the output like the other two do.
                let mut out = vec![0.0f32; n];
                activation_forward_into(kind, black_box(&x), &mut out).unwrap();
                black_box(out);
            }),
        ),
        (
            "candle",
            Box::new(|| drop(black_box(candle(&x_c).unwrap()))),
        ),
        (
            "burn",
            Box::new(|| drop(black_box(burn(x_b.clone()).into_data()))),
        ),
    ]);
    let regime = format!("{n} elements");
    Ok(row(name, &regime, &["alrust", "candle", "burn"], &ms))
}

fn main() -> R<()> {
    println!("{} threads", rayon::current_num_threads());
    let mut mixed: Vec<usize> = (0..32).map(|k| 10 + (k * 37) % 119).collect();
    mixed.sort_unstable();
    let mut skewed = vec![8usize; 15];
    skewed.push(128);
    let mut rows = vec![
        bench_rnn("B=1 T=1 H=64", &[1], 64, 64)?,
        bench_rnn("B=1 T=32 H=64", &[32], 64, 64)?,
        bench_rnn("dense B=16 T=32 H=128", &[32; 16], 128, 128)?,
        bench_rnn("dense B=64 T=64 H=256", &[64; 64], 256, 256)?,
        bench_rnn("ragged B=16 len 128,8x15 H=64", &skewed, 64, 64)?,
        bench_rnn("ragged B=32 len 10-128 H=128", &mixed, 128, 128)?,
    ];
    for name in ["SiLU", "GELU", "Mish"] {
        for n in [4096, 65_536, 1_048_576] {
            rows.push(bench_activation(name, n)?);
        }
    }
    if let Some(path) = std::env::args().nth(1) {
        let report = serde_json::json!({
            "threads": rayon::current_num_threads(),
            "versions": {"candle": "0.11.1", "burn": "0.22.1 (flex)"},
            "rows": rows,
        });
        std::fs::write(path, serde_json::to_string_pretty(&report)?)?;
    }
    Ok(())
}
