<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/alhasanmolla/alrust/main/assets/logo-dark.svg">
    <img src="https://raw.githubusercontent.com/alhasanmolla/alrust/main/assets/logo.png" alt="AlRust logo" width="360">
  </picture>
</p>

# `alrust`

[![PyPI](https://img.shields.io/pypi/v/alrust)](https://pypi.org/project/alrust/)
[![CI](https://github.com/alhasanmolla/alrust/actions/workflows/ci.yml/badge.svg)](https://github.com/alhasanmolla/alrust/actions/workflows/ci.yml)
[![License: MIT or Apache-2.0](https://img.shields.io/badge/license-MIT%20or%20Apache--2.0-blue)](https://github.com/alhasanmolla/alrust/blob/main/LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)](https://github.com/alhasanmolla/alrust/blob/main/pyproject.toml)

**Rust kernels for PyTorch. You write Python; you never touch Rust.**

### Installation

Install the latest published release from [PyPI](https://pypi.org/project/alrust/):

```text
python -m pip install --upgrade alrust
```

To try a release candidate or the latest package uploaded for testing, install from
[TestPyPI](https://test.pypi.org/project/alrust/). Dependencies are downloaded from PyPI:

```text
python -m pip install --index-url https://test.pypi.org/simple/ --extra-index-url https://pypi.org/simple/ alrust
```

If no compatible wheel is available for your platform, install directly from the repository. This needs
[Rust](https://rustup.rs) and takes a few minutes:

```text
python -m pip install git+https://github.com/alhasanmolla/alrust
```

```text
lstm = torch.nn.LSTM(128, 128)        # before
lstm = alrust.nn.LSTM(128, 128)       # after: same arguments, same weights, same results
```

New here? The [beginner guide](https://github.com/alhasanmolla/alrust/blob/main/docs/index.md) starts from zero and explains every word.

**Where the LSTM and GRU are faster today:** on x86-64 CPUs where PyTorch uses **AVX2**. On CPUs with AVX-512 (for example
Ryzen 7000 and newer, and many servers) and on Apple Silicon they work, but run in PyTorch, because the Rust kernels have not
passed a speed gate there. All speed numbers come from one computer.

`alrust` speeds up three things on the CPU: **packed batches of sequences with different lengths** (RNN, LSTM, GRU), **LSTM
inference on 1 to 4 sequences**, and **neighbor sampling in graphs** (also on NVIDIA GPUs). Rust runs only where it passed a fixed test:
at least 1.3x faster than the PyTorch route named in [BENCHMARKS.md](https://github.com/alhasanmolla/alrust/blob/main/BENCHMARKS.md). Everything else runs in PyTorch.

> **v1 Device Limitation (CPU-First):**
> `alrust` kernels execute on the **CPU**, with one exception: in builds with the `gpu` feature, `sample_neighbors` runs on CUDA tensors directly. For everything else a CUDA or MPS tensor automatically falls back to the native PyTorch implementation with a one-time warning (configurable via `alrust.set_device_policy("fallback" | "error" | "copy_to_cpu")`).
> **v2 GPU kernels** are adopted module-by-module **only** if they pass correctness tests and beat PyTorch GPU; otherwise they are explicitly marked `STATUS: FAILED / NOT ADOPTED` in [BENCHMARKS.md](https://github.com/alhasanmolla/alrust/blob/main/BENCHMARKS.md).

---

## When to Use `alrust` — and When NOT to Use It

### Use `alrust` when:
1. You have **ragged / variable-length sequences** and want zero-padding packed computation without wasted FLOPs.
2. You need **sparse / graph CSR operations** (such as multi-hop GNN neighbor sampling) missing from core PyTorch.
3. You run **short-sequence `B=1` / small-batch CPU inference** where PyTorch's dispatcher overhead dominates. Check the regime in [BENCHMARKS.md](https://github.com/alhasanmolla/alrust/blob/main/BENCHMARKS.md) first: single-step (`T=1`) calls win only for small inference.

### Do NOT use `alrust` when:
1. You are running **large-batch dense matmul-heavy layers** (`nn.Linear`, large-batch padded `nn.LSTM`/`nn.RNN` on GPU or oneDNN/MKL CPU) — PyTorch cuBLAS/cuDNN/MKL already saturates hardware.
2. You need **second-order gradients** (gradient penalty, Hessians). `alrust` kernels are first-order only and raise an error.
3. A module is marked `VERIFIED-FAIL/SLOWER` or `FALLBACK TO PYTORCH` in [BENCHMARKS.md](https://github.com/alhasanmolla/alrust/blob/main/BENCHMARKS.md).

---

## Measured on the reference machine

Ryzen 7 5800X, RTX 3060, Windows, PyTorch 2.14.1. Against the fastest alternative that ran; wins and losses,
with the commands, are in [BENCHMARKS.md](https://github.com/alhasanmolla/alrust/blob/main/BENCHMARKS.md).

| | Speed | Extra memory |
| :--- | :--- | :--- |
| Variable-length tanh RNN (`forward_jagged`) | 3.0x to 19.0x | 1.25x to 1.36x of PyTorch's: **more** |
| Packed GRU against PyTorch's packed route, 1 to 3 layers | 1.52x to 76x, median 4x to 6x (1.53x or more against padding) | 0.70x to 0.80x |
| Packed LSTM against PyTorch's packed route, 1 to 3 layers | 1.40x to 65x, median 4x to 5x. Against padding: 0.59x to 5.7x | 0.68x to 0.77x |
| Multi-hop sampling on the CPU, against PyG's `pyg_lib` 0.9.0 | 2.1x to 4.2x; 1.7x to 2.5x on one thread | Not measured against PyG; 0.76x of plain PyTorch ops |
| Multi-hop sampling on the GPU, against PyTorch ops | 1.6x to 2.7x | 1.09x: more |

**Below the 1.3x gate, but still run by Rust:** dense tanh RNN batches of 8 steps with hidden size 256, at 1.15x
to 1.43x depending on the run ([exceptions](https://github.com/alhasanmolla/alrust/blob/main/BENCHMARKS.md#gate-exceptions)). DGL could not be compared: its last release on PyPI needs
PyTorch 2.3 or older.

The maths behind these numbers, with every failure and the limits, is in the draft paper in [paper](https://github.com/alhasanmolla/alrust/blob/main/paper/main.pdf). Research groups can start
with [this page](https://github.com/alhasanmolla/alrust/blob/main/docs/8-research.md).

## Status

| Part | State |
| :--- | :--- |
| Phase 1 CPU: tanh RNN, GELU / SiLU / Mish, CSR neighbor sampling | Implemented and tested; gate results in [BENCHMARKS.md](https://github.com/alhasanmolla/alrust/blob/main/BENCHMARKS.md) |
| Jagged RNN input, multi-hop sampling, adaptive router | Implemented, tested and past the gate on the reference machine |
| Phase 1 GPU (v2) | One-hop and multi-hop neighbor sampling (build with `maturin develop --release --features gpu`). Mish failed the gate and is not used. RNN uses PyTorch's cuDNN |
| Phase 2, one-layer LSTM | `alrust.nn.LSTM`, also named `alrust.AlRustLSTM`. Rust for packed batches of different lengths. The [gate against PyTorch's packed route](https://github.com/alhasanmolla/alrust/blob/main/BENCHMARKS.md#lstm-and-gru-for-packed-input) passed with 60 of 60 rows. With little padding, a padded `nn.LSTM` can still be faster |
| Phase 2, one-layer GRU | `alrust.nn.GRU`, also named `alrust.AlRustGRU`. Same rule, also passed with 60 of 60 rows |
| Phase 2, several layers, both directions, dropout | Implemented and tested for both models, results match PyTorch's, dropout masks included. The [speed gate](https://github.com/alhasanmolla/alrust/blob/main/BENCHMARKS.md#several-layers-both-directions-dropout) passed with 50 of 50 rows each |
| Phase 2, dense LSTM inference on 1 to 4 sequences | Hidden size 64 to 256, median 2.0x. The [gate](https://github.com/alhasanmolla/alrust/blob/main/BENCHMARKS.md#dense-lstm-input-inference-on-1-to-4-sequences) passed with 41 of 41 rows, after a first attempt with larger sizes had missed by 3 of 36. Other dense batches run in PyTorch |
| Phase 2, rest: GCN / GAT | Not started |
| Batch B1: `MinGRU`, `MinLSTM`, `QRNN`, `RGLRU`, `LRU`, `IndRNN`, `SRU` | Not in 0.1.0. On `main`: implemented and tested against float64 references and gradcheck, with fused Rust kernels. The [speed gate](https://github.com/alhasanmolla/alrust/blob/main/BENCHMARKS.md#b1-layers-with-an-element-wise-time-loop) ran on the reference machine (416 of 420 rows at 1.30x or more); Rust runs for packed input and for dense input with at least 256 steps, on AVX2, `float32`, hidden size up to 256, up to 64 sequences. Shorter dense input waits for a `torch.compile` comparison. `alrust.optimize(model)` swaps supported PyTorch layers for alrust's |
| Batch B2: `GLU`, `SwiGLU`, `GeGLU`, `ReGLU`, `Sparsemax`, `RMSNorm`, and the B2 backfill: every other activation, normalization, dropout variant and loss of section 2.13 (`alrust.activation`, `alrust.norm`, `alrust.loss`) | Not in 0.1.0. Implemented and tested against PyTorch, float64 references and gradcheck, with Rust kernels; the speed gates have not run on the reference machine, so they run in PyTorch for now |
| Phase 3: attention, int8, use without PyTorch | Not started. Nothing of this is in the package |

## Architecture

```text
crates/
  alrust-core/      Pure Rust kernels (AVX2 RNN engine, faer + matrixmultiply, rayon; NO PyO3)
  alrust-gpu/       v2 CUDA kernels (cudarc + NVRTC), run on PyTorch's own device memory
  alrust-bindings/  PyO3 0.30 + rust-numpy 0.30 ABI3 extension (_alrust_rs)
python/
  alrust/           Public Python API, torch.autograd.Function, nn.Module wrappers, .pyi stubs
competitors/        Candle and Burn comparison (separate workspace, not part of the library)
```

## Using it

```python
import alrust, torch

# Drop-in tanh RNN. Also takes PackedSequence.
rnn = alrust.nn.RNN.from_torch(torch.nn.RNN(128, 128))
y, h_n = rnn(torch.randn(32, 4, 128))

# Variable-length sequences without padding: the sequences one after another, plus their lengths.
values, lengths = torch.randn(60, 128), torch.tensor([10, 45, 5])
y, h_n = rnn.forward_jagged(values, lengths)      # y has the layout of `values`

# Drop-in LSTM and GRU. Give them a PackedSequence: most dense batches simply run in PyTorch.
lstm = alrust.nn.LSTM.from_torch(torch.nn.LSTM(128, 128, num_layers=2, bidirectional=True))
gru = alrust.nn.GRU.from_torch(torch.nn.GRU(128, 128))

# Multi-hop neighbor sampling from a CSR graph, on the CPU or, for CUDA tensors, on the GPU.
indptr, indices = torch.tensor([0, 2, 3, 5]), torch.tensor([1, 2, 0, 0, 1])
sub = alrust.sample_subgraph(indptr, indices, torch.tensor([0]), fanouts=[10, 5], rng_seed=1)
edge_index = torch.stack([sub.row, sub.col])      # local IDs; sub.nodes maps back to global IDs
```

The same `rng_seed` gives the same samples on the CPU and the GPU. Second-order gradients raise an
error instead of being wrong.

`alrust.nn.LSTM` and `alrust.AlRustLSTM` are two names for the same class; the same holds for `RNN`, `GRU`, `GELU`, `SiLU`
and `Mish`.

### Rust only where it wins

`alrust.silu`, `gelu`, `mish` and dense RNN batches run in Rust only in the range where it was measured
at least 1.3x faster than PyTorch; the PyTorch op runs everywhere else. Ragged batches, and an explicit
`backend=`, always use Rust for the tanh RNN. The LSTM and the GRU run in Rust only for a `PackedSequence` with
different lengths, at least 16 steps and 16 sequences, and hidden size 32 to 256 ([exact rule](https://github.com/alhasanmolla/alrust/blob/main/BENCHMARKS.md#lstm-and-gru-for-packed-input)), and the LSTM also for inference on 1 to 4
sequences of equal length with hidden size 64 to 256.
If your batch needs little padding and you do not need exact final states, compare with a padded `nn.LSTM` first: its dense
kernel can be faster than alrust there.
The built-in cutoffs come from the reference machine in [BENCHMARKS.md](https://github.com/alhasanmolla/alrust/blob/main/BENCHMARKS.md). To measure your own machine (about 15 seconds):

```python
alrust.router.calibrate()
alrust.router.save("router.json")                 # later: alrust.router.load("router.json")
```

A calibrated table applies only while the thread counts it was measured with stay the same.

### Threads

- An RNN call has two parallel phases, the input projection and the recurrence. Each gets one thread
  per 2 million multiply-adds, up to the pool size, so small calls stay on the calling thread.
- `alrust.set_num_threads(n)` sizes the pool. Use the number of **physical** cores: the kernels fill
  the vector units, so a second thread per core adds contention, not speed. PyTorch does the same.
- The two libraries take turns, so both may use all cores. The catch: on Windows, and wherever
  PyTorch uses Intel's or LLVM's OpenMP, its workers keep spinning for 200 ms after every parallel op
  and hold the cores that alrust wants next. If you alternate quickly between PyTorch ops and alrust,
  shorten that wait for that block only:

  ```python
  with alrust.torch_spin(0):                      # the old value comes back afterwards
      for batch in batches:
          ...
  ```

  | Reference machine, three runs | Default | `torch_spin(1)` | `torch_spin(0)` |
  | :--- | :--- | :--- | :--- |
  | Large alrust RNN call right after a PyTorch op | 3.5 to 3.6 ms | 2.5 to 2.6 ms | 1.9 to 2.7 ms |
  | Small PyTorch op (`exp`, 40k elements) | 1.0x | up to **1.4x slower** | 2.2x to **3.4x slower** |
  | MLP training step, PyTorch only | 1.0x | up to 1.06x slower | 1.15x to 1.32x slower |

  - It is a trade-off: worth it around large alrust calls, harmful around many small PyTorch ops. Measure your
    own program. All numbers are in [BENCHMARKS.md](https://github.com/alhasanmolla/alrust/blob/main/BENCHMARKS.md#threads).
  - The old value also comes back after an exception, and blocks can be nested. Only the calling thread is
    affected, and a block must end on the thread it began on.
  - With GNU's libgomp, the usual runtime on Linux, it does nothing.
  - `alrust.set_torch_spin_ms(n)` changes the setting with no automatic way back. Prefer the block.

## Building it yourself

Needed for graph sampling on an NVIDIA GPU, or on a system without a ready-made package. You need Rust
([rustup.rs](https://rustup.rs)) 1.85, or 1.88 with the GPU part, and on Windows the Visual Studio C++ Build Tools.

```text
pip install maturin
maturin develop --release                   # add --features gpu for the CUDA kernels
```

See [CONTRIBUTING.md](https://github.com/alhasanmolla/alrust/blob/main/CONTRIBUTING.md) for the tests.

## Verification & Benchmarks

Run every check and then the benchmarks with one command (from the project's virtual environment):

```text
python scripts/run_phase1.py --competitors
```

See [DECISIONS.md](https://github.com/alhasanmolla/alrust/blob/main/DECISIONS.md), [COMPAT.md](https://github.com/alhasanmolla/alrust/blob/main/COMPAT.md), and [BENCHMARKS.md](https://github.com/alhasanmolla/alrust/blob/main/BENCHMARKS.md) for the exact version pins, module gate decisions, and verified hardware benchmarks. What comes next, and what will not be built, is in [ROADMAP.md](https://github.com/alhasanmolla/alrust/blob/main/ROADMAP.md); failures and ideas for them are in [RESEARCH_LOG.md](https://github.com/alhasanmolla/alrust/blob/main/RESEARCH_LOG.md).

## License

Dual-licensed under [MIT](https://github.com/alhasanmolla/alrust/blob/main/LICENSE-MIT) or [Apache-2.0](https://github.com/alhasanmolla/alrust/blob/main/LICENSE-APACHE).
