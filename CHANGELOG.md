# Changelog

All notable changes to `alrust` are documented in this file.

## [Unreleased]

### Added
- Seven recurrent layers that PyTorch does not have, in `alrust.nn` and `alrust.cells`: `MinGRU`, `MinLSTM`, `QRNN`,
  `RGLRU`, `LRU`, `IndRNN` and `SRU`. They take dense, `batch_first`, unbatched and `PackedSequence` input, like
  `nn.LSTM`. Their time loops have fused Rust kernels (forward and backward, `float32` and `float64`) in
  `alrust.scan`. They run where the B1 speed gate passed on the reference machine: AVX2, `float32`, hidden size up
  to 256, up to 64 sequences, packed input or dense input with at least 256 steps. Elsewhere the layers use their
  PyTorch loop. See BENCHMARKS.md, B1, and DECISIONS.md, "Batch B1, routing".
- `alrust.scan.linear_scan` and `complex_columns`: the recurrences `h = a * h + b`, real and complex.
- `alrust.optimize(model)`: swaps the `nn.LSTM`, `nn.GRU`, `nn.RNN`, `nn.GELU`, `nn.SiLU` and `nn.Mish` modules that
  alrust supports for its own, with the same weights. `replaced_layers(model)`, imported with `from alrust.optimize import replaced_layers`, lists them.
- `alrust.router.calibrate_cached`: calibrates once per machine and reuses the result from a cache file.
- `AUDIT_MATRIX.md` and `scripts/audit_matrix.py`: every item of the research list with its status and evidence.

### Changed
- An LSTM with `proj_size` no longer raises an error: it runs in PyTorch.

## [0.1.0] - 2026-12-21

First release. Notes under "Fixed" and "Performance" describe changes since the first internal builds.

### Added
- Project logo in `assets/`.
- `alrust.nn.LSTM`, `GRU`, `RNN`, `GELU`, `SiLU` and `Mish`: the same classes as `alrust.AlRustLSTM` and so on, under
  PyTorch's names. `load_from_torch` copies the weights of a PyTorch module into an existing one.
- `AlRustRNN.forward_jagged`: variable-length sequences without padding or `PackedSequence`.
- `sample_subgraph`: fused multi-hop sampling with relabelling, identical on CPU and GPU.
- `alrust.router`: per-machine calibration of the Rust / PyTorch cutoffs.
- `set_torch_spin_ms`, and DLPack input for the samplers.
- Comparison with Candle and Burn (`competitors/`).
- Cargo workspace (`alrust-core`, `alrust-gpu`, `alrust-bindings`) with `maturin` `abi3-py311` packaging.
- Device policy dispatch layer (`alrust.set_device_policy`, `alrust.get_device_policy`).
- Phase 1 modules: `tanh` RNN (packed + dense, forward + backward), custom activations (`GELU`, `SiLU`, `Mish`), and CSR GNN neighbor sampling (`sample_neighbors`).
- `AlRustRNN` accepts unbatched `[T, I]` input and empty batches, like `nn.RNN`.
- GPU neighbor sampling (`gpu` feature): `sample_neighbors` runs CUDA tensors on the GPU and returns the
  same samples as the CPU. A Mish GPU kernel was tried and not adopted.
- `scripts/run_phase1.py`: full verification ladder plus benchmarks in one command.

### Added (Phase 2)
- `AlRustLSTM`: LSTM with any number of layers, both directions and dropout. Rust runs packed batches of different
  lengths (at least 16 steps and 16 sequences, hidden size 32 to 256) and dense inference on 1 to 4 sequences (hidden
  size 64 to 256). Other dense batches missed the speed gate and run in PyTorch.
- `AlRustGRU`: the same for the GRU.
- `torch_spin`, a context manager for PyTorch's spin setting that restores the old value (`torch_spin_ms` is its
  first name and still works).
- `paper/`: a paper about the method and the results, with a script that takes every number from the logs.
- `examples/` and a guide for research groups.
- `scripts/profile_kernels.py`, `scripts/build_wheels.*`, `python/benchmarks/micro.py`.
- `scripts/check_wheel.py`, and benchmarks for memory and for the cost of the spin setting.

### Changed
- GPU multi-hop sampling waits for the GPU two times per hop plus once, instead of three times per hop.
  This made no measurable difference on an RTX 3060.
- Dense RNN batches follow the same 1.3x rule as activations: large hidden sizes and very short sequences
  use PyTorch. Training on large activations now uses Rust where it passed.

### Removed
- The `safetensors` and `blas` features of `alrust-core`. They were placeholders without any code behind them.

### Fixed
- The source package could not be built, and no package contained the license texts.
- `sample_neighbors` with `rng_seed=0` gave correlated samples for neighbouring seeds. Samples for a given
  `rng_seed` differ from earlier builds.
- Two extension builds side by side could load the older one; the import now refuses to start.
- `AlRustRNN` inference used stale weights after writes through `param.data`; the cache is now validated by value.
- `AlRustRNN` failed after `.double()`, `copy.deepcopy`, `pickle` or `torch.save` once inference had run, and when built inside `torch.inference_mode()`.
- Second-order gradients could be silently wrong; they now raise an error.
- `AlRustRNN` on CUDA falls back to PyTorch's native fused RNN instead of a per-timestep Python loop.
- Very large `fanout` values raise `ValueError` instead of panicking.
- The `gpu` feature did not compile (`cudarc` needs a CUDA version feature; now `cuda-12060`).
- The benchmark script timed with `tracemalloc` enabled and oversubscribed threads, which skewed results.

### Performance
- `sample_neighbors` validates only the rows it reads instead of the whole graph.
- Single-step RNN calls skip weight packing and unneeded buffers.
- New AVX2 engine for the `f32` RNN (`backend="auto"`, the default): weights are packed once per call, each
  thread runs its share of the batch through the whole sequence, and unneeded gradients are skipped.
  `"faer"` and `"matrixmultiply"` remain available.
- Kernels read and write PyTorch memory directly instead of going through NumPy.
- Exact GELU uses AVX2 for `f32`; `exp` is shorter at the same accuracy.
- Activations use PyTorch for sizes where Rust is not faster (`set_activation_policy`).
- RNN `tanh` uses AVX2 for `f32`; the backward pass computes `dW_hh` in one GEMM.
- Mish uses AVX2 for `f32`.
- Small calls no longer hop to the `set_num_threads` pool.
