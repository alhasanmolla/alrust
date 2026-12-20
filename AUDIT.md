# Audit against the master plan

Date: 2026-12-20. This file says what exists, with a place to check it, and what does not.

| Label | Meaning |
| :--- | :--- |
| `COMPLETE` | Exists and was run. The proof is named |
| `PARTIAL` | A part exists and was run. The gap is named |
| `MISSING` | Not built. No stub stands in its place |
| `UNVERIFIED` | Exists, but was never run where it counts |

**PC** means the reference machine (Ryzen 7 5800X, RTX 3060). **Server** means the two-core Linux development server.

| Step | Status | Proof | Gap |
| :--- | :--- | :--- | :--- |
| 0 Honesty, checks | `COMPLETE` | `scripts/run_phase1.py` writes `reports/logs/`; labels in `BENCHMARKS.md` | See "Claims that were wrong" |
| 1 Dependencies | `COMPLETE` | `Cargo.toml`, `Cargo.lock`, `COMPAT.md`. 297 tests pass with PyTorch 2.6.0 and 2.16.0 on the server, 312 with 2.14.1 on the PC | Rust 1.88 for the GPU build: `UNVERIFIED` |
| 2 Decision table | `COMPLETE` as a plan | `ROADMAP.md`, 68 rows | 24 rows were never measured. 38 say `DELEGATE` by judgement, not by a benchmark |
| 3 Performance work | `PARTIAL` | `native*.rs`, flags `simd` and `rayon`; profile and back-end table in `BENCHMARKS.md`; cause of the H=256 limit in `RESEARCH_LOG.md` R2 | Profile and back-end times come from the server. No NEON, no AVX-512 |
| 4 Device policy, GPU | `COMPLETE` | `_device.py`, `kernels.cu`, GPU tables; Mish rejected with a bound (R1) | The bound is proven for 16M elements only |
| 5 Architecture, safety | `COMPLETE` | Three crates, abi3, panics become exceptions, clippy finds no undocumented `unsafe` | Miri: `UNVERIFIED`, only in the CI file |
| 6 Drop-in modules | `COMPLETE` | `alrust.nn`, `load_from_torch`, equal `state_dict` names, 19 gradcheck tests, stubs, mypy for Windows and Linux | No `proj_size`, no second-order gradients (an error says so) |
| 7 Recurrent, activations, norms, losses | `PARTIAL` | RNN, LSTM, GRU; GELU, SiLU, Mish | `MISSING`: peephole, IndRNN, QRNN, MGU, TCN, other activations, all norms and losses. `AlRustRNN` is one layer, one direction |
| 8 Graphs | `PARTIAL` | One-hop and multi-hop sampling on CPU and GPU, measured against PyG's `pyg_lib` | `MISSING`: all graph network layers, negative sampling, pooling. DGL needs PyTorch 2.3 or older |
| 9 Attention, vision, audio | `MISSING` | | |
| 10 ODE, SSM, science, time series, optimizers | `MISSING` | | |
| 11 Clustering, probabilistic, RL | `MISSING` | | |
| 12 Tokenizers, search, data | `MISSING` | | |
| 13 Quantization, ONNX, use without PyTorch | `MISSING` | | |
| 14 Tests, CI, benchmarks | `PARTIAL` | Rust, property, Python, gradcheck and GPU tests; Criterion and `pytest-benchmark` (`python/benchmarks/micro.py`) run; memory and spin tables | CI never ran, so Miri and the macOS packages are `UNVERIFIED` |
| 15.1 Licence | `COMPLETE` | `LICENSE`, `LICENSE-MIT`, `LICENSE-APACHE`, a licence line in every source file, all three files in wheel and source package | The holder is "alrust contributors" |
| 15.2 Guide | `PARTIAL` | `docs/`, 8 pages. 22 examples run by `scripts/check_docs.py`; site builds with `--strict` | Pages on quantization and use without PyTorch: those features do not exist |
| 15.3 PyPI | `PARTIAL` | `RELEASING.md`, `scripts/build_wheels.sh` (run), `twine check`, fresh install, `publish.yml` with trusted publishing | `build_wheels.ps1`, `publish.yml`: `UNVERIFIED`. Nothing is published |
| 15.4 Project files | `COMPLETE` | `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`, `SECURITY.md`, `CHANGELOG.md`, issue and pull request forms, `.pre-commit-config.yaml` | None |
| 15.5 Adoption kit | `COMPLETE` | `docs/8-research.md`, `examples/` (run, also with PyTorch Geometric 2.8.1), `CITATION.cff` | `graph_sampling_gpu.py` was not run on a GPU yet |
| 15.5 Paper | `COMPLETE` as a draft | `paper/main.pdf`, 10 pages; `python paper/make_assets.py --check` compares every generated number with `paper/data` | One machine, no peer review |

## Why steps 7 to 13 are not filled

They name far more than a hundred algorithms. Each needs a reference, a kernel, gradients, tests and its own speed gate, and for
many PyTorch or an existing library is already fast. A stub would make this table look better and the library worse.

## Claims that were wrong, found in this audit

| Claim | Fact | Now |
| :--- | :--- | :--- |
| README: alrust accelerates "custom fused cells" and "torch-free safetensors deployment" | Neither exists | Removed |
| Features `safetensors` and `blas` of `alrust-core` | No code behind them | Removed |
| DECISIONS: modules are measured with Criterion and `pytest-benchmark` | Gates use the project's own timer. Criterion was never recorded, `pytest-benchmark` never used | Corrected; both exist now for quick comparisons |
| COMPAT: GPU tensors pass through DLPack | Raw pointers. DLPack is used for input arrays only | Corrected |
| README: dense RNN exception "1.17x to 1.43x" | The last run gave 1.15x | Corrected |
| Release report: list of what is left out | The paper was not on it | It was not written at that time |
