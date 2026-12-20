# Compatibility & Dependency Guide (`COMPAT.md`)

## Verified Local Target Baseline

- **OS / CPU:** Microsoft Windows 10 Pro (`10.0.19045`), AMD Ryzen 7 5800X (8 cores / 16 threads)
- **GPU / Driver:** NVIDIA GeForce RTX 3060 (12 GB), Driver `560.94`, CUDA Toolkit `12.6` (`V12.6.85`)
- **Rust Toolchain:** `rustc 1.100.1 (20ddd0171 2026-11-25)`, `cargo 1.100.1`, target `stable-x86_64-pc-windows-msvc`
- **MSVC Build Tools:** `14.44.35207`
- **MSRV Policy:** Rust `1.85` for the CPU build (Edition `2024`, required by `pyo3 0.30.1` and `numpy 0.30.0`), Rust `1.88` for the `gpu` feature (`cudarc 0.19.10` needs `libloading 0.9`)
- **Python:** `3.12.10` (ABI3 minimum target: `abi3-py311`)
- **PyTorch:** `2.14.1+cu126` (CI also tests minimum supported `2.6` where available)
- **NumPy:** `2.5.5`

## Pinned Crate Versions (Verified via `cargo search` / `cargo info`)

| Crate | Version | MSRV | Purpose |
| :--- | :--- | :--- | :--- |
| `pyo3` | `=0.30.1` | `1.85` | Python C-API / ABI3 bindings (`abi3-py311`, `extension-module`) |
| `numpy` (`rust-numpy`) | `=0.30.0` | `1.85` | Zero-copy `PyReadonlyArray` & `IntoPyArray` NumPy interop |
| `faer` | `=0.24.4` | `1.84` | Primary pure-Rust GEMM backend (`faer::linalg::matmul::matmul`) |
| `matrixmultiply` | `=0.3.11` | — | Alternative BLIS-style pure-Rust GEMM backend for A/B benchmarking |
| `rayon` | `=1.12.0` | — | Thread-pool parallelism across independent batch/layer/sample items |
| `thiserror` | `=2.0.21` | — | Typed core errors converted cleanly into Python exceptions |
| `cudarc` | `=0.19.10` (`cuda-12060`) | `1.88` (through `libloading`) | v2 CUDA driver/runtime/NVRTC/cuBLAS bindings |
| `criterion` | `=0.8.2` | — | Rust micro-benchmarks |
| `proptest` | `=1.12.0` | — | Rust property-based tests |
| `cc` | `=1.15.0` | — | Compiles the CUDA kernel source as C++ for `alrust-gpu`'s `host-test` |

Checked against crates.io on 2026-12-20: every pin above is the newest release. `cubecl` and `wgpu`
were considered for the GPU kernels; `cudarc` was kept because the kernels need PyTorch's own CUDA context and streams.

## Known API Renames & Migration Notes (`PyO3 0.30` / `rust-numpy 0.30`)

1. **GIL release:** `Python::allow_threads(...)` was renamed to `Python::detach(...)` (starting in PyO3 0.26, active in 0.30). Closures must be `Ungil` and cannot capture `Bound<'py, T>`.
2. **Interpreter attachment:** `Python::with_gil(...)` is superseded by `Python::attach(...)`.
3. **Smart pointers:** Legacy `&PyArray` / `&PyAny` borrowed references are replaced by `Bound<'py, T>`.
4. **NumPy conversion:** `into_pyarray_bound` from the PyO3 0.21/0.22 transition was consolidated back into `IntoPyArray::into_pyarray(self, py) -> Bound<'py, PyArray<...>>` in `rust-numpy 0.30`.
5. **Dtype/ndim validation:** `rust-numpy 0.30` returns clean extraction errors on `PyReadonlyArray` / `PyReadwriteArray` dtype/ndim mismatches instead of panicking.
6. **GPU memory:** the CUDA kernels work on PyTorch's own memory. Python passes the raw device pointers (`Tensor.data_ptr()`) and PyTorch's current CUDA stream to `cudarc`. DLPack (`torch.from_dlpack`) is used only to accept input arrays of other libraries in the graph functions.

## Device Support Status

| Version | CPU | CUDA / MPS | Notes |
| :--- | :--- | :--- | :--- |
| **v1** | Supported | Fallback to PyTorch (`alrust.set_device_policy`) | v1 Rust kernels are CPU-only. CUDA/MPS tensors emit a one-time warning and delegate to PyTorch by default. |
| **v2 (per-module)** | Supported | `sample_neighbors` and `sample_subgraph` (`gpu` feature); Mish `FAILED / NOT ADOPTED`; RNN `FALLBACK TO PYTORCH GPU` | Drafted per module **only** after v1 passes verification rungs 1–4 and the benchmark gate. Logged per module in `BENCHMARKS.md`. |

## Test coverage by environment

| Environment | Rust tests | Python tests | Skipped |
| :--- | :--- | :--- | :--- |
| With an NVIDIA GPU, `scripts/run_phase1.py` | all | all, including GPU | 0 allowed: a skip fails the run |
| Without a GPU, and CI | all, including the CUDA kernel source run as C++ | `-m "not gpu"` | 0; GPU tests are deselected because they cannot run |
| PyTorch 2.6.0 (minimum), NumPy 2.1.3, Python 3.13, Linux | — | 297 passed on 2026-12-20 against a built wheel; CI once pushed | GPU tests deselected |
| PyTorch 2.16.0 (newest), NumPy 2.5.5, Python 3.13, Linux | all | 297 passed on 2026-12-20. Speed not measured with it on the reference machine | GPU tests deselected |
| Rust 1.85.1 (MSRV, CPU build) | compiles: `VERIFIED (local)` 2026-12-19, `scripts/run_phase1.py --msrv`; CI once pushed | — | — |
| Rust 1.88 (MSRV, `gpu` build) | CI once pushed | — | `UNVERIFIED` until CI runs |
| Clean source package and wheel | — | 312 passed against the installed wheel: `VERIFIED (local)` 2026-12-20, `scripts/check_wheel.py` | 0 with a GPU |

| PyTorch Geometric 2.8.1 with PyTorch 2.6.0, Linux | — | `examples/graph_sage.py` trains with its `SAGEConv` | PyG 2.8.1 fails to import with PyTorch 2.16 (`torch.jit.script` is gone there). The example then uses its own layer |

## Windows notes

- `maturin develop --features gpu` drops the features listed in `pyproject.toml`. Without `abi3` the build
  gets another file name, which Python prefers even when it is older. `abi3` is therefore set in
  `crates/alrust-bindings/Cargo.toml`, the runner deletes old builds, and `import alrust` refuses to start
  if two builds are present.
- `torch.compile` fails for user names that contain a space: PyTorch passes its cache path to the
  compiler unquoted. Set `TORCHINDUCTOR_CACHE_DIR` to a path without spaces.
