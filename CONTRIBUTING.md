# Contributing to alrust

Thank you for helping. Small fixes are as welcome as new kernels. Please follow the [code of conduct](CODE_OF_CONDUCT.md).

## Your first contribution

A typo in the guide or a missing test is a good start.

1. Fork the repository on GitHub and clone your fork.
2. Make a branch: `git switch -c fix-typo`.
3. Change the file, for example one in `docs/`.
4. Run the check that fits (see below).
5. Commit, push, and open a pull request. Say what you changed and why.

You do not need Rust for the guide or the Python tests.

## Set up your computer

You need Python 3.11 or newer, [Rust](https://rustup.rs) 1.85 or newer (1.88 for the GPU part) and a C++ compiler. On Windows
that is the Visual Studio C++ Build Tools.

```text
python -m venv .venv
.venv\Scripts\activate            (Linux and Mac: source .venv/bin/activate)
pip install maturin torch numpy pytest pytest-benchmark hypothesis ruff mypy
maturin develop --release
pytest -q -m "not gpu"
```

With an NVIDIA GPU, use `maturin develop --release --features gpu` and plain `pytest -q`.

## Where things are

| Folder | What is in it |
| :--- | :--- |
| `crates/alrust-core` | The kernels. Pure Rust, knows nothing about Python |
| `crates/alrust-gpu` | The CUDA kernels |
| `crates/alrust-bindings` | The thin layer between Python and the kernels |
| `python/alrust` | What users import: modules, gradients, and the rules that choose Rust or PyTorch |
| `python/tests`, `python/benchmarks` | Tests and speed measurements |
| `docs` | The beginner guide |

## Checks

| You changed | Run |
| :--- | :--- |
| The guide or an example | `python scripts/check_docs.py` |
| Python | `ruff check python scripts`, `mypy python`, `pytest -q -m "not gpu"` |
| Rust | `cargo fmt --all`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test -p alrust-core` |
| Everything, before a big pull request | `python scripts/run_phase1.py --no-bench` |

The last one also builds the package from a clean copy and tests it.

## Rules for code

- Every `unsafe` block has a `// SAFETY:` comment that says why it is correct.
- No panic may reach Python. Return an error, and check inputs before the fast part.
- A new public function needs a type in the `.pyi` file, a test and a line in `CHANGELOG.md`.
- Every source file starts with its license line. `python scripts/license_headers.py --fix` adds it.

## Adding or speeding up a kernel

Please open an issue first. Many ideas are already judged in [ROADMAP.md](ROADMAP.md), and failed ones are in
[RESEARCH_LOG.md](RESEARCH_LOG.md).

1. **Reason.** Rust must have one: variable lengths, an operation PyTorch lacks, small fast CPU calls, use without PyTorch,
   sparse data, or quantized kernels.
2. **Reference.** Write it in plain NumPy with `float64` and check the gradient with finite differences
   (`scripts/verify_numpy_ref.py`).
3. **Rust,** with tests.
4. **Compare with PyTorch:** about 1e-5 for `float32` and 1e-10 for `float64`, then `torch.autograd.gradcheck`.
5. **Speed gate.** Write down the shapes and the pass mark **before** you measure. The mark is 1.3x against the fastest
   PyTorch variant. One miss means not passed.
6. **If it misses,** find out why and write it into `RESEARCH_LOG.md`. A retry needs a new idea and new shapes. Running the same
   benchmark again until it passes does not count.
7. **Record it** in `BENCHMARKS.md` and `DECISIONS.md`, wins and losses alike.

## Windows

- An old `.pyd` file beside a new one can be loaded by mistake. alrust refuses to start then; `maturin develop` through
  `scripts/run_phase1.py` removes old ones.
- Close Python programs that use alrust before you build, or the file is locked.

## Pull requests

A maintainer looks at every pull request. It can be merged when the checks on GitHub are green and the questions are answered.
Releases are described in [RELEASING.md](RELEASING.md), security problems in [SECURITY.md](SECURITY.md).

By contributing you agree that your work is available under both licenses of the project, MIT and Apache-2.0.
