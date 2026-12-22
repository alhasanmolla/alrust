# Batch self-audit

One section per batch, written when the batch stops. Labels: `VERIFIED (server)` was run and seen on the development
server (Linux, 2 cores, AVX-512, PyTorch 2.16); `VERIFIED (local)` on the reference machine (Ryzen 7 5800X); `UNVERIFIED`
not run.

## B1: layers with an element-wise time loop (2026-12-22)

**Scope agreed with the owner:** audit every item (AUDIT_MATRIX.md), then build and gate B1 only, then stop. Batches B2 to
B12 were not started.

### Built

| Item | Where | Correctness | Speed |
| :--- | :--- | :--- | :--- |
| `MinGRU`, `MinLSTM`, `QRNN` (window 1 and 2), `RGLRU`, `LRU`, `IndRNN` (relu, tanh), `SRU` | `python/alrust/cells.py`, `crates/alrust-core/src/cells.rs` | `VERIFIED (server)`: float64 references, NumPy references, gradcheck of kernels and layers, Hypothesis layouts, NaN/Inf, threads | `VERIFIED (local)` for packed input and dense input with at least 256 steps; shorter dense input `UNVERIFIED` against `torch.compile` |
| Linear and complex scans | `python/alrust/scan.py`, `crates/alrust-core/src/scan.rs` | `VERIFIED (server)`, incl. proptest thread invariance and Miri-sized tests | As above |
| `alrust.optimize(model)` | `python/alrust/optimize.py` | `VERIFIED (server)` | Uses the existing, gated layers |
| `router.calibrate_cached` | `python/alrust/router.py` | `VERIFIED (server)` | — |
| LSTM with `proj_size` runs in PyTorch instead of raising | `python/alrust/_gated.py` | `VERIFIED (server)` | PyTorch |
| Gate script with the tiered gate, gradcheck and parity checks | `python/benchmarks/bench_b1_scan.py` | Smoke test `VERIFIED (server)`: 3 layers x 2 shapes and MinGRU x 12 shapes | — |

Routing (DECISIONS.md, "Batch B1, routing"): Rust on AVX2 for `float32`, hidden size up to 256, up to 64 sequences, packed
input or dense input with at least 256 steps; MinLSTM keeps short, narrow, small-batch packed inference in PyTorch.
Everything else runs the PyTorch loop.

Checks at the end of the batch, `VERIFIED (server)`: Rust tests 47 passed (default features) and 42 (no default features);
`cargo fmt`, clippy with `-D warnings` and `undocumented_unsafe_blocks`; Python 417 passed, 18 skipped (CUDA); ruff; mypy
for Linux and Windows; 24 documentation examples; `mkdocs build --strict`; license headers; `audit_matrix.py --check`.

### Speed so far (information only)

Server trial, all 420 rows, before the tiered gate existed (BENCHMARKS.md, B1): 395 rows at 1.30x or more. All 210 training
rows passed (1.31x to 71.8x); 25 inference rows missed (0.84x to 1.29x), all at `B=64` or `H=256`, where the matrix product
shared by both sides takes 61 % to 66 % of the time (RESEARCH_LOG.md, R6). Sorted by the new thresholds, without p95 or a
significance test: 395 `HERO`, 15 `ADOPT`, 9 `CANDIDATE_LOW_MARGIN`, 1 `DELEGATE`. Not a decision.

### Not built in B1

Jordan RNN, peephole LSTM, CIFG, LayerNorm LSTM, MGU, xLSTM, RWKV, RetNet, TCN, WaveNet. Left out by the agreed scope, each
with its reason in AUDIT_MATRIX.md; TCN and WaveNet are convolutions and `DELEGATE` to oneDNN.

### Mistakes found and corrected during the batch

- The item count was first reported as 457; the matrix has **477** items.
- The Rust path was briefly switched on for AVX2 before any gate had run; it is off until a routing rule exists.
- One server trial ran at the same time as the test suite on 2 cores; its numbers were discarded and the trial repeated alone.
- The parallel-scan baseline was first timed crudely (5 calls, no warm-up: 5x to 37x slower than the loop); the repository
  probe gives 8.4x to 46x. DECISIONS.md keeps the first figure as written and R6 gives both.
- A local `ruff format` had reformatted eight files outside B1; those changes were reverted.

### Gate on the reference machine (2026-12-22, `VERIFIED (local)`)

Ryzen 7 5800X, Windows 10, PyTorch 2.14.1, 8 threads, AVX2, 457 minutes. Checks: gradcheck dense and packed, and Rust
against PyTorch, passed for all 7 layers.

| Layer | HERO | ADOPT | LOW_MARGIN | DELEGATE | Lowest s | Rows to Rust |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| MinGRU | 60 | 0 | 0 | 0 | 1.36x | 36 of 60 |
| MinLSTM | 58 | 1 | 0 | 1 | 1.29x | 35 of 60 |
| QRNN | 58 | 2 | 0 | 0 | 1.20x | 36 of 60 |
| RGLRU | 60 | 0 | 0 | 0 | 1.43x | 36 of 60 |
| LRU | 60 | 0 | 0 | 0 | 1.73x | 36 of 60 |
| IndRNN | 60 | 0 | 0 | 0 | 1.48x | 36 of 60 |
| SRU | 60 | 0 | 0 | 0 | 1.95x | 36 of 60 |

The 24 rows per layer that stay in PyTorch are the dense rows with at most 128 steps: `torch.compile` could not run
(no C++ compiler on the machine), so their second baseline is missing. MinLSTM also keeps its `DELEGATE` row (p95 not a
significant win because of one slow run). Anomalies, reported in RESEARCH_LOG.md, R7: the missing `torch.compile`
baseline, which the summary line misreported as present (script fixed); the p95 outlier; a run time of 457 minutes
against an estimate of 1 to 2 hours.

### Tiered gate (added after the server trial, before the gate run)

The owner replaced the 1.30x-in-every-row rule for B1 and later batches with tiers. The amendment, its timing and the fact that
the trial informed it are recorded in DECISIONS.md. Decisions for 0.1.0 and their numbers are unchanged.

### Open

- Compare the 168 dense rows with at most 128 steps with `torch.compile` on a machine where it runs; until then they stay
  in PyTorch.
- Optionally re-run the MinLSTM `DELEGATE` row and its neighbours on new shapes.
- No end-to-end training benchmark exists for B1, so the 1.05x end-to-end hero criterion cannot be applied yet.
- The paper describes 0.1.0; B1 is not in it.
