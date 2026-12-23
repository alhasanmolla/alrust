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

## B2: activations, norms and losses (2026-12-22)

**Scope agreed with the owner:** section 2.13 (61 items, 3 already `COMPLETE`); build the few kernels with a real chance,
delegate the rest with reasons; no pure-PyTorch loss functions; stop before B3.

### Built

| Item | Where | Correctness | Speed |
| :--- | :--- | :--- | :--- |
| GLU, SwiGLU, GeGLU (exact and tanh), ReGLU: `a * act(b)`, functions and modules | `python/alrust/glu.py`, `crates/alrust-core/src/glu.rs` | `VERIFIED (server)`: float64 references, finite differences, gradcheck, PyTorch's own `F.glu`, 3-D input, any `dim`, views, NaN | `UNVERIFIED`: gate not run on the reference machine |
| Sparsemax, function and module | `python/alrust/sparsemax.py`, `crates/alrust-core/src/sparsemax.rs` | `VERIFIED (server)`: known values, bisection reference (another method), sort-based PyTorch, gradcheck, Hypothesis, NaN and `inf` rows | `UNVERIFIED` |
| RMSNorm, function and module (`F.rms_norm` and `nn.RMSNorm` signatures, same `state_dict`) | `python/alrust/rms_norm.py`, `crates/alrust-core/src/rms_norm.rs` | `VERIFIED (server)`: float64 reference, finite differences for input and weight, `F.rms_norm`, `nn.RMSNorm`, gradcheck | `UNVERIFIED` |
| Headroom probe and gate script | `probe_b2_headroom.py`, `bench_b2.py`, `_tiered.py` | Smoke tests and two server trials | — |

Routing at the end of the batch: `router.B2_CAPABILITIES` was empty; every B2 operation ran PyTorch until the gate had run
on the reference machine and a routing rule was written in DECISIONS.md (done 2026-12-23: "B2 gate and routing" below).

Checks at the end of the batch, `VERIFIED (server)`: see the delivery message (Rust and Python test counts, clippy with
`undocumented_unsafe_blocks`, ruff, mypy for Linux and Windows, documentation examples, `mkdocs --strict`, licence
headers, `audit_matrix.py --check`).

### Not built, with the reason

| Items | Reason |
| :--- | :--- |
| Cross-entropy | Strongest unbuilt candidate (3.8x to 4.8x headroom over `torch.compile` at 4096 x 1024, none at 1 row); left out to keep B2 to its agreed size |
| LayerNorm, GroupNorm, softmax, log-softmax | Native one-pass kernels; LayerNorm within 1.05x of the floor at the smallest shape, and `torch.compile` does not beat it |
| BatchNorm, InstanceNorm, LocalResponseNorm, dropout, the other activations | One vectorized pass in PyTorch already; not probed |
| Losses (MSE, Huber, BCE, KL, focal, Dice, IoU, Tversky, InfoNCE, triplet, CTC, pinball, VICReg, Barlow Twins, DINO, ...) | A few PyTorch operations, a small share of a training step; CTC has a native CPU kernel. No pure-PyTorch versions, as agreed |

AUDIT_MATRIX.md: 477 items, 6 `COMPLETE`, 21 `PARTIAL` (6 more than after B1: the four gated
units, Sparsemax and RMSNorm), 450 `MISSING`.

### Mistakes found and corrected during the batch

- The gated units first applied the activation to the first half, unlike `F.glu`; the test against `F.glu` caught it.
- The headroom probe's floor was wrong twice (page faults of a fresh buffer; then no allocation at all) before the
  version used, which is still only an estimate.
- The first full probe would have taken about 2.5 hours (I had counted half its rows); it was stopped and replaced by an
  eager-only run plus a compiled run on the smallest and largest shapes.
- RMSNorm's sums did not vectorize, and calls of medium size went through the thread pool at a loss; both fixed and
  measured (RESEARCH_LOG.md, R8).
- `ruff format` over the whole package touched unrelated files twice; those changes were reverted each time.

### Open

- Install Visual Studio Build Tools (C++) on the reference machine, run `bench_b2.py --update-benchmarks` from Developer
  PowerShell, and paste back `reports/b2_gate_summary.txt`. Without the compiler every row is `INCOMPLETE`.
- Then write the B2 routing rule. Expect few gated-unit rows to pass against `torch.compile`.
- Cross-entropy as a later candidate.

## B2 backfill: the rest of section 2.13 (2026-12-22)

**Scope, from the owner's enforcement rules of 2026-12-22:** every item of section 2.13 gets a callable API, a stub and a
parity test; a Rust kernel where the probe shows room; no item is `DELEGATE` without a prototype or proof. Stop after
the batch with the counts below.

### Counts (rule 4)

`PENDING-TARGET`: built and tested on the development server; its speed gate has not run on the reference machine, so
it is neither a verified pass nor a verified `DELEGATE`.

| Section | Total required (N) | VERIFIED-PASS (X) | VERIFIED-DELEGATE (Y) | PENDING-TARGET | MISSING/STUB (Z) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 2.13 (B2 and backfill) | 61 | 3 (GELU, SiLU, Mish; phase 1 gate) | 0 | 58 (the 6 of B2, the 52 of the backfill) | 0 |
| 2.4 (B1), not part of this round | 25 | 3 (LSTM, GRU, packed layouts) | 0 | 12 | 10 |

X + Y = 3, not 61, so by rule 4 section 2.13 is not complete: Z = 0, but 58 items wait for the gate. Section 2.4 still
has 10 `MISSING` items (Jordan RNN, Peephole LSTM, CIFG, xLSTM, MGU, RWKV, RetNet, TCN, WaveNet, LayerNorm LSTM).

GPU: no CUDA kernel was written for a backfill item. The rule (DECISIONS.md, "B2 backfill, gate") is that the GPU probe
runs on the RTX 3060 first; `probe_b2x_gpu.py` is ready and has not run.

### Built

| Items | Where | Correctness, `VERIFIED (server)` |
| :--- | :--- | :--- |
| 12 element-wise activations and PReLU | `activation.py`, `unary.rs` | PyTorch's functions in float64 (1e-9) and float32, gradcheck, NaN and `inf` |
| Softmax, log-softmax, Gumbel-softmax | `activation.py`, `softmax.rs` | `torch.softmax`, any `dim`, given Gumbel noise, gradcheck |
| LayerNorm, GroupNorm, InstanceNorm, BatchNorm (train, eval, running statistics), LocalResponseNorm | `norm.py`, `norms.rs` | PyTorch's modules and functions, `state_dict` keys, gradcheck, finite differences in Rust |
| WeightNorm, SpectralNorm (parametrizations with PyTorch's names and buffers) | `norm.py`, `norms.rs`, `spectral.rs` | PyTorch's parametrizations over three training steps, buffers included |
| Dropout, DropPath, stochastic depth | `norm.py`, `dropout.rs` | Mask statistics and exact values; DropPath and stochastic depth draw the same masks as their PyTorch form |
| 26 losses | `loss.py`, `losses.rs`, `ssl.rs`, `ctc.rs` | PyTorch's losses or the authors' formulas, gradcheck, finite differences in Rust, CTC against a brute-force sum over alignments |
| Headroom probe (CPU and GPU), gate script | `probe_b2_backfill.py`, `probe_b2x_gpu.py`, `bench_b2x.py` | Probe run (612 rows); server trials of the gate script (the first stopped at a check bug, fixed; the full one gave 611 of 612 rows, BENCHMARKS.md); the GPU probe exits cleanly without CUDA |

Routing: `router.B2X_CAPABILITIES` is empty; every item runs PyTorch.

### Mistakes found and corrected during the batch

- I wrote the Rust kernels before the probe had finished. The build rule was fixed first, and the probe then sent every
  item to `BUILD`, so nothing was built that the rule would have left out.
- The first Python wrappers detached their inputs before `autograd.Function.apply`, so no gradient flowed; the parity
  tests caught it.
- The first parity tests drew a new output gradient for each side of a comparison.
- Three PyTorch conventions (Hardsigmoid's and CELU's gradients, the spectral-norm order) were missed at first
  (RESEARCH_LOG.md, R9).
- The gate script's checks perturbed targets as well as inputs, which took BCE targets out of [0, 1]; the first trial
  stopped there. The checks now vary the main input only (all inputs are covered by the test suite).

### Open

- An optimization round before the gate (RESEARCH_LOG.md, R9): vectorized `tanh` and `log1p`, fewer passes and a
  lower thread threshold for the row kernels, `f32` loops for the point-wise losses, a parallel DINO gradient.
- Then the gate on the reference machine and the GPU probe on the RTX 3060.
- B1 backfill (section 2.4).

## B2 backfill, optimization round (2026-12-23)

**Scope, from the owner's message of 2026-12-22:** optimize the backfill kernels before the gate, on three causes
(element-wise transcendental functions and point-wise losses; softmax and the norms at mid sizes; DINO's gradient).
Keep every item callable and tested, keep `router.B2X_CAPABILITIES` empty, run no gate on the reference machine, start
neither the B1 backfill nor B3.

### Counts (rule 4)

Unchanged by this round: no item was added or removed, and no gate ran on the reference machine.

| Section | Total required (N) | VERIFIED-PASS (X) | VERIFIED-DELEGATE (Y) | PENDING-TARGET | MISSING/STUB (Z) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 2.13 (B2 and backfill) | 61 | 3 (GELU, SiLU, Mish; phase 1 gate) | 0 | 58 | 0 |

### Changed

| Cause (RESEARCH_LOG.md, R9) | Change | Checked by, `VERIFIED (server)` |
| :--- | :--- | :--- |
| `tanh`, `ln`, `ln(1 + u)` one value at a time | `float32` polynomials; one `ln(1 + exp(-abs(x)))` for Softplus, LogSigmoid, BCE with logits | `b2x_tests.rs` accuracy test against `f64` (relative error below 5e-7); all parity tests |
| Point-wise and class losses in `f64`, kind inside the loop | Computed in the input's type, kind outside the loop | Parity tests in `float32` and `float64`, gradcheck |
| Norms in several passes; compiler vectorization depended on the build | One read for the moments, shifted by the first value; explicit AVX2 sums for `float32`; BatchNorm per-channel blocks; GroupNorm backward in 8 lanes | A BatchNorm `(N, C)` parity row; large-shape tests against `float64`, one with a LayerNorm input offset by 50; a test that the AVX2 sums equal the portable ones bit for bit |
| Threads below the size where they pay | Work estimate per call instead of fixed thresholds | Large-shape tests that run the threaded paths against PyTorch in `float64` |
| DINO one sample at a time | 8 lanes per sample, parallel sample blocks | Parity and large-shape tests |

Server trial of the gate script (information only): `HERO` 63 to 115, `ADOPT` 11 to 14, `DELEGATE` 530 to 474 of 612
rows (BENCHMARKS.md).

Tests: 743 Python tests pass (704 before, plus 39 new), 18 skipped (CUDA); all Rust tests pass with and without default
features; clippy (both CI configurations), rustfmt, ruff, mypy, the licence check, the docs examples and
`mkdocs build --strict` pass. `UNVERIFIED`: CI's `cargo check` on Rust 1.85 (this server cannot download that
toolchain); the new AVX2 code follows the pattern of `native.rs`, which that job already builds.

### Mistakes found and corrected during the round

- My first large-shape test drew the output gradient in the input's type, so the `float32` and `float64` runs got
  different gradients and the comparison failed for a reason that was the test's. It now draws in `float64`.
- The first one-pass moment sums were vectorized in my Rust test program but not in the wheel's build; found by reading
  the machine code, fixed with explicit AVX2 sums.
- My report on the backfill said clippy passed in both CI configurations. It did not: `b2x_tests.rs` had a tuple type
  that clippy's `type_complexity` lint rejects under `-D warnings` (checked again on commit `d88a092` today). That
  patch would have failed CI's clippy step. This round names the type (`PointCase`), and both clippy configurations
  now pass.
- I split the cross-entropy sums into two sweeps as for the norms; that was slower, measured, and undone.
- The first thread rule started threads at 256 x 256 for LayerNorm, which made the call slower inside Python (50 against
  22 us); the rule was raised.

### Follow-up from the Ryzen kernel timings (2026-12-23)

- Tanh and Sigmoid gradients now come from the saved output, as in PyTorch (Tanh's gradient was 0.2x to 0.4x).
- LayerNorm's gradient uses at most 16 tasks and merges their partial sums in parallel (0.28x at 256 x 4096).
- Checked on the server: the Rust tests, the B2 and backfill Python tests (329, including new ones that the output path
  is used and agrees with the input path), clippy for `alrust-core` and `alrust-bindings` with and without default
  features, ruff and mypy. The full test suite runs on the reference machine (plan agreed with the owner).

### Open

- The gate on the reference machine: `python python/benchmarks/bench_b2x.py --update-benchmarks`.
- The GPU probe on the RTX 3060: `python python/benchmarks/probe_b2x_gpu.py`.
- PReLU, VICReg, Barlow Twins, CTC and NLL were not part of this round and stay slow on the server.
- B1 backfill (section 2.4).

## B2 backfill, gate and routing (2026-12-23)

The gate ran on the reference machine (DECISIONS.md, "B2 backfill, routing"; BENCHMARKS.md, "B2 backfill"). An item
counts as `VERIFIED-PASS` if the routing sends at least one of its gate rows to Rust, and as `VERIFIED-DELEGATE` if the
gate ran its Rust kernel and none of its rows passed. The 52 backfill items of AUDIT_MATRIX.md map onto the gate's 51
items (Dice, IoU/Jaccard and Tversky share one gate item; Focal has two, softmax and sigmoid).

### Counts (rule 4)

| Section | Total required (N) | VERIFIED-PASS (X) | VERIFIED-DELEGATE (Y) | PENDING-TARGET | MISSING/STUB (Z) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 2.13 (B2 and backfill) | 61 | 37 (GELU, SiLU, Mish from phase 1; 34 backfill items) | 18 | 6 (the B2 items: GLU, SwiGLU, GeGLU, ReGLU, Sparsemax, RMSNorm) | 0 |

X + Y = 55, not 61: the B2 gate (`bench_b2.py`) has not run yet, so by rule 4 section 2.13 is not complete.

- `VERIFIED-PASS` (34): ELU, SELU, CELU, Softplus, Softsign, Tanh, Sigmoid, LogSigmoid, Softmax, LogSoftmax, GroupNorm,
  InstanceNorm, SpectralNorm, LocalResponseNorm, Dropout, KL, BCE, BCEWithLogits, MSE, L1, SmoothL1/Huber, Focal, Margin,
  CosineEmbedding, CTC, Quantile/Pinball, Hinge, MultiMargin, MultiLabelSoftMargin, PoissonNLL, GaussianNLL, VICReg,
  Barlow Twins, DINO.
- `VERIFIED-DELEGATE` (18): ReLU, LeakyReLU, PReLU, Hardswish, Hardsigmoid, Gumbel-Softmax, LayerNorm, BatchNorm, WeightNorm,
  DropPath, Stochastic Depth, CrossEntropy, NLL, Dice, IoU/Jaccard, Tversky, Contrastive/InfoNCE, Triplet. Each has a
  built and gated Rust kernel (the prototype that rule 2 asks for). Dice, IoU/Jaccard and Tversky are `DELEGATE` on their
  inference rows only: their training rows were not measured with Rust (see below).

### Mistakes found

- The gate gave every floating-point input a gradient in training rows, including the targets of 9 losses. Their
  kernels give no target gradient, so those 54 rows timed PyTorch against PyTorch. The routing keeps that case
  closed; measuring ordinary training (target without a gradient) needs gate rows of its own.
- The first `torch.compile` attempt failed again because of the space in the Windows user folder; fixed by moving
  PyTorch's compile cache, not by changing the gate.

### Checked

On the server: all Python tests (744 passed, 18 skipped), including the new routing test; ruff, mypy; `audit_matrix.py
--check`; the routing script run against the gate's JSON file (152 rows to Rust, none that failed). On the reference
machine: the gate itself. Not yet run there: the test suite with the routing on (the server has AVX-512, so the
routing is off there except in the routing test).

### Open

- The B2 gate (`bench_b2.py`, 144 rows) on the reference machine, in the same developer shell.
- Gate rows for ordinary training of the 9 losses above.
- The GPU probe on the RTX 3060 (`probe_b2x_gpu.py`).
- B1 backfill (section 2.4).

## B2 gate and routing (2026-12-23)

The B2 gate ran on the reference machine (DECISIONS.md, "Batch B2, routing"; BENCHMARKS.md, "B2"): 144 rows, 57 `HERO`,
8 `ADOPT`, 5 `CANDIDATE_LOW_MARGIN`, 74 `DELEGATE`, 0 `INCOMPLETE`. Same counting rule as for the backfill: an item is
`VERIFIED-PASS` if the routing sends at least one of its gate rows to Rust.

### Counts (rule 4)

| Section | Total required (N) | VERIFIED-PASS (X) | VERIFIED-DELEGATE (Y) | PENDING-TARGET | MISSING/STUB (Z) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 2.13 (B2 and backfill) | 61 | 43 (GELU, SiLU, Mish from phase 1; 34 backfill items; 6 B2 items) | 18 | 0 | 0 |

X + Y = 61 and Z = 0: by rule 4, section 2.13 is complete.

- New `VERIFIED-PASS` (6), with the gate rows that go to Rust: Sparsemax 23 of 24, RMSNorm 19, GeGLU 12, SwiGLU 7,
  GLU 2, ReGLU 2. The last two pass on two rows each: in practice they run PyTorch almost everywhere, and the item list
  should not be read as "alrust's GLU is faster".
- Not gated, so PyTorch always: GeGLU with the tanh GELU, RMSNorm without a weight. They are parts of the GeGLU and
  RMSNorm items, not items of their own.

### Mistakes found

- The modules decided "training" from the first tensor only, so RMSNorm, LayerNorm, GroupNorm or BatchNorm on data that
  needs no gradient, with a weight that does, used the inference row. Fixed; the backfill table regenerated after the
  fix is the same, byte for byte.
- Chapter 10 of the guide still said that LayerNorm, softmax, cross-entropy and the other 2.13 items were not in alrust;
  they have been since the backfill. Fixed.

### Checked

On the server: all Python tests (747 passed, 18 skipped, the same with an AVX2 CPU simulated), including the new routing
tests; ruff, mypy (Linux and Windows), licence headers, the documentation examples, `mkdocs --strict`,
`audit_matrix.py --check`; the routing script run against the gate's JSON file (65 rows to Rust, none that failed). Not
yet run on the reference machine: the test suite with this routing on.

### Open

- Gate rows for ordinary training of the 9 backfill losses (target without a gradient).
- The GPU probe on the RTX 3060 (`probe_b2x_gpu.py`).
- B1 backfill (section 2.4), then B3: each waits for the owner's approval.
