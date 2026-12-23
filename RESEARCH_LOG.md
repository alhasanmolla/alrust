# Research log

What failed, why, and what is worth trying next. Results live in [BENCHMARKS.md](BENCHMARKS.md), decisions in
[DECISIONS.md](DECISIONS.md).

| Label | Meaning |
| :--- | :--- |
| `RESEARCH-RETEST` | Failed or missed the gate, and the hardware limit leaves room. Needs a new idea and a new gate |
| `ARCHITECTURALLY_BOUND` | A hardware limit makes 1.3x impossible. Needs a calculation from measured data |
| `NOT_ADOPTED` | Failed, not proven impossible, not planned |

**Rule for retries.** A retry needs a new idea, not a new run of the same code. Its pass rule and shapes are written
down before measuring, and the shapes are new. Repeating a noisy benchmark until it passes is not research.

Hardware limits used below:

- **Ryzen 7 5800X:** 8 cores, 32 `f32` operations per core and cycle (two 256-bit FMA units), at most 4.7 GHz: below
  1203 GFLOP/s. All-core clocks are lower, so the real limit is too. 512 KB L2 per core, 32 MB shared L3.
- **RTX 3060 12 GB:** 360 GB/s memory bandwidth (manufacturer's figure).

## R1. Mish on the GPU

**Result:** 0.55x, 0.78x and 0.99x of `F.mish` at 4k, 1M and 16M elements, `VERIFIED (local)` 2026-12-20. Earlier runs:
0.41x to 1.01x.

**Limit.** Mish reads 4 bytes and writes 4 bytes per element. At 360 GB/s that takes at least `8 n / 360e9` seconds.

| Elements | Minimum | PyTorch | PyTorch's throughput | Best possible speedup | Label |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 16,777,216 | 0.373 ms | 0.411 ms | 327 GB/s, 91 % of the limit | **1.10x** | `ARCHITECTURALLY_BOUND` |
| 1,048,576 | 0.0233 ms | 0.0345 ms | 243 GB/s | 1.48x | `NOT_ADOPTED`, not proven |
| 4,096 | 0.0001 ms | 0.0120 ms | not limited by memory | no useful bound | `NOT_ADOPTED`, not proven |

So 1.3x is impossible for large tensors: PyTorch already uses 91 % of the memory bandwidth. For small ones the time is
the cost of starting a GPU kernel, which both libraries pay. That is an explanation, not a proof.

DECISIONS.md used to say "the PyTorch kernel is already optimal". That is shown for large tensors only and has been
corrected.

**What could still help:** fusing Mish with its neighbours (for example `linear + mish`), which saves one trip through
memory. `torch.compile` does this kind of fusion too, so it is the one to beat. Low priority.

## R2. Dense LSTM

**Result:** 26 of 30 rows. The four misses are small dense batches with H=256 (0.84x to 1.17x). Large dense batches
reach 1.12x to 1.28x, as information. `VERIFIED (local)` 2026-12-19.

**Limit.** The matrix products need `2 * T * B * 4H * (I + H)` operations, three times that for training.

| Shape | Mode | alrust | PyTorch | Share of 1203 GFLOP/s, PyTorch |
| :--- | :--- | :--- | :--- | :--- |
| `B=1 T=32 H=256` | inference | 56 GFLOP/s | 67 GFLOP/s | 6 % |
| `B=1 T=32 H=256` | training | 65 | 60 | 5 % |
| `B=4 T=32 H=256` | inference | 187 | 177 | 15 % |
| `B=64 T=64 H=256` | inference | 380 | 334 | 28 % |
| `B=64 T=64 H=256` | training | 335 | 292 | 24 % |

Nobody is near the limit, so this is **not** `ARCHITECTURALLY_BOUND`. Label: `RESEARCH-RETEST`.

**Diagnosis of the small batches.** Two causes, both visible in this table from the development server (one sequence,
32 steps, inference, PyTorch limited to AVX2, `UNVERIFIED (server)`):

| H | Recurrent weights | alrust, 1 thread | alrust, 2 threads | PyTorch, 1 thread | PyTorch, 2 threads |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 128 | 256 KB | 29.5 GFLOP/s | 32.0 | 28.0 | 23.9 |
| 256 | 1 MB | 40.8 | 48.5 | 29.9 | 47.3 |
| 384 | 2.3 MB | 25.5 | 36.1 | 21.7 | 58.3 |
| 512 | 4 MB | 18.1 | 22.5 | 17.1 | 44.3 |

1. **No parallel recurrence.** Threads share the work by sequence, so one sequence runs its recurrence on one core.
   On one thread alrust is at least as fast as PyTorch at every size; PyTorch overtakes it by using more threads.
2. **Weights outgrow the L2 cache.** The server has 2 MB per core, and throughput falls above it. The Ryzen has 512 KB,
   and the recurrent weights take 1 MB at H=256 and 256 KB at H=128. The misses on the Ryzen are all H=256
   rows, which fits this explanation but does not prove it.

**Next idea (H6): split the recurrent weights by rows.** Each thread owns some rows of `W_hh` and they meet at a
barrier after every step.

- Cache: with 4 threads at H=256 each one owns 256 KB, which fits into L2.
- Cost: one barrier per step. With an assumed 1 microsecond each, 32 steps cost 0.03 ms of 0.60 ms.
- Expected: between 2x and 3x over the present code at `B=1 T=32 H=256`. `HYPOTHESIS`; 1.55x over the present code is
  enough to pass the gate there (0.84x to 1.30x).
- Risk: Windows may pause a thread at a barrier, and the others then wait. PyTorch's spinning workers make that worse.
- First experiment: the recurrence of one sequence alone, outside the LSTM: `scripts/run_experiment.py`
  (`crates/alrust-core/examples/row_split.rs`). Fixed on 2026-12-20 before the first measurement:
  - Deciding case: 32 steps, H=256, calls back to back, on the Ryzen. Waking the threads counts.
  - **Stop if 4 threads are less than 1.6x faster than one** thread of the same code.
  - H=128 and H=512, 2 and 8 threads, calls after a pause of 2 ms, and today's kernel are measured for information. If
    the gain disappears after a pause, that limits where the idea may be used.
  - Every thread count must give bit-identical results, checked against a plain `f64` version.
  - Added after a trial run on the development server, for information: a version that reads the weights as PyTorch
    stores them. The deciding version keeps them in panels, and arranging those is not part of its time; the library
    would have to pay for it on every call or cache them.

  **Result on the Ryzen, `VERIFIED (local)` 2026-12-20: go on.** Speedup over one thread with panels; milliseconds in
  brackets:

  | H | 2 threads | 4 threads | 8 threads | 8 threads after a pause | Today's kernel |
  | :--- | :--- | :--- | :--- | :--- | :--- |
  | 128 | 1.73x | 2.71x | 2.87x (0.033) | 2.10x | 0.62x (0.151) |
  | 256 | 2.00x | **4.17x** (0.102) | 4.47x (0.095) | 5.93x | 0.87x (0.489) |
  | 512 | 1.90x | 3.65x | 4.34x (0.378) | 6.98x | 0.91x (1.805) |

  Weights as PyTorch stores them are nearly as good with 8 threads (4.11x at H=256), so short calls need no arranging.
- Built into the LSTM for inference on 1 to 4 dense sequences (`native_split.rs`). Results equal the old path
  bit for bit. Only one such call runs at a time in the process: two could each hold threads the other waits for. A
  second one takes the old path.
- New risk, seen on the development server: right after a parallel PyTorch operation, spinning threads on both of its
  cores made a call five times slower than PyTorch. The gate now tests this case.
- **First gate on the Ryzen: not passed, 33 of 36.** Misses: 1.28x, 1.28x and 1.12x with H=384 or 512 and 3 or 4
  sequences. Throughput stops at about 280 GFLOP/s between H=256 and H=512 while PyTorch's grows from 169 to 251.
  Diagnosis: the weights of one thread outgrow its L2 cache (256 KB at H=256, 576 KB at H=384, 1 MB at H=512). It fits the
  numbers; cache misses were not measured on the Ryzen. The simulation below supports it. Calls right after a PyTorch operation passed with 1.43x to 1.77x.
- Second version: H up to 256, smaller calls are split too. **Gate with new shapes passed, 41 of 41**, 1.31x to 2.97x,
  `VERIFIED (local)` 2026-12-20.
- Still open for larger H: more threads would shrink each share, but this CPU has 8 cores.
- **Cache misses, simulated** (2026-12-20, `scripts/profile_kernels.py`, Callgrind with a 512 KB, 8-way last cache, one thread,
  4 sequences, 64 steps). Reading misses per step, as a share of the cache lines of the recurrent weights:

  | Weights | LSTM | GRU |
  | :--- | :--- | :--- |
  | 432 KB (GRU H=192), 484 KB (LSTM H=176) | 0.51 | 0.31 |
  | 576 KB (LSTM H=192), 588 KB (GRU H=224) | 1.19 | 1.18 |
  | 1 MB (LSTM H=256), 768 KB (GRU H=256) | 1.18 | 1.18 |

  Both kernels reload all their weights at every step once these exceed 512 KB, at different hidden sizes. This confirms the
  cause that was only assumed above. It is a simulated cache, not a counter of the Ryzen.
- Training is not covered. Its backward pass needs the same split with transposed weights.
- A good result is not a gate pass. It only justifies building the idea into the LSTM, with a gate of its own.

**Large dense batches** need another idea. At `B=64 T=64 H=256` inference the gate asks for 9.9 ms, 434 GFLOP/s or 36 % of
the limit; alrust takes 11.3 ms. No cause measured yet: profile first.

## R3. Tanh RNN memory

**Result:** 1.49x (dense) and 1.31x (variable length) of PyTorch's extra memory, `VERIFIED (local)`. A loss in memory,
not in speed. Not diagnosed yet. `RESEARCH-RETEST`, small.

## R4. SiLU and large exact GELU on the CPU

**Result:** between about 0.6x and 1.6x in the ranges left to PyTorch, changing between runs. For tensors larger than the
L3 cache both libraries mostly wait for memory, so a large win is unlikely there (`HYPOTHESIS`, memory bandwidth of the
reference machine not measured). `NOT_ADOPTED`; the router uses PyTorch.

## R5. LSTM and GRU on CPUs with AVX-512

The rules allow Rust only where PyTorch uses AVX2, because nothing else was measured. Ryzen 7000 and newer and many servers
have AVX-512, so their users get PyTorch. The Rust kernels themselves use AVX2 and would run there.

First look on the development server (2 cores, AVX-512, PyTorch 2.16), Rust forced, against PyTorch's packed route,
`UNVERIFIED (server)`, three sets of lengths:

| Model | H=64 | H=128 | H=256 |
| :--- | :--- | :--- | :--- |
| LSTM, inference | 2.3x to 2.4x | 1.7x to 1.9x | 1.0x to 1.1x |
| LSTM, training | 3.2x to 3.8x | 3.0x to 4.8x | 2.5x to 3.0x |
| GRU, inference | 2.3x to 3.0x | 1.4x to 1.5x | 0.9x to 1.1x |
| GRU, training | 3.0x to 4.1x | 2.0x to 3.8x | 1.9x to 3.2x |

`RESEARCH-RETEST`, and worth it: this decides how many people gain from the library. It needs a gate on a real AVX-512 desktop
or server. The H=256 inference rows also missed on this server with AVX2, where the reference machine then passed them.

## R6. Batch B1: element-wise recurrences

`MinGRU`, `MinLSTM`, `QRNN`, `RGLRU`, `LRU`, `IndRNN` and `SRU`, December 2026. All numbers below are from the development
server (2 cores, AVX-512, PyTorch 2.16), `UNVERIFIED (server)`. None is the gate, which runs on the reference machine.

**The parallel scan is no baseline.** The log-space scan of Feng et al. (2024) replaces the loop by `cumsum` and
`logcumsumexp`. `python python/benchmarks/probe_parallel_scan.py` compares it with the plain PyTorch loop of
`h = a * h + b`:

| T | B | H | Parallel scan / loop | Its largest error |
| :--- | :--- | :--- | :--- | :--- |
| 16 | 8 | 64 | 8.4x slower | 6.9e-06 |
| 128 | 8 | 256 | 8.6x slower | 6.3e-05 |
| 512 | 64 | 256 | 46.0x slower | 4.0e-04 |

On a CPU there is no parallel hardware for it to use, and it does several passes over the data in place of one. The first,
cruder timing quoted in DECISIONS.md (five calls, no warm-up) gave 5x to 37x. The gate therefore compares with the loop and
with `torch.compile` of the loop, not with this scan.

**`torch.compile` fuses the loop.** In an early trial with an unfused Rust scan, the compiled loop beat Rust in dense rows
with 16 steps: it fuses the gate arithmetic and the recurrence into one kernel per step. That is why the Rust kernels now
fuse the gates, the recurrence and the output in one pass, forward and backward (`alrust-core/src/cells.rs`). The compiled
loop is part of the gate; the trial below left it out (`--no-compile`) because compiling takes 10 to 25 seconds per shape on 2
cores.

**The first fused kernels were not vectorized.** Single-thread cost per value, `T=16, B=64, H=256`, in a throwaway
micro-benchmark:

| Kernel | First version | Now |
| :--- | :--- | :--- |
| MinGRU | 3.36 ns | 1.24 ns |
| RG-LRU | 36.0 ns | 4.95 ns |
| SRU | 13.98 ns | 2.45 ns |

What changed, in the order it was done: (1) `exp` from the standard library is a call per value; the `f32` kernels
use a polynomial `exp` with relative error below 1e-7 (2.6 ns to 1.1 ns per value on its own). (2) Closures do not inherit
`#[target_feature(enable = "avx2")]`, so the loops became plain functions inlined into the AVX2 entry point; this alone
changed little. (3) The per-column parameters were optional slices, checked for emptiness inside the loop. Their presence
is now a constant of each cell (`Cell::COLUMNS`), so the check disappears at compile time. This last step made the
difference: RG-LRU went from 40 ns to 4.95 ns per value, SRU from 18 ns to 2.45 ns.

**Trial, all 420 rows, without `torch.compile`.** BENCHMARKS.md, B1, has every row. 395 of 420 rows reach 1.30x. All 210
training rows pass (1.31x to 71.8x). 185 of 210 inference rows pass; the 25 misses (0.84x to 1.29x) are all at `B=64`
or `H=256`, where both sides spend most of their time in the same matrix product: for `MinGRU`, `T=16, B=64, H=256`, the
projection takes 66 % of the Rust layer's time (61 % at `T=128`), so even a free loop could gain at most 1.5x to 1.6x. At
`T=128, B=64, H=256` the Rust loop alone is only 1.1x faster than PyTorch's. A likely reason, not yet measured: at that size
both are limited by memory traffic, and both read and write the same data.

**What follows.** Under the original rule a layer needs all 60 rows at 1.30x; if the reference machine looks like this
server, no layer passes it. The owner has since set a tiered gate (DECISIONS.md, "Batch B1, tiered gate"), written after this
trial and before the gate run. Sorted by its thresholds, this trial's medians give 395 `HERO`, 15 `ADOPT`, 9
`CANDIDATE_LOW_MARGIN` and 1 `DELEGATE` row (0.84x, MinGRU dense `T=16, B=64, H=256` inference). That sorting is only
indicative: the trial has no p95 and no significance test, and a smoke test of the new script on the same server put two
large-batch inference rows at `DELEGATE` (MinGRU `T=16, B=64, H=256`, dense 1.26x / 1.13x and packed 1.07x / 0.82x on p50 /
p95, neither significant on p95). Large-batch inference stays the weak spot. Which rows Rust takes is decided after the gate
run, from its tiers. Until then the layers run their PyTorch loops.

## R7. The B1 gate on the reference machine

Ryzen 7 5800X, Windows 10, PyTorch 2.14.1, 8 threads, AVX2, 2026-12-22. `VERIFIED (local)`. Tiers and routing:
BENCHMARKS.md, B1, and DECISIONS.md, "Batch B1, routing".

**The server trial was too pessimistic for large batches.** On the 2-core AVX-512 server, 25 inference rows at `B=64` or
`H=256` missed 1.30x (R6). On the reference machine the lowest row is 1.20x (QRNN dense `T=16, B=64, H=256`, inference), and
only 3 rows are below 1.30x. All 210 training rows are `HERO`. A likely reason, not measured: with 8 threads the shared
matrix product takes a smaller share of the time, so the loop, where Rust wins, takes a larger one. A gate on the
machine that matters is not optional.

**p95 over 50 runs is fragile, as feared.** The one `DELEGATE` row is decided by one Rust run of 1.13 ms among 49 runs of
about 0.20 ms. p95 of 50 runs lies between the third- and fourth-slowest values, and the bootstrap draws that run often enough to put the lower
bound of the p95 speedup at 0.70. The p50 win (2.58x, lower bound 2.54) is not in doubt. The tier rule was followed anyway;
a larger number of runs, or a trimmed p95, would be a change to write down before a future gate, not a reason to reverse
this one.

**`torch.compile` did not run.** Its CPU backend compiles C++ and needs MSVC on Windows (`InvalidCxxCompiler`). The script
caught the error, saved it to `reports/torch_compile_error.txt` and went on with the loop as the only baseline, while its
summary still said `compile baseline: yes`. The summary now reports what happened. The routing leaves the affected dense
rows (at most 128 steps) in PyTorch until they are compared with the compiled loop.

**Run time.** The gate took 457 minutes, not the 1 to 2 hours estimated beforehand. The PyTorch loop's training call at
`T=512, B=64, H=256` alone takes 2 to 7 seconds, and each contender gets 5 warm-up calls, a calibration call and 50 timed
runs per row.

## R8. Batch B2: activations, norms and losses

Development server (2 cores, AVX-512, PyTorch 2.16), 2026-12-22, `UNVERIFIED (server)`. Nothing here is the gate.

**Choosing what to build.** A headroom probe (`probe_b2_headroom.py`, BENCHMARKS.md, B2) compares the best PyTorch time
with an estimated floor. The first two versions of the floor were wrong: timing `x.clone()` charged page faults for a
fresh 128 MB buffer (the floor came out above PyTorch), and timing a copy into an existing buffer left out the cost of
allocating the result, which both PyTorch and Rust pay (the floor came out far below). The version used writes every
output into fresh memory and reads every input once; it was still off by up to about 30 % and ignores arithmetic. With
that caveat: Sparsemax had 10x to 351x headroom over the sort-based PyTorch form; PyTorch's CPU `rms_norm` turned out to
be several separate operations (eager 2.7x slower than `torch.compile` at 4096 x 4096); cross-entropy had 3.8x to 4.8x
over `torch.compile` at 4096 x 1024 but none at 1 row; LayerNorm, GroupNorm and softmax have native one-pass kernels.

**A convention bug caught by the tests.** `F.glu` applies the sigmoid to the second half (`a * sigmoid(b)`). The first
kernel applied it to the first half, and so did the first test reference; only the comparison with `F.glu` itself
caught it. All four gated units now put the activation on the second half.

**Why the first trial lost.** The first server trial (eager baseline only) had the gated units and RMSNorm losing most
rows. Measured separately:

| Cost | Before | After |
| :--- | :--- | :--- |
| RMSNorm forward, 16 x 4096, one thread, in Rust | 1.84 ns per value | 0.43 ns per value |
| ReGLU at 16 x 4096, bare Rust call from Python | 27.2 us through the thread pool | 8.8 us on the calling thread |
| GLU at 1 x 256, whole Python function | 9.7 us (kernel 0.6 us) | 6.0 us (PyTorch's `F.glu`: 2.3 us) |

RMSNorm's sums indexed a closure, so bounds checks kept them scalar; fixed eight-wide chunks vectorize. With a thread
threshold of 2^16 values, calls whose work takes about 12 us on one thread went through the thread pool, which cost
more than it saved; the threshold is now 2^18 values. The wrapper's remaining fixed cost is routing, allocation and
reshaping. PyTorch's `F.glu` costs 2.3 us in all at that size, so the smallest rows stay with PyTorch whatever the
kernel does.

**Second trial, eager baseline only** (BENCHMARKS.md, B2): Sparsemax 21 `HERO` of 24; RMSNorm 8 `HERO` and 4 `ADOPT`;
GeGLU 6 `HERO`; ReGLU 4; SwiGLU 2; GLU none. The sigmoid GLU competes with `F.glu`, a native fused kernel, and its Rust
loop costs about 1.1 to 1.4 ns per value on this server against 0.6 ns for PyTorch's sigmoid. Wins are at 4096 rows,
where the result is too big for the cache. The gate adds `torch.compile`, which fuses `a * act(b)` as well, so the gated
units may lose most of these rows on the reference machine.

## R9. B2 backfill: the rest of section 2.13

Development server (2 cores, AVX-512, PyTorch 2.16), 2026-12-22, `UNVERIFIED (server)`. Nothing here is the gate.

**Why every item was built.** The owner's enforcement rules of 2026-12-22 ask for an API, a stub and a parity test for every
item, a kernel wherever the probe shows room, and no `DELEGATE` without a prototype or proof. The probe
(`probe_b2_backfill.py`, eager baseline, 612 rows) put all 51 probed items above the build rule (BENCHMARKS.md, "B2
backfill"). Its floor counts memory traffic and alrust's call cost but no arithmetic, so it overstates the room of
items heavy in `exp`, `log` and `pow`: it can send an item to `BUILD` wrongly, never to `DELEGATE` wrongly.

**Matching PyTorch to the last bit.** The parity tests run in float64 at a relative tolerance of 1e-9, which found three
places where PyTorch's formula is not the textbook one:

- Hardsigmoid's gradient multiplies by the `float` constant 1/6 (relative error 3e-8 in float64).
- CELU's gradient uses `1 / alpha` with alpha rounded to `float` (`derivatives.yaml`), while its forward pass does not.
- The spectral-norm parametrization computes `u = normalize(W v)` before `v = normalize(W^T u)`, the opposite of the
  older hook-based `spectral_norm`, and treats both as constants for the gradient.

The kernels now do the same. CTC's gradient, in PyTorch and here, is taken with respect to the logits behind
`log_softmax` (it sums to zero over classes); finite differences agree only through `log_softmax`, which is how the
tests check it, and the Rust tests also check the loss against a brute-force sum over every alignment.

**Server trial** (`bench_b2x.py --no-compile`, 611 of the 612 rows, eager baseline, BENCHMARKS.md): 530 rows `DELEGATE`, 63 `HERO`, 11 `ADOPT`; most
kernels lose. The causes, from the per-row numbers:

- Element-wise activations are bound by memory, and PyTorch's AVX-512 loops already run at it; alrust adds about 6 us of
  routing and allocation per call. Small rows lose to that, large rows tie at best.
- `tanh`, `log1p` and `ln` come from the standard library one value at a time, so Tanh, Softplus and LogSigmoid run at
  0.01x to 0.4x. A vectorized polynomial, as `exp_fast` is for `exp`, is the fix.
- Softmax, log-softmax, LayerNorm, BatchNorm and GroupNorm run at 0.2x to 0.5x: three passes over each row, and a single
  thread below 2^17 values where PyTorch uses both cores.
- The point-wise losses compute every value in `f64` with the kind chosen inside the loop, so they do not vectorize.
- DINO's gradient runs one sample at a time on one thread.

What wins already: Softsign, LocalResponseNorm, InstanceNorm at some shapes, Dropout (mask and multiplication in one
pass), the overlap losses (Dice, Jaccard, Tversky), hinge, pinball, multi-class margin, Gaussian NLL, cosine embedding
and a few rows of the others.

**Consequence.** Running the backfill gate on the reference machine now would mostly measure these implementation
costs, and the `DELEGATE` rows would not be the proof that the rules ask for. The next step is an optimization round on
the causes above, then the gate.

## R10. B2 backfill: the optimization round

Development server (2 cores, AVX-512, PyTorch 2.16), 2026-12-23, `UNVERIFIED (server)`. Nothing here is the gate, and
`router.B2X_CAPABILITIES` is still empty. The owner asked for this round before the gate, on the causes found in R9:
element-wise transcendental functions and point-wise losses, softmax and the norms at mid sizes, and DINO's gradient.

**What changed, by cause.**

- *Transcendental functions one value at a time.* `float32` now has branch-free polynomial `ln`, `ln(1 + u)` and `tanh`
  (relative error below 5e-7 against `f64` over 1e-30 to 1e30, checked in `b2x_tests.rs`), and one shared
  `ln(1 + exp(-|x|))` for Softplus, LogSigmoid and BCE with logits: one `exp`, then `2 atanh(e / (2 + e))` by its series,
  which needs one division and no range reduction because `e` is at most 1. The point-wise and class losses now compute
  in the input's own type with the loss kind chosen outside the loop (before: every value in `f64`, kind inside the
  loop). `float64` keeps the standard library's functions.
- *Norms in several passes and the wrong vector width.* LayerNorm and GroupNorm read each row once for their moments:
  sums of `x - x0` and of its square, where `x0` is the row's first value (the shift keeps the variance from cancelling
  in `float32`), and normalise with `(x - x0) - m`. BatchNorm gets the same one-pass sums per channel; for `(N, C)` input
  with at least 64 channels the threads now own blocks of channels, so no partial sums need merging. GroupNorm's backward
  sums ran one value at a time and now run in 8 lanes. Disassembly showed that the compiler's own vectorization of the
  moment sums depended on the build profile: 8 lanes in a test program, 4 lanes with shuffles in the wheel's thin-LTO
  build. For `float32` on AVX2 these sums are now written out with AVX2 instructions; a test checks that they give the
  same bits as the portable loop. A raw LayerNorm call of 64 x 256 went from 13.5 to 4.7 us.
- *Softmax.* Kept as three sweeps (maximum; `exp` and sum; scale), of which only the first reads the row from memory.
  A one-pass "online" softmax would need a second `exp` per value, and `exp` is what bounds this kernel.
- *Threads at mid sizes.* The fixed thresholds (2^14 to 2^15 values) are replaced by a work estimate: values times a
  rough cost per value (1 for piecewise-linear functions, 2 for the norms, 8 for `exp`, `ln` or a division), with
  threads from 2^19 units. Handing a call to the thread pool cost 10 to 20 us in a Rust test program on this server,
  and inside Python more: at 256 x 256 the threaded LayerNorm took 50 us, the single-threaded one 22 us.
- *DINO one sample at a time.* Each sample's teacher and student softmaxes now run in 8 lanes, samples run in parallel
  blocks, and the gradient is scattered back to the `(view, sample, class)` layout in parallel.

**What did not work.** Splitting the cross-entropy row sums (`sum exp(x - m)` and `sum x`) into two sweeps, as for the
norms, made the gradient slower (54 against 25 us at 64 x 256, in a Rust test program); it is back to one loop.

**Results.** Raw kernels against PyTorch's operations, before and after, are in BENCHMARKS.md ("Kernel timings before
and after the optimization round"). Tanh, Softplus, LogSigmoid, BCE with logits, BatchNorm and the cross-entropy
gradient went from 0.01x to 0.2x of PyTorch's speed to between 0.12x and 4.5x. On this server alrust is now faster than
PyTorch for DINO (2.6x to 4.5x), MSE (1.5x to 7x) and BCE with logits (1.5x to 4.5x) at every shape, for LogSigmoid at
three of four, and for cross-entropy at 4096 x 4096 (2x); Softplus and BatchNorm are about even. It is still slower for
Tanh (0.1x to 0.9x, forward and backward), softmax and LayerNorm at the mid sizes (0.5x to 0.9x) and the cross-entropy
gradient below 4096 x 4096 (0.25x to 0.6x). PyTorch uses AVX-512 here and alrust uses AVX2, so the reference machine,
which has AVX2 only, may show smaller gaps; that is a guess until the gate runs.

**Server trial of the gate script**, through the modules and `autograd` (BENCHMARKS.md, "Trial before and after the
optimization round"): `HERO` rows went from 63 to 115 and `ADOPT` from 11 to 14 of 612; `DELEGATE` from 530 to 474.
The largest moves: DINO (median s 0.05 to 1.38, 9 of 12 rows `HERO` or `ADOPT`), Tanh (0.07 to 0.37), Softplus (0.11
to 0.52), LogSigmoid (0.10 to 0.77), BatchNorm (0.13 to 0.59), cross-entropy (0.15 to 0.40), MSE (0.34 to 0.91),
Gaussian NLL (0.86 to 2.10). In the trial the module call adds alrust's routing and allocation to each kernel, so
small rows still lose where the raw kernel ties; that cost is not part of this round.

**Left for later** (not part of the owner's list for this round): PReLU, which the trial shows at 0.05x to 0.5x;
VICReg and Barlow Twins, whose cost is the `faer` matrix product; CTC; NLL.

**Follow-up after the first Ryzen run of `kernels_b2x.py` (2026-12-23).** On the reference machine most kernels were
already faster than PyTorch at the mid and large sizes, with two exceptions that were flaws, not limits:

- Tanh's gradient ran at 0.2x to 0.4x because alrust recomputed `tanh(x)` from the saved input. Tanh and Sigmoid now
  keep their output, as PyTorch does, and the gradient is `g * (1 - y * y)` and `g * (1 - y) * y`, in PyTorch's order.
  On the server the Tanh gradient went from 81 to 14 us at 256 x 256 (PyTorch 11 us).
- LayerNorm's gradient at 256 x 4096 ran at 0.28x: up to 64 tasks each kept 4096 partial sums for the weight and bias
  gradients, and one thread merged them. It now uses at most 16 tasks and merges in parallel blocks of columns, each
  value in task order, so the result does not depend on the thread count. On the server: 935 to 693 us (PyTorch 560 us).

Both were found and fixed before the gate, so their gate rows will measure the fixed kernels.

## R11. B2 backfill: the gate on the reference machine

Ryzen 7 5800X, Windows 10, PyTorch 2.14.1, 8 threads, AVX2, 2026-12-23, 88 minutes, `VERIFIED (reference machine)`.
`torch.compile` ran this time (306 of 306 shapes); two things were needed: the compiler from a Visual Studio developer
shell, and PyTorch's compile cache moved to a folder without spaces (`TORCHINDUCTOR_CACHE_DIR`), because PyTorch passes
the cache paths to `cl` without quotes and the Windows user folder has a space in its name.

**Result.** 130 `HERO`, 28 `ADOPT`, 24 `CANDIDATE_LOW_MARGIN`, 430 `DELEGATE` of 612 rows. Under the routing rule
(DECISIONS.md, "B2 backfill, routing") 152 rows go to Rust. Every row of GaussianNLL, 11 of DINO, 9 each of Dropout and
Quantile/Pinball, 7 of MultiMargin; most of the element-wise functions built on `exp` at about a million values, but
not at 16 million (bound by memory there) and not below 65536 values, where alrust's per-call cost decides.

**What did not pass, and why it most likely did not.**

- Small inputs (1 x 256 to 256 x 256) of almost every item: a call through alrust's module costs more than PyTorch's
  own (routing, argument checks, allocation, the `autograd.Function`). This round did not touch that cost.
- LayerNorm and BatchNorm: at best even with PyTorch (up to 1.0x) at the larger sizes; even is not a pass.
  Cross-entropy passed once (4096 x 4096, training, 1.70x), but InfoNCE calls the same kernel at that point and did not
  pass, so the point stays closed.
- PReLU, WeightNorm, SpectralNorm, Triplet, CosineEmbedding, NLL: 0.03x to 0.7x at the larger sizes. These kernels
  were not part of the optimization round.
- Training of 9 losses was not measured with Rust (DECISIONS.md, "One gap in the gate").

## R12. Batch B2: the gate on the reference machine

Ryzen 7 5800X, Windows 10, PyTorch 2.14.1, 8 threads, AVX2, 2026-12-23, 13 minutes, `VERIFIED (reference machine)`.
`torch.compile` ran for 72 of 72 shapes; every gradcheck and parity check passed. These kernels had no optimization
round before the gate (the owner chose to run it as they were).

**Result.** 57 `HERO`, 8 `ADOPT`, 5 `CANDIDATE_LOW_MARGIN`, 74 `DELEGATE` of 144 rows; under the routing rule
(DECISIONS.md, "Batch B2, routing") all 65 passing rows go to Rust. Sparsemax passed 23 of 24 rows (PyTorch has no
sparsemax, and the sort-based form in PyTorch is 3x to 26x slower at p50); RMSNorm with a weight 19 of 24 (PyTorch's CPU
version is several operations); GeGLU 12, SwiGLU 7, GLU 2, ReGLU 2.

**What did not pass, and why it most likely did not.**

- GLU and ReGLU, nearly everywhere: PyTorch's `F.glu` and `relu` are already one cheap pass, so alrust's per-call cost
  (routing, checks, allocation, the `autograd.Function`; about 0.1 ms in a training call) is not paid back. GeGLU and
  SwiGLU pass more often because GELU and SiLU cost more per value.
- Many large rows (4096 x 1024, 4096 x 4096) of the gated units: within 1.0x to 1.2x of `torch.compile`, which fuses the
  same operation; both are bound by memory there.
- Several rows were faster at p50 but failed on the p95 bound of a single run (Sparsemax 1 x 1024 inference at 7.4x p50,
  RMSNorm 4096 x 1024 inference at 1.2x p50 with a slow tail). The rule keeps them closed; a new attempt needs a new idea
  and new shapes, not the same rows again.
- The open points of the gated units are scattered, not one region: neighbouring rows differ by more than the kernels
  plausibly do, so part of the pattern is noise of one run (DECISIONS.md, "What this costs").

**Found while routing.** The modules decided "training" from the first tensor only; RMSNorm (or LayerNorm, GroupNorm,
BatchNorm) straight on the data then asked for the inference row although its backward pass runs. Fixed for B2 and the
backfill; the backfill table did not change.
