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
