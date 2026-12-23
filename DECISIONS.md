# Module Decision Table (`alrust`)

All model families, including those not planned: [ROADMAP.md](ROADMAP.md). Failed work and retries:
[RESEARCH_LOG.md](RESEARCH_LOG.md).

Per Section 2 ("Where Rust Must Earn Its Place"), every module must justify Rust via at least one condition `(a)`–`(f)` and pass the `>= 1.3x` speedup gate against PyTorch CPU (eager + `torch.compile`) or be dropped / delegated to PyTorch.

The table below is the plan from before the first measurement, kept as it was. What differs from it: every gate uses the
project's own timer (`python/benchmarks/_common.py`), not `pytest-benchmark` or Criterion. Both exist for quick looks
(`python/benchmarks/micro.py`, `cargo bench -p alrust-core`). GCN, GAT and all of phase 3 were not built; their "Yes" is an
intention, not a result.

**Conditions:**
- **(a)** Variable-length / ragged sequences processed WITHOUT padding (packed layout)
- **(b)** Custom or fused cells/ops PyTorch lacks (minGRU, SRU, LRU, fused variants)
- **(c)** Low-latency single-sample (`B=1`) or small-batch CPU inference where PyTorch dispatcher overhead dominates
- **(d)** Torch-free deployment (pure-Rust inference, edge/WASM) with `safetensors` weights
- **(e)** Sparse / graph ops (CSR GCN/GAT, neighbor sampling) & data pipelines
- **(f)** Int8 / quantized CPU kernels

| Phase | Module | Use Rust? | Condition(s) | Expected Gain | How It Will Be Measured |
| :---: | :--- | :---: | :---: | :--- | :--- |
| 1 | **RNN (tanh) — packed variable-length & small-batch CPU** | **Yes (conditional on benchmark)** | (a), (c), (d) | `>= 1.3x` vs padded `nn.RNN` on ragged batches & `B=1` CPU latency (pre-projected `X @ W_ih^T` + zero-alloc time loop) | Criterion (`faer` vs `matrixmultiply`) + `pytest-benchmark` fwd/bwd/step vs `nn.RNN` eager & `torch.compile`, varying `B, T, H`, padded vs packed |
| 1 | **RNN (tanh) — large dense padded batches** | **Benchmark / Delegate if < 1.3x** | — | Likely `< 1.3x` vs MKL/oneDNN `nn.RNN`; delegate or document `VERIFIED-FAIL/SLOWER` | Same benchmark sweep on `B >= 32, T >= 64, H >= 256` |
| 1 | **Custom Activations (GELU / SiLU / Mish)** | **Test & Gate (likely delegate on large tensors)** | (b), (c), (d) | Potential `>= 1.3x` only on small-tensor `B=1` CPU latency or fused ops; likely slower on large tensors vs PyTorch vectorized AVX2 | `pytest-benchmark` vs PyTorch eager + `torch.compile` across tensor sizes `64` to `1M` elements; drop/log honestly if `< 1.3x` |
| 1 | **GNN Neighbor Sampling (CSR)** | **Yes** | (e) | PyTorch core has no native CSR multi-hop neighbor sampler; huge gain vs Python loops / padded masking | `pytest-benchmark` vs pure-Python/NumPy/PyTorch CSR reference across graphs `10k–1M` edges, fanouts `[10, 5]` |
| 2 | **Packed LSTM / GRU (variable-length, bidir, multi-layer)** | **Yes** | (a), (c), (d) | `>= 1.3x` on ragged sequences (no wasted FLOPs on padding) & small-batch CPU | Criterion + `pytest-benchmark` vs `pack_padded_sequence` + `nn.LSTM`/`nn.GRU` |
| 2 | **CSR GCN / GAT** | **Yes** | (e) | Avoids COO/dense materialization overhead; fused scatter-gather aggregation | `pytest-benchmark` vs `torch_sparse` / PyTorch `scatter_add` + `index_select` |
| 3 | **Custom Fused Cells (minGRU / SRU / LRU)** | **Yes** | (a), (b), (c), (d) | PyTorch lacks fused native kernels; avoids per-timestep Python/ATen dispatch overhead | `pytest-benchmark` vs PyTorch eager & `torch.compile` (including parallel scan / sequential fused) |
| 3 | **CPU Tiled Multi-Head Attention with Masking** | **Benchmark / Conditional** | (c), (d) | Only kept if `>= 1.3x` on small-batch/torch-free CPU vs PyTorch SDPA | `pytest-benchmark` vs `F.scaled_dot_product_attention` |
| 3 | **Int8 Quantized CPU Kernels + Safetensors Inference** | **Yes** | (d), (f) | Torch-free edge inference + int8 matmul speedup | Criterion + `pytest-benchmark` vs `torch.ao.quantization` / float32 |

## Phase 1 optimization decisions

| Decision | Reason |
| :--- | :--- |
| Own AVX2 RNN engine instead of linking MKL, oneDNN or AOCL-BLIS | The cost was packing `W_hh` and forking threads at every timestep, not the multiply itself. Packing once and one fork/join per sequence fixes both without a C dependency |
| Re-packing on each call instead of a weight cache for `backend="auto"` | Packing is a small share of a call, so a cache gained nothing and could go stale |
| SiLU (except very large inputs) and large exact GELU delegated to PyTorch | Measured slower or within noise on the Ryzen 5800X |
| Dense RNN kept in Rust up to `H=256`, PyTorch from about 362 | 1.72x at `B=64 H=256` on the Ryzen 5800X, 0.98x to 1.33x at `H=512`. The gain comes from better thread scaling; on one thread both engines are near peak FMA throughput |
| GPU: neighbor sampling adopted | 3.2x to 3.4x faster than PyTorch on the RTX 3060, samples identical to the CPU kernel |
| GPU: Mish not adopted | 0.41x to 1.01x. At 16M elements PyTorch uses 91 % of the memory bandwidth, so 1.3x is impossible; smaller sizes are not proven ([R1](RESEARCH_LOG.md#r1-mish-on-the-gpu)) |
| GPU: no RNN kernel | PyTorch already calls cuDNN |

## Phase 1 hardening: gap analysis and ideas

### Where the alternatives lose time

| Failure mode | PyTorch eager / `torch.compile` | Candle 0.11.1 | Burn 0.22.1 | PyG `pyg_lib` |
| :--- | :--- | :--- | :--- | :--- |
| Padding waste in ragged batches | Packed sequences exist, but must be built first (`pack_sequence` pads, then packs) | No packed sequences: pays for padding | No packed sequences: pays for padding | not applicable |
| Copies at the Python border | none inside PyTorch; NumPy round trips elsewhere | none (no Python used here) | none (no Python used here) | none |
| Call overhead on tiny inputs | 20 to 60 us per RNN call | measured, see BENCHMARKS.md | measured, see BENCHMARKS.md | `UNVERIFIED` |
| Thread contention with Rayon | OpenMP workers busy-wait up to 200 ms after each op (Intel/LLVM runtime) | own Rayon pool | own Rayon pool | `UNVERIFIED` |
| tanh RNN | yes | no (LSTM and GRU only), built from tensor ops for the comparison | yes | not applicable |
| Multi-hop sampling | no primitive | no | no | yes, C++; speed here `UNVERIFIED` |

Candle and Burn entries come from reading the sources of the versions named. DGL is not applicable: its last release
on PyPI (2.2.1, May 2024) supports PyTorch 2.1 to 2.3, and alrust needs 2.6. PyG has wheels for PyTorch 2.14; `bench_ideas.py`
measures it when `pyg_lib` is installed: on the reference machine alrust was 2.2x and 3.5x faster, 1.8x and 2.3x on one thread.

### Hypotheses

Each has a pass rule fixed before measuring. Local results are in BENCHMARKS.md.

| | Idea | Pass rule | Development server | Reference machine |
| :--- | :--- | :--- | :--- | :--- |
| H1 | **Jagged input.** Run concatenated sequences directly (`AlRustRNN.forward_jagged`), fusing packing, the RNN and unpacking | >= 1.3x over every PyTorch route, including a hand-written index pack | 1.5x to 8.7x, pass | 3.1x to 19.0x, pass |
| H2 | **Fused multi-hop sampling.** Sample, de-duplicate and relabel in one call (`sample_subgraph`) | >= 1.3x over PyTorch ops and over our own one-hop sampler + `torch.unique` | 4.0x to 7.2x, pass | 5.0x to 12.6x, pass |
| H3 | **Adaptive router.** Measure both libraries on this machine and route by size, mode and thread count (`alrust.router`) | Total time within 10% of always picking the faster one, and no worse than either library alone | Activations: 1.014 (built-in table 1.026, always Rust 1.338, always PyTorch 1.446), pass. 1 of 48 cases went to Rust although PyTorch was 5% faster | Inference and training: 1.041 (built-in table 1.046, always Rust 1.171, always PyTorch 1.492), pass. Calibrating gains little over the built-in table here, because that table was made on this machine |
| H4 | **CPU and GPU parity.** One `rng_seed` gives identical samples on both | Bit-identical results | Pass on 200 random graphs per run, kernel source executed as C++ | One-hop and multi-hop: pass on the RTX 3060 |
| H5 | **Busy-waiting explains the 8-thread slowdown** | The slowdown right after a PyTorch op mostly disappears with `KMP_BLOCKTIME=0` | `B=64 T=64 H=256`: 11.2 ms, 8.4 ms with spinning off, 7.9 ms alone, consistent | `B=64 T=64 H=256`, 8 threads: 3.54 ms, 1.97 ms with spinning off, 1.94 ms alone. Confirmed |

### Bugs found while testing the ideas

| Bug | Effect | Fix |
| :--- | :--- | :--- |
| Overlapping random streams in `sample_neighbors` with `rng_seed=0`, the default | Draw `k + 1` for seed `i` always equalled draw `k` for seed `i + 1`, so neighbouring seeds were correlated | Positions are hashed before use, on CPU and GPU. Samples for a given `rng_seed` differ from earlier builds. A statistical test guards it |
| A thread-count change made after the first local run | `B=16 T=32 H=128` went from 0.19 ms to 0.30 ms on 4 threads | Reverted |
| GELU (tanh) cutoff at 32,768 | Between 16,385 and 32,767 elements Rust was chosen but ran at about 0.7x | PyTorch uses several threads above 16,384; the cutoff and the calibration grid now follow that |
| "Every multi-step batch goes to Rust" | Dense `H=512` is only 1.06x to 1.33x, and 2 to 31 steps were never measured | Rule narrowed, then checked at 2, 4 and 8 steps: every case given to Rust was faster, but one is `BELOW GATE` (1.19x, training at `B=64 T=8 H=256`) |
| A type error only Windows shows | `mypy` failed on the reference machine and passed on Linux | The runner checks both platforms |
| `torch.compile` failed in the local benchmark | No compiled baseline for activations | PyTorch leaves its cache path unquoted, and that path contains the user name; the benchmark now uses a path without spaces |

## Phase 2: one-layer LSTM

**Outcome, 2026-12-19: `STATUS: FAILED / NOT ADOPTED`.** 26 of 30 target rows reached 1.3x on the reference
machine, and the rule required all of them. Multi-layer, bidirectional, dropout and GRU were not started.

| Target rows on the reference machine | Passed | Range |
| :--- | :--- | :--- |
| Variable length | 12 of 12 | 1.52x to 5.43x |
| Small batch, H=64 and 128 | 12 of 12 | 1.30x to 3.21x |
| Small batch, H=256 | 2 of 6 | 0.84x to 2.74x |

### Variable-length LSTM and GRU

Decided with the project owner on 2026-12-20: adopt the LSTM for variable-length input only, and put a
one-layer GRU through the same narrow gate. No multi-layer, bidirectional or dropout before both are decided.

**Outcome on the reference machine, 2026-12-20:**

| Model | Gate | Consequence |
| :--- | :--- | :--- |
| LSTM | `GATE NOT PASSED`, 31 of 32 (1.25x: 16 sequences of length 5 to 50, H=256, inference) | Not confirmed as tested. H above 128 went to PyTorch, following the owner's instruction for H=256 edge cases. All 22 rows up to H=128 passed (1.41x to 2.57x) |
| GRU | `GATE PASSED`, 32 of 32, 2.25x to 19.27x | Adopted as tested and exported as `alrust.AlRustGRU` |

The LSTM limit of 128 was set after seeing that data. It is the safer side of the rule, not a second gate pass.

| Decision | Reason |
| :--- | :--- |
| Adoption counts as confirmed only after a run on new lengths | The rule was chosen after seeing that those 12 rows passed |
| The rule asked for padding of 1.5x or more, not just "lengths differ" | PyTorch's dense LSTM is as fast as ours. With little padding there is nothing to save: on the development server, 32 sequences with 1.03x to 1.14x padding reached only 0.7x to 1.6x against the padded route at H=64 and H=256 |
| 1.7x above hidden size 128, at least 16 sequences | At H=256 the margin is smaller, and fewer sequences were never measured on the reference machine |
| One shared module for both models (`python/alrust/_gated.py`) | The same rule must mean the same thing for both |
| The benchmark takes its targets from the shipped rule and measures the other shapes with Rust forced | It never compares PyTorch with itself, and shapes that were taken out stay visible |
| The GRU keeps input and recurrent projections apart | Its reset gate scales `W_hn h + b_hn` before the input is added |

**Weakness of that rule:** it compared with PyTorch's padded route, but a `PackedSequence` outside the rule
runs in PyTorch's packed LSTM or GRU, the slow route. `VERIFIED (local)`: for LSTM batches with H=256, all sent to
PyTorch by it, that route is 2.2x to 21x slower than Rust; for one batch with hardly any padding it is 4.1x slower
(LSTM) and 5.5x slower (GRU). Users who could pad instead would lose less, but alrust cannot switch to padding
silently: the padded LSTM does not return the right final cell state.

### New rule for packed input

Approved by the project owner on 2026-12-20: judge a `PackedSequence` by what the fallback really runs, PyTorch's
packed route, and keep the comparison with padding in the tables.

**Outcome on the reference machine, 2026-12-20: `GATE PASSED` for both models**, 60 of 60 rows each (LSTM from 1.52x,
GRU from 1.76x). Both are adopted inside this rule. The LSTM is no general win over padding: with less than 5 % padding
only 5 of 30 rows reached 1.3x over a padded `nn.LSTM`, and 7 were slower than it.

| Decision | Reason |
| :--- | :--- |
| Any amount of padding, as long as the lengths differ | With equal lengths PyTorch's packed LSTM calls oneDNN's dense kernel (one `aten::mkldnn_rnn_layer`); one shorter sequence is enough to make it work step by step. Seen with PyTorch 2.16; 2.6 always works step by step, so there the rule is stricter than needed |
| The GRU follows the same rule, although PyTorch has no such shortcut for it | Equal lengths are the dense case, which no GRU gate has covered |
| At least 16 steps | On the development server, 5 to 9 steps with H=256 reached only 0.77x to 1.31x, and 2 to 4 steps 0.63x to 1.09x |
| At least 16 sequences, as before | Fewer were never in a gate. The benchmark reports 4 sequences for information |
| H=256 is back in the rule for the LSTM | Against the packed route it was 2.2x to 21x faster in all 10 rows on the reference machine |
| Rule, gate and lengths committed before the first trial run | 8 LSTM and 11 GRU rows missed on the development server. Nothing was changed after that |

**Open:** the information rows suggest that the GRU rule could also cover dense input, equal lengths, fewer than 16
sequences and fewer than 16 steps (1.9x to 13x on the shapes tried). That would need its own gate.

### Several layers, both directions, dropout

Approved by the project owner on 2026-12-20. **Outcome on the reference machine the same day: `GATE PASSED` for both
models**, 50 of 50 rows each (LSTM from 1.41x, GRU from 1.52x).

| Decision | Reason |
| :--- | :--- |
| One layer and direction at a time, with the kernels that already passed | Each has its own tests and gate; a fused version would have to earn its place |
| Reversing and joining in Rust, not with PyTorch operations | PyTorch's parallel operations leave their threads spinning, and alrust would pay for that between layers |
| Dropout with PyTorch's own function | Same seed, same masks: results match `nn.LSTM` and `nn.GRU` in training too. The cost: it is a PyTorch operation between two layers |
| Directions run one after the other | Each already uses all threads |
| Same routing rule for every number of layers | Every layer sees the same batch; only its input width changes |
| `proj_size` is still rejected | Changes the recurrence; no kernel for it |

### Dense LSTM inference on few sequences

Follows experiment H6 in [RESEARCH_LOG.md](RESEARCH_LOG.md#r2-dense-lstm).

| Gate on the reference machine | Result | Consequence |
| :--- | :--- | :--- |
| First, H up to 512 | `GATE NOT PASSED`, 33 of 36 (1.12x to 1.28x with H=384 and 512 and 3 or 4 sequences) | Not adopted as tested |
| Second, H up to 256, new shapes | `GATE PASSED`, 41 of 41 (from 1.31x, median 2.0x) | Adopted inside this rule |


| Decision | Reason |
| :--- | :--- |
| Threads share each step instead of sequences | One sequence used one core, and its weights did not fit into that core's cache |
| Hidden size up to 256 | With 8 threads, each one's weights then take at most 256 KB and fit into a 512 KB L2 cache. At 384 they take 576 KB. Chosen after the first gate, so it needs the second |
| One more thread per half a million multiply-adds | In the experiment, 4 threads with that much work each were 2.7x faster than one. The first version asked for more and left some calls on one thread |
| Up to 8 threads, at least 16 hidden units each | More threads were not measured; fewer units would share cache lines |
| One such call at a time in the process, others take the old path | Threads that wait for each other may deadlock if two calls hold each other's workers |
| Waiting threads give up their core after a while, and stop if another one panics | No endless waiting on a busy machine |
| Inference only, LSTM only | The backward pass and the GRU need their own kernels and gates |

### Results behind the earlier rule

Development server, PyTorch limited to AVX2: LSTM 26 of 32 rows, GRU 30 of 32. `UNVERIFIED (server)`; two cores,
noisy, and it also predicted worse results than the reference machine in the first LSTM gate.

### First LSTM gate

| Decision | Reason |
| :--- | :--- |
| Gate rule fixed before measuring: every target row at least 1.3x, against the best of packed, padded and compiled PyTorch | A rule written afterwards could be bent to fit. The padded route counts because PyTorch runs dense LSTMs through oneDNN, far faster than packed ones |
| Nothing beyond one unidirectional layer, and no export from `alrust`, until the gate is decided | Stop gate requested for this phase |
| `AlRustLSTM` derives from `nn.LSTM` | Same parameters, checks, `state_dict` and initialization without copying code; anything the kernel does not cover runs in PyTorch |
| Weights are packed only above 128 tokens | For short inputs, rearranging 8 `H * H` weights costs more than it saves |
| Each thread projects its own sequences in windows of 48 tokens | The gates stay in the L2 cache until the recurrence uses them |
| Weight gradients are split by rows, not tokens | Splitting by tokens needs a private copy of both gradients per thread, which then has to be added up |

Development server (2 cores), PyTorch limited to AVX2 like the reference CPU: 20 of 30 target rows reached
1.3x. `UNVERIFIED (server)`, noisy, and not a claim about the reference machine. The misses were dense
sequences of 32 steps with `H >= 128` and some training rows. With AVX-512 enabled for PyTorch, which
alrust does not use, 13 of 30 did, so the result does not carry over to AVX-512 machines.

### Bugs found in this round

| Bug | Effect | Fix |
| :--- | :--- | :--- |
| The source package left out `crates/alrust-gpu` | Building from it failed at once | Included; `scripts/check_wheel.py` builds the wheel from the source package |
| The wheel contained no license, and `LICENSE-APACHE` was a short notice instead of the license | Not publishable | Full text, both files in both packages |
| Rust 1.85 was claimed for every build | The `gpu` feature needs 1.88; the check on the reference machine failed | 1.85 for the CPU build, 1.88 with `gpu`; CI tests both |
| README: "`set_torch_spin_ms` changes PyTorch for the whole process" | Wrong: it applies to the calling thread | Text corrected, `torch_spin` restores the old value |
| README: advice to use 0, then 1 ms, without local numbers | On the reference machine 1 ms removes only part of the slowdown, and 0 makes small PyTorch ops 3.4x slower | README lists both effects and no longer recommends one value |
| Fewer GPU waits in multi-hop sampling were expected to make it faster | No measurable change on the RTX 3060 (2.2 ms and 5.1 ms, before 2.2 ms and 4.8 ms) | Kept, but not counted as an improvement |

## Batch B1: layers with an element-wise time loop

Fixed on 2026-12-22, before any gate measurement. Seven layers PyTorch does not have: `MinGRU`, `MinLSTM`, `QRNN`
(fo-pooling, window 2), `RGLRU` (the recurrence of Griffin and Hawk), `LRU`, `IndRNN` and `SRU`. Their gates come from one
matrix product in PyTorch; only the time loop runs in Rust (`alrust.scan`). Condition **(b)**: PyTorch has no kernel for
these loops, so the alternative is a loop of PyTorch operations, one or more calls per step.

**What Rust must beat.** For every row, the fastest of:

1. the same layer with its PyTorch loop (`alrust.router.use_rust_scan` forced to `False`), eager;
2. that loop compiled with `torch.compile` (default mode, one compilation per shape), for dense input with at most 128
   steps. Longer loops are unrolled by the compiler, which took 10 to 25 seconds per shape at 16 and 128 steps on the
   server; 512 steps were not attempted.

The log-space parallel scan of Feng et al. (2024) was considered and **dropped as a baseline**: on the server it was 5 to 37
times slower than the plain loop (RESEARCH_LOG.md, R6).

**Rows.** For every layer, input size = hidden size `H`:

- dense: steps `T` in {16, 128, 512} x sequences `B` in {1, 8, 64} x `H` in {64, 256};
- packed: `T` in {16, 128, 512} x `B` in {8, 64} x `H` in {64, 256}, lengths drawn uniformly from `T/4` to `T` (seed 0),
  the longest equal to `T`;
- each in two modes: inference (`torch.no_grad`) and training (forward and backward of `y.sum() + h_n.sum()`).

60 rows per layer, 420 in all, `float32`, both libraries with `torch.get_num_threads()` threads, timed with
`python/benchmarks/_common.py`.

**Pass mark.** A row passes at 1.30x or more. A layer is `VERIFIED-PASS` on the reference machine only if **all 60 rows
pass**; the shipped rule is then "`float32` on CPUs where PyTorch reports AVX2, every shape"
(`router.SCAN_CAPABILITIES`). One miss and the layer is not adopted as it is: a narrower rule may follow, but only with a
second run on new shapes, as for the dense LSTM. `float64` and other CPUs run the PyTorch loop until measured.

*The decision now uses the tiered gate below (amended 2026-12-22, before the gate run). This pass mark is still reported beside it.*

**Not built in B1** (reasons in AUDIT_MATRIX.md): Jordan RNN, peephole LSTM, CIFG, LayerNorm LSTM, MGU, xLSTM, RWKV,
RetNet, TCN, WaveNet. A projection LSTM (`proj_size`) no longer raises an error: it runs in PyTorch.

## Batch B1, tiered gate

Amended on 2026-12-22, **after** a server trial of all 420 rows (information only, RESEARCH_LOG.md R6) and **before** the gate
run on the reference machine. The project owner set the new policy; it applies to B1 and to every later decision. Decisions made
for 0.1.0 keep their 1.30x rule, and their numbers stay as measured.

**Why this is written down.** The trial informed the change: of its 25 rows below 1.30x, 15 are at 1.15x or above. The rows
and shapes above are unchanged, and the method below is fixed now, before the run that decides.

**Timing.** Each contender (alrust, the PyTorch loop, and for dense input up to 128 steps the compiled loop) is timed in
50 runs, interleaved in 5 rounds of 10; a run repeats the call until it lasts at least 2 ms. For p50 and for p95 the baseline
is the fastest PyTorch contender at that percentile. s = min(p50 speedup, p95 speedup).

**Significance.** One-sided bootstrap, 2000 resamples of each contender's 50 runs, seed fixed per row: the win is significant
when the 5th percentile of both the p50 and the p95 speedup is above 1.00.

**Correctness.** Before timing, the gate script runs `torch.autograd.gradcheck` in `float64` through Rust (dense and packed)
and compares Rust with the PyTorch loop in `float32` (output and all gradients, relative difference at most 1e-4). If either
fails, every row of that layer is `DELEGATE`.

**Tiers, per row:**

| Tier | Condition | Meaning |
| :--- | :--- | :--- |
| `HERO` | s >= 1.30, significant | May be adopted, and may be shown in BENCHMARKS.md, README.md and the paper |
| `ADOPT` | 1.15 <= s < 1.30, significant | May be adopted. Not a headline number |
| `CANDIDATE_LOW_MARGIN` | 1.02 <= s < 1.15, significant | Not adopted. `UNVERIFIED`, to be checked again on the target machine (AVX2 Ryzen, or GPU) |
| `DELEGATE` | s < 1.02, or not significant, or a failed check | PyTorch |

The end-to-end alternative of the hero tier (1.05x on a whole training step) has no benchmark yet; no B1 row uses it.

**What the run decides, and what it does not.** The gate run reports tiers per row and, beside them, the original rule (1.30x on
p50 in all 60 rows). It does not change routing: `router.SCAN_CAPABILITIES` stays empty until the owner chooses, from the
pasted summary, which rows Rust takes. That routing rule is then written here before it ships. Rust may only take rows that
are `HERO` or `ADOPT`; a rule drawn by shape must leave out every `CANDIDATE_LOW_MARGIN` and `DELEGATE` row inside its range.

## Batch B1, routing

Written on 2026-12-22 after the tiered gate ran on the reference machine (Ryzen 7 5800X, Windows 10, PyTorch 2.14.1, 8
threads, AVX2; BENCHMARKS.md, "B1") and before the routing shipped. Rust may only take `HERO` or `ADOPT` rows, and a rule
drawn by shape must leave out every `CANDIDATE_LOW_MARGIN` and `DELEGATE` row in its range.

**Gate validity.** Gate run on the reference machine, CPU capability AVX2, gradcheck (dense and packed) and the Rust
against PyTorch check passed for all 7 layers. One part of the method did not run: `torch.compile` needs a C++ compiler
and none was installed (`InvalidCxxCompiler: Compiler: cl is not found`). The 168 dense rows with at most 128 steps, for
which the rule asked for the compiled loop as a second baseline, were compared with the plain loop only. Those rows are
not counted as passed.

**Result.** 416 `HERO`, 3 `ADOPT`, 0 `CANDIDATE_LOW_MARGIN`, 1 `DELEGATE`. The `DELEGATE` row is MinLSTM, packed `T=16,
B=8, H=64`, inference: 2.58x on p50 (lower bound 2.54), 2.50x on p95 but not significant (lower bound 0.70), because one
of its 50 Rust runs took 1.13 ms against about 0.20 ms. It is treated as the tier says.

**Rule** (`router.use_rust_scan`). Rust if all of these hold, PyTorch otherwise:

1. The CPU capability is AVX2 (`SCAN_CAPABILITIES = {"AVX2"}`). AVX-512 and other CPUs were not gated.
2. `float32`. `float64` was not gated.
3. The kind is one of the gated layers: MinGRU, MinLSTM, QRNN, RG-LRU, LRU (`complex_scan`), IndRNN, SRU.
   `alrust.scan.linear_scan` on its own was not gated and stays in PyTorch.
4. Hidden size at most 256 and at most 64 sequences: the measured range, as for the LSTM rules.
5. Dense input needs at least 256 steps. 128 steps and fewer lack the `torch.compile` comparison; 512 passed; 256 is
   halfway between them in log scale, the convention of `router.to_ranges`. Packed input has no step limit.
6. MinLSTM: packed inference with fewer than 45 steps, fewer than 23 sequences and hidden size below 128 stays in
   PyTorch. That region holds the `DELEGATE` row and ends halfway (log scale) to its passing neighbours: `T=128`,
   `B=64` and `H=256`.

**Rows.** Of the 420 gate rows, 251 go to Rust (250 `HERO`, 1 `ADOPT`: QRNN packed `T=16, B=64, H=256` inference) and
169 stay in PyTorch (166 `HERO` and 2 `ADOPT` among the dense rows with at most 128 steps, and the `DELEGATE` row). No
`CANDIDATE_LOW_MARGIN` or `DELEGATE` row goes to Rust; `test_cells.py::test_default_rule` and `test_layers_follow_the_rule`
check the boundaries.

**How this can change, and only with a new measurement written down first.**

- Dense input below 256 steps: run the gate's dense rows with at most 128 steps on a machine where `torch.compile` works
  (Visual Studio Build Tools with the C++ workload on Windows), under the same tiered rule.
- The MinLSTM region: a re-run of that row and its neighbours, new shapes, under the same rule.
- Thread counts other than 8, AVX-512, `float64`: not measured.

## Batch B2: activations, norms and losses (section 2.13)

Written on 2026-12-22, before any timing of the B2 kernels (the headroom probe below measures only PyTorch).

**What is built.** Of the 61 items of section 2.13, 3 were `COMPLETE` (GELU, SiLU, Mish) and stay as they are. A headroom
probe (`python/benchmarks/probe_b2_headroom.py`) estimates, for each candidate, how far the best PyTorch version (eager or
`torch.compile`) is above a floor that no kernel called from Python can beat: allocating and writing the outputs once,
reading the inputs once, and alrust's own call cost. The floor is an estimate (on the server it was off by up to about
30 %, in both directions; it counts memory traffic but not arithmetic, so it overstates the headroom of operations with
`exp` or `sqrt`), so the probe chooses what to build; it is not a gate. Built: one fused kernel for the gated linear
units (GLU, SwiGLU, GeGLU, ReGLU; activation on the second half, as `F.glu`); Sparsemax, which PyTorch does not have
(headroom 10x to 351x over the sort-based form); and RMSNorm, whose CPU version in PyTorch is several separate
operations (eager 2.7x slower than `torch.compile` at 4096 x 4096; headroom 1.2x to 3.2x even over the compiled form).
Cross-entropy showed the largest headroom over `torch.compile` of the rest (3.8x to 4.8x at 4096 rows x 1024 classes,
none at 1 row) and is the strongest candidate not built in B2, left for a later batch to keep B2 to the agreed size.
LayerNorm, GroupNorm, softmax and log-softmax have native one-pass kernels; LayerNorm, for instance, is within 1.05x of
the floor at the smallest shape and `torch.compile` does not beat its eager kernel. Everything else in 2.13 is delegated
to PyTorch with its reason in AUDIT_MATRIX.md and the probe's numbers in BENCHMARKS.md.

**Gate rule** (`python/benchmarks/bench_b2.py`), fixed now:

1. Operations: GLU, SwiGLU, GeGLU (exact GELU), ReGLU, Sparsemax, RMSNorm (with a weight); `float32`. The tanh form of
   GeGLU shares the kernel but is not gated, so it stays in PyTorch; so does RMSNorm without a weight.
2. Rows: for the gated linear units and RMSNorm, rows in {1, 16, 256, 4096} x (output) width in {256, 1024, 4096}; for
   Sparsemax, rows in {1, 64, 1024, 8192} x width in {16, 128, 1024}. Inference (`torch.no_grad`) and training (forward
   and backward; the RMSNorm weight is a learnable parameter): 24 rows per operation, 144 in all.
3. Baseline: the faster of PyTorch eager (`F.glu`, `a * act(b)` with `torch.chunk`, the sort-based sparsemax, or
   `F.rms_norm`) and `torch.compile` of it, for every row, separately at p50 and p95. A row whose `torch.compile` failed is `INCOMPLETE`
   and is not a pass. (B1 lost 168 rows to a missing compiler; this makes the rule say so in advance.)
4. Tiers and method as in "Batch B1, tiered gate": 50 runs per contender, s = min(p50, p95 speedup), one-sided bootstrap
   significance, `HERO` / `ADOPT` / `CANDIDATE_LOW_MARGIN` / `DELEGATE`. Before timing: `gradcheck` in `float64` through
   Rust, and Rust against PyTorch in `float32` (output and gradient, relative difference at most 1e-4). A failed check
   makes every row of that operation `DELEGATE`.
5. Routing: `router.B2_CAPABILITIES` stays empty, and every B2 operation runs PyTorch, until the gate has run on the
   reference machine. The routing rule is then written here before it ships; Rust may only take `HERO` or `ADOPT` rows.

## B2 backfill, build rule (fixed 2026-12-22, before the probe first ran)

The owner's enforcement rules of 2026-12-22 make every item of section 2.13 a deliverable: a callable
API, a stub and a parity test for each, and a kernel of alrust's own wherever there is room for one.
Whether there is room is decided by `python/benchmarks/probe_b2_backfill.py`, on six shapes per
item (rows 1, 256 and 4096; width 256 and 4096), in inference and training:

* `BUILD`: headroom (best of PyTorch eager and `torch.compile`, over the floor) of 1.30 or more on
  at least two shapes of one mode. The floor is optimistic (no kernel reaches it), so a smaller
  headroom would need a kernel within 12 % of the floor to reach the 1.15x of `ADOPT`.
* `DELEGATE (proof)`: headroom below 1.15 on every shape in both modes. No kernel can be 1.15x
  faster than PyTorch there, so the item runs PyTorch's operation behind alrust's API.
* `BELOW BUILD RULE`: anything else. No kernel; the shapes with some headroom are listed in
  BENCHMARKS.md, and the item counts as `DELEGATE` only once the probe on the Ryzen agrees.

The tiered gate (HERO 1.30x, ADOPT 1.15x, CANDIDATE_LOW_MARGIN 1.02x, DELEGATE below) then
decides, on the Ryzen, whether a kernel that was built is used. The same thresholds hold for GPU
kernels; GPU timings come from the RTX 3060 only.

Outcome (probe on the development server, eager baseline only, BENCHMARKS.md "B2 backfill
headroom"): all 51 probed items are `BUILD`; none is `DELEGATE (proof)`. The floor leaves out
arithmetic, so for items heavy in `exp` or `log` the room shown is larger than any kernel can use;
the rule errs towards building, never towards delegating. A kernel was written for every item,
which the owner's rule 2 also asks for before any item is called `DELEGATE`.

## B2 backfill, gate (fixed 2026-12-22, before any timing of the kernels)

Every item of the backfill has a Rust kernel (see the outcome of the build rule above). Whether a kernel is used is decided by
`python/benchmarks/bench_b2x.py` on the reference machine (Ryzen 7 5800X, AVX2), with the rule of
its docstring:

1. All items of its `OPS`, `float32`; 12 rows per item: rows {1, 256, 4096} x width {256, 4096},
   inference and training.
2. Baseline: the faster of PyTorch's own operation (eager) and `torch.compile` of it. A row whose
   compile failed is `INCOMPLETE`, which is not a pass.
3. Tiered gate as in "Batch B1, tiered gate": 50 runs, s = min(p50, p95 speedup), one-sided
   bootstrap significance; a failed gradcheck or parity check makes the whole item `DELEGATE`.
   Dropout, DropPath and stochastic depth are checked statistically (their masks differ from
   PyTorch's by design).
4. Routing: `router.B2X_CAPABILITIES` stays empty until the gate has run; then a shape rule per
   item is written here before it ships, from `HERO` and `ADOPT` rows only.

GPU: no CUDA kernel is written for a backfill item before `probe_b2x_gpu.py` has run on the
RTX 3060 and shown room under the build rule. The server that writes the code has no GPU.

## B2 backfill, routing

Written on 2026-12-23 after the gate ran on the reference machine (Ryzen 7 5800X, Windows 10, PyTorch 2.14.1, 8
threads, AVX2; BENCHMARKS.md, "B2 backfill") and before the routing shipped. As for B1: Rust may only take `HERO` or
`ADOPT` rows, and a rule drawn by shape must leave out every `CANDIDATE_LOW_MARGIN` and `DELEGATE` row in its range.

**Gate validity.** Full run: all 51 items, 612 rows, `torch.compile` baseline compiled for 306 of 306 shapes (the
compiler was found this time: Visual Studio Build Tools from a developer shell, with PyTorch's cache moved to a folder
without spaces), every gradcheck and parity check passed. Result: 130 `HERO`, 28 `ADOPT`, 24 `CANDIDATE_LOW_MARGIN`,
430 `DELEGATE`, 0 `INCOMPLETE`.

**One gap in the gate.** For 9 losses (KL, BCE, BCE with logits, sigmoid focal, Dice/IoU/Tversky, margin ranking, hinge
embedding, multi-label soft margin, Poisson NLL) the gate's training rows gave the target a gradient too. alrust's
kernels give no gradient for those targets, so these 54 rows ran PyTorch on both sides and say nothing about the Rust
kernels. In ordinary training the target has no gradient; that case was not measured, so it stays in PyTorch.

**Rule** (`router.use_rust_b2`, table `python/alrust/_b2x_routes.py`, written by `python/benchmarks/b2x_routes.py`
from `reports/b2x_gate.json`). Rust if all of these hold, PyTorch otherwise:

1. The CPU capability is AVX2 (`B2X_CAPABILITIES = {"AVX2"}`). Other CPUs were not gated.
2. `float32`. `float64` was not gated.
3. The router's own arguments, as the modules pass them, fall in an open cell. The script ran every gate row once and
   recorded those arguments (operation, rows, width, training), which are not always the gate's rows x width:
   element-wise operations pass `(1, number of values)`, BatchNorm `(channels, values per channel)`, and so on. A
   measured point is open only if every gate row that maps to it is `HERO` or `ADOPT` (two gate rows can map to one
   point: 256 x 4096 and 4096 x 256 have the same number of values, and InfoNCE calls the cross-entropy kernel).
4. A request belongs to the measured point whose cell holds it: per axis, cells end halfway (log scale) between
   measured values, as `router.to_ranges` does, and nothing outside the smallest and largest measured value is
   open.

**Rows.** Of the 612 gate rows, 152 go to Rust (125 `HERO`, 27 `ADOPT`); no `CANDIDATE_LOW_MARGIN` or `DELEGATE` row
does. 6 passing rows stay in PyTorch because they share a point with a row that did not pass (for example
cross-entropy at 4096 x 4096 in training, which shares its point with InfoNCE). 124 of 485 points are open.
`test_b2_backfill.py::test_routing_follows_the_gate` checks the table, the cells and the CPU and dtype limits; the
script was checked against the gate file: no row that failed maps to an open point.

**How this can change, and only with a new measurement written down first.**

- Training of the 9 losses above with a target that has no gradient: gate rows with that setting, same tiers.
- Other shapes, thread counts, AVX-512, `float64`: not measured.
- A kernel that changes after this gate must pass the gate again before its rows stay open.

## Batch B2, routing

Written on 2026-12-23 after the B2 gate ran on the reference machine (Ryzen 7 5800X, Windows 10, PyTorch 2.14.1, 8
threads, AVX2; BENCHMARKS.md, "B2") and before the routing shipped. Same principle and same rule as "B2 backfill,
routing": Rust may only take `HERO` or `ADOPT` rows.

**Gate validity.** Full run: all 6 operations, 144 rows, `torch.compile` baseline compiled for 72 of 72 shapes, every
gradcheck and parity check passed (largest relative difference 3.7e-7). Result: 57 `HERO`, 8 `ADOPT`, 5
`CANDIDATE_LOW_MARGIN`, 74 `DELEGATE`, 0 `INCOMPLETE`. No gate row timed PyTorch on both sides: every row reaches the
router with the gate's own rows and (output) width.

**Rule** (`router.use_rust_b2`, table `python/alrust/_b2_routes.py`, written by `python/benchmarks/b2_routes.py` from
`reports/b2_gate.json`). Rust if all of these hold, PyTorch otherwise:

1. The CPU capability is AVX2 (`B2_CAPABILITIES = {"AVX2"}`). Other CPUs were not gated.
2. `float32`. `float64` was not gated.
3. The operation was gated: GLU, SwiGLU, GeGLU with exact GELU, ReGLU, Sparsemax, RMSNorm with a weight. GeGLU with the
   tanh GELU (`geglu_tanh`) and RMSNorm without a weight (`rms_norm_plain`, a router kind of its own from this change)
   are in no table, so they run PyTorch.
4. The request falls in an open cell, exactly as in "B2 backfill, routing", rules 3 and 4: a measured point is open
   only if its gate row is `HERO` or `ADOPT`, cells end halfway (log scale) between measured values, and nothing
   outside the smallest and largest measured value is open.

**Rows.** 65 of the 144 gate rows go to Rust (57 `HERO`, 8 `ADOPT`); no `CANDIDATE_LOW_MARGIN` or `DELEGATE` row does.
By operation: Sparsemax 23 of 24, RMSNorm 19, GeGLU 12, SwiGLU 7, GLU 2, ReGLU 2. `test_b2.py::test_routing_follows_the_gate`
checks the table, the cells and the CPU and dtype limits.

**What this costs, said before it ships.** The open points of the gated linear units are scattered rather than one
region (GLU inference opens 256 x 4096 but not 4096 x 4096; ReGLU inference opens 256 x 256 but its neighbour 256 x 1024
ran at 0.61x), so they follow one run's noise as well as the kernels' speed, and a request near an open point is
trusted on that point's row alone. The rule is kept as written because it was fixed before the measurement. It also
closes rows that are probably faster: Sparsemax 1 x 1024 inference ran 7.4x at p50 but is `DELEGATE` on its p95 bound
(0.81), and SwiGLU 4096 x 256 ran 1.64x at p50 but is `DELEGATE` on its p95 bound (0.93). Under the research log's
rule these can open only with a new idea and new shapes, not by running the same rows again.

**Training calls.** From this change the modules count a call as training when any of their tensors needs a gradient,
not only the first: RMSNorm, LayerNorm, GroupNorm or BatchNorm straight on the data (the input needs no gradient, the
weight does), PReLU, and the losses with a second input. Before, such a call used the inference row although its
backward pass runs. This applies to the B2 backfill table too; regenerating `_b2x_routes.py` from its gate file after
the change gave the same table, byte for byte.

**How this can change, and only with a new measurement written down first.**

- Other shapes, thread counts, AVX-512, `float64`, GeGLU with tanh, RMSNorm without a weight: not measured.
- A kernel that changes after this gate must pass the gate again before its rows stay open.
