# `alrust` Benchmarks & Gate Log

**Tags used here**

| Tag | Meaning |
| :--- | :--- |
| `VERIFIED (local)` | Produced by the command shown, on the machine shown, by the script that wrote the section |
| `UNVERIFIED (server)` | Measured on a 2-core cloud server during development. Not a claim about your machine |
| `VERIFIED-PASS` | At least 1.30x faster than the fastest alternative that ran |
| `VERIFIED-FAIL/SLOWER` | Below 1.30x. Losses stay in the table |
| `BELOW GATE` | Missed 1.30x, even if faster than PyTorch. Never counted as a pass |
| `STATUS: FAILED / NOT ADOPTED` | Built and measured, not used by the library |

Regenerate everything with `python scripts/run_phase1.py --competitors`.

## Reference machine

- **CPU:** AMD Ryzen 7 5800X (8 cores / 16 threads), Windows 10 Pro `10.0.19045`
- **GPU:** NVIDIA GeForce RTX 3060 (12 GB), driver `560.94`, CUDA `12.6`
- **Rust:** `1.100.1`, release profile with `lto = "thin"`
- **Python:** `3.12.10`, PyTorch `2.14.1+cu126`, NumPy `2.5.5`

## Wins, losses and decisions

| Part | Reference machine, `VERIFIED (local)` unless noted | Decision |
| :--- | :--- | :--- |
| RNN, 32 or more steps, H up to 256 (dense and ragged) | 1.47x to 25x | Rust |
| RNN, 32 steps, H=512, dense | 0.98x to 1.33x | PyTorch |
| RNN, one step, inference, small (`B * H * H` up to 131,072) | 1.4x to 2.2x | Rust |
| RNN, one step, otherwise | 0.20x to 0.99x, and 1.48x for `B=1 H=512` inference | PyTorch |
| RNN, 2 to 8 steps, H up to 256 | 1.17x to 3.17x where Rust is used, with misses at H=256: see [gate exceptions](#gate-exceptions) | Rust from 6 steps, or from 2 for small inference; otherwise PyTorch |
| RNN, variable length, no padding (`forward_jagged`) | 3.0x to 19.0x | Rust |
| SiLU | 1.8x at 16k and 1.6x to 2.6x at 1M; 64k and 256k passed in some runs and failed in others | Rust only around 16k and from 524k |
| GELU (exact) | 2.5x to 6.0x up to 4k; 0.66x to 1.46x above, changing between runs | Rust below 8k |
| GELU (tanh) | 1.9x to 4.1x, but 0.7x at 64 and 0.9x to 1.1x at 64k | Rust from 2k to 16k and from 131k |
| Mish | 3.8x to 13.2x from 4k, 0.65x to 0.8x at 64 | Rust from 512 |
| Activations, forward + backward | 1M: SiLU 1.4x to 1.8x, GELU (tanh) 2.2x to 3.0x, Mish 6.5x to 8.3x. 4k: 0.56x to 1.40x. SiLU drops below 1.3x when calls alternate with PyTorch, but was never slower | Rust for large tensors only; exact GELU always PyTorch |
| LSTM, one layer, packed, against PyTorch's packed route | 1.52x to 65x over three runs, 60 of 60 rows each time | `GATE PASSED`: Rust, inside the [rule](#lstm-and-gru-for-packed-input) |
| LSTM, one layer, packed, against padding | 0.68x to 5.7x. With less than 5 % padding only 5 of 30 rows reach 1.3x, and in 5 to 7 padding is faster than alrust | For information: with little padding, try a padded `nn.LSTM` |
| LSTM, one layer, dense | Small batches 0.84x to 3.21x (14 of 18 rows), large ones 1.12x to 1.28x | `STATUS: FAILED / NOT ADOPTED`: PyTorch |
| LSTM, dense, inference on 1 to 4 sequences | 1.31x to 2.97x, median 2.0x, 41 of 41 rows. An earlier gate with H up to 512 was `NOT PASSED` (33 of 36) | `GATE PASSED`: Rust for H=64 to 256, inside the [rule](#dense-lstm-input-inference-on-1-to-4-sequences) |
| GRU, one layer, packed | 1.74x to 76x against PyTorch's packed route, 1.54x to 81x against padding, 60 of 60 rows each | `GATE PASSED`: Rust, inside the [rule](#lstm-and-gru-for-packed-input) |
| LSTM, packed, several layers, both directions, dropout | 1.40x to 17x, 50 of 50 rows. Against padding 0.59x to 4.8x | `GATE PASSED`: Rust, [same rule](#several-layers-both-directions-dropout) |
| GRU, packed, the same | 1.52x to 24x, 50 of 50 rows. Against padding 1.61x to 27x | `GATE PASSED`: Rust, [same rule](#several-layers-both-directions-dropout) |
| Neighbor sampling, CPU | 11.9x to 15x | Rust |
| Neighbor sampling, GPU | 2.9x to 3.3x | Rust / CUDA |
| Multi-hop sampling, CPU | 6.5x to 12.6x over PyTorch ops. Over PyG's `pyg_lib` 0.9.0, in four runs: 2.1x to 2.5x (100k nodes), 3.1x to 4.2x (1M nodes); with one alrust thread 1.7x to 2.1x and 2.3x to 2.5x | Rust |
| Multi-hop sampling, GPU | 1.6x to 2.7x. With 512 seeds, the CPU kernel plus the copy is about as fast (1.9 to 2.3 ms against 2.0 to 2.2 ms) | Rust / CUDA |
| Mish, GPU | 0.41x to 0.99x: PyTorch's kernel is already limited by memory bandwidth, and for small inputs by launch overhead | `STATUS: FAILED / NOT ADOPTED` |
| RNN, GPU | not written | `FALLBACK TO PYTORCH GPU` (cuDNN) |

### Gate exceptions

Cases that Rust handles although they missed the 1.30x gate in at least one run. They are faster than PyTorch, but
they are not gate passes.

| Case | Measured | Status | Why Rust still runs it |
| :--- | :--- | :--- | :--- |
| Dense tanh RNN, training, `B=64 T=8 H=256` | 1.15x to 1.22x in six runs, `VERIFIED (local)` | `BELOW GATE` | The rule covers all batch sizes from 6 steps on, and PyTorch would be slower here too |
| Dense tanh RNN, training, `B=8 T=8 H=256` | 1.22x to 1.33x in six runs, `VERIFIED (local)` | `BELOW GATE` | Same |
| Dense tanh RNN, inference, `B=8 T=8 H=256` | 1.23x to 1.43x in six runs, `VERIFIED (local)` | `BELOW GATE` | Same |

### Memory, compared with PyTorch

Extra peak memory of one call, from [Memory](#memory). Below 1.00x is a win.

| Part | alrust / PyTorch | |
| :--- | :--- | :--- |
| Tanh RNN, training, dense | 1.51x | Loss |
| Tanh RNN, training, variable length | 1.30x (1.25x to 1.36x in earlier runs) | Loss |
| LSTM, training, variable length | 0.70x (H=128), 0.69x (H=256) | Win |
| GRU, training, variable length | 0.78x (H=128), 0.71x (H=256) | Win |
| The same with 2 layers and both directions, H=128 | 0.77x (LSTM), 0.78x (GRU) | Win |
| Multi-hop sampling, CPU | 0.77x | Win |
| Multi-hop sampling, GPU (VRAM) | 1.09x | Loss |

---

## LSTM and GRU for packed input

**Status, 2026-12-20: `GATE PASSED` for both models**, 60 of 60 rows each, with the rule, gate and lengths fixed
before any run on the reference machine.

| Reference machine, `VERIFIED (local)` | Against the packed route (gate) | Against padding (information) |
| :--- | :--- | :--- |
| LSTM, less than 5 % padding, 30 rows | 1.52x to 24x | 0.68x to 2.5x; 5 rows reach 1.3x, 7 are below 1x |
| LSTM, 43 % padding and more, 30 rows | 1.61x to 53x | 1.35x to 5.4x |
| GRU, less than 5 % padding, 30 rows | 1.76x to 25x | 1.54x to 21x |
| GRU, 43 % padding and more, 30 rows | 1.82x to 61x | 2.56x to 66x |

The highest numbers come from one long sequence among short ones. The tables below are from a second run with the same
shapes: again 60 of 60 for both, LSTM from 1.55x, GRU from 1.74x.

**Why a new gate.** The [earlier one](#earlier-gate-against-padding) compared a `PackedSequence` with the fastest
PyTorch variant, usually the padded one. But a `PackedSequence` that alrust does not take runs in PyTorch's
*packed* route, which was 2.2x to 21x slower than Rust for the LSTM batches with H=256 that the old rule sent
there. The new gate compares with what really runs.

**This makes the gate easier.** Anyone who can pad instead should look at the column "Over padded": with little
padding, PyTorch's dense LSTM can be faster than alrust. It needs other input, though, and returns the state after
the padding instead of after the last real step.

**Rule** (`alrust.router.use_rust_gated`), the same for both models. Rust runs a `PackedSequence` if all of this
holds, PyTorch runs everything else:

- The lengths differ. If they are all equal, PyTorch's LSTM runs its fast dense kernel even for a
  `PackedSequence` (checked with the profiler of PyTorch 2.16; 2.6 does not do this yet). Such a batch counts as
  dense for the GRU as well.
- At least 16 steps and 16 sequences, hidden size 32 to 256. With 5 to 9 steps and H=256, Rust was often slower
  than PyTorch on the development server.
- `float32`, on a CPU where PyTorch uses AVX2. AVX-512 was not measured.

**Gate:** 60 target rows per model with lengths not used before, 30 of them with less than 5 % padding, and the
edges of the rule among them. Every one must reach 1.30x over PyTorch's packed route. One miss and it is not
passed. Padding and the information rows do not count.

Development server (2 cores, PyTorch limited to AVX2), before that: LSTM 52 of 60, GRU 49 of 60, `UNVERIFIED
(server)`. Nothing was changed after that trial.

**Outside the rule**, from the information rows: with equal lengths the LSTM reaches 1.35x and 1.14x, so leaving it to
PyTorch is right. The GRU reaches 5.5x and 4.5x there, 3.4x to 13x with 4 sequences and 1.9x to 2.9x with 8 steps. The
rule is stricter than the GRU needs, but these are single shapes, not a gate.

### LSTM, packed input

<!-- lstm-packed:begin -->
**VERIFIED (local)** 2026-12-20 21:01, `python python/benchmarks/bench_gated.py --update-benchmarks`. Windows-10-10.0.19045-SP0, AMD64 Family 25 Model 33 Stepping 0, AuthenticAMD, Python 3.12.10, PyTorch 2.14.1+cu126, 8 threads each, median ms per call.

| Shape | Padding | Mode | `alrust` (ms) | PyTorch packed (ms) | PyTorch padded (ms) | padded + `torch.compile` (ms) | Over packed (gate) | Over padded | Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 40 seq, len 44-48, H=32 | 1.042x | inference | 0.2430 | 2.9865 | 0.5305 | 0.5616 | 12.29x | 2.18x | `PASS` |
| 40 seq, len 44-48, H=32 | 1.042x | training | 1.0991 | 14.9789 | 2.0594 | 2.0646 | 13.63x | 1.87x | `PASS` |
| 40 seq, len 44-48, H=64 | 1.042x | inference | 0.7340 | 4.0619 | 0.8678 | 0.8809 | 5.53x | 1.18x | `PASS` |
| 40 seq, len 44-48, H=64 | 1.042x | training | 2.4930 | 19.5824 | 3.0317 | 3.1868 | 7.85x | 1.22x | `PASS` |
| 40 seq, len 44-48, H=128 | 1.042x | inference | 1.6166 | 6.8863 | 2.0737 | 2.0996 | 4.26x | 1.28x | `PASS` |
| 40 seq, len 44-48, H=128 | 1.042x | training | 5.6394 | 26.3719 | 6.7788 | 6.8833 | 4.68x | 1.20x | `PASS` |
| 40 seq, len 44-48, H=256 | 1.042x | inference | 5.2210 | 13.4204 | 6.1121 | 6.0994 | 2.57x | 1.17x | `PASS` |
| 40 seq, len 44-48, H=256 | 1.042x | training | 18.5122 | 47.5852 | 23.2207 | 23.4774 | 2.57x | 1.25x | `PASS` |
| 16 seq, len 99-100, H=32 | 1.004x | inference | 0.2723 | 4.8439 | 0.6695 | 0.7110 | 17.79x | 2.46x | `PASS` |
| 16 seq, len 99-100, H=32 | 1.004x | training | 1.1587 | 31.8704 | 2.1754 | 2.2044 | 27.50x | 1.88x | `PASS` |
| 16 seq, len 99-100, H=128 | 1.004x | inference | 1.9878 | 9.7455 | 1.9556 | 1.9586 | 4.90x | 0.98x | `PASS` |
| 16 seq, len 99-100, H=128 | 1.004x | training | 5.7782 | 45.5958 | 6.9477 | 6.8803 | 7.89x | 1.19x | `PASS` |
| 16 seq, len 99-100, H=256 | 1.004x | inference | 6.7256 | 16.3675 | 5.4055 | 5.4316 | 2.43x | 0.80x | `PASS` |
| 16 seq, len 99-100, H=256 | 1.004x | training | 18.6983 | 66.0247 | 19.9448 | 19.4888 | 3.53x | 1.04x | `PASS` |
| 56 seq, 55 of 30 and one of 29, H=64 | 1.001x | inference | 0.7336 | 3.1159 | 0.7476 | 0.7932 | 4.25x | 1.02x | `PASS` |
| 56 seq, 55 of 30 and one of 29, H=64 | 1.001x | training | 2.4501 | 12.7953 | 2.6493 | 2.6753 | 5.22x | 1.08x | `PASS` |
| 56 seq, 55 of 30 and one of 29, H=128 | 1.001x | inference | 1.6626 | 5.2077 | 1.8047 | 1.8419 | 3.13x | 1.09x | `PASS` |
| 56 seq, 55 of 30 and one of 29, H=128 | 1.001x | training | 5.5809 | 18.4987 | 5.8736 | 5.9350 | 3.31x | 1.05x | `PASS` |
| 56 seq, 55 of 30 and one of 29, H=256 | 1.001x | inference | 5.4292 | 10.2138 | 5.2969 | 5.3177 | 1.88x | 0.98x | `PASS` |
| 56 seq, 55 of 30 and one of 29, H=256 | 1.001x | training | 18.9199 | 39.8456 | 19.3647 | 19.8577 | 2.11x | 1.02x | `PASS` |
| 20 seq, len 15-16, H=32 | 1.036x | inference | 0.1833 | 0.9472 | 0.2468 | 0.2789 | 5.17x | 1.35x | `PASS` |
| 20 seq, len 15-16, H=32 | 1.036x | training | 0.6184 | 4.8155 | 0.7955 | 0.8057 | 7.79x | 1.29x | `PASS` |
| 20 seq, len 15-16, H=128 | 1.036x | inference | 0.4697 | 1.6219 | 0.5218 | 0.5581 | 3.45x | 1.11x | `PASS` |
| 20 seq, len 15-16, H=128 | 1.036x | training | 1.4486 | 6.8606 | 1.7918 | 1.7759 | 4.74x | 1.23x | `PASS` |
| 20 seq, len 15-16, H=256 | 1.036x | inference | 1.7646 | 2.9618 | 1.2616 | 1.2698 | 1.68x | 0.71x | `PASS` |
| 20 seq, len 15-16, H=256 | 1.036x | training | 4.8929 | 9.5371 | 4.3381 | 4.3443 | 1.95x | 0.89x | `PASS` |
| 96 seq, len 21-23, H=64 | 1.040x | inference | 0.8580 | 2.9402 | 0.8922 | 0.9173 | 3.43x | 1.04x | `PASS` |
| 96 seq, len 21-23, H=64 | 1.040x | training | 2.6505 | 11.7251 | 2.8923 | 2.9355 | 4.42x | 1.09x | `PASS` |
| 96 seq, len 21-23, H=256 | 1.040x | inference | 6.6540 | 12.3379 | 6.9326 | 6.8201 | 1.85x | 1.02x | `PASS` |
| 96 seq, len 21-23, H=256 | 1.040x | training | 22.4272 | 46.8255 | 27.5945 | 26.5439 | 2.09x | 1.18x | `PASS` |
| 48 seq, len 25-75, H=32 | 1.436x | inference | 0.6236 | 5.1916 | 0.8819 | 0.8725 | 8.33x | 1.40x | `PASS` |
| 48 seq, len 25-75, H=32 | 1.436x | training | 1.8082 | 27.0081 | 3.2808 | 3.3634 | 14.94x | 1.81x | `PASS` |
| 48 seq, len 25-75, H=64 | 1.436x | inference | 1.0545 | 6.8951 | 1.4889 | 1.5024 | 6.54x | 1.41x | `PASS` |
| 48 seq, len 25-75, H=64 | 1.436x | training | 3.3223 | 37.5592 | 5.5171 | 5.2811 | 11.31x | 1.59x | `PASS` |
| 48 seq, len 25-75, H=128 | 1.436x | inference | 2.5504 | 10.5853 | 3.9042 | 3.9094 | 4.15x | 1.53x | `PASS` |
| 48 seq, len 25-75, H=128 | 1.436x | training | 8.1945 | 47.8439 | 13.7275 | 13.6083 | 5.84x | 1.66x | `PASS` |
| 48 seq, len 25-75, H=256 | 1.436x | inference | 8.9140 | 21.0377 | 13.3261 | 13.0585 | 2.36x | 1.46x | `PASS` |
| 48 seq, len 25-75, H=256 | 1.436x | training | 29.0017 | 91.7910 | 43.9005 | 46.4079 | 3.17x | 1.51x | `PASS` |
| 160 seq, len 37-120, H=64 | 1.484x | inference | 3.6810 | 17.4975 | 6.2842 | 6.2786 | 4.75x | 1.71x | `PASS` |
| 160 seq, len 37-120, H=64 | 1.484x | training | 15.2658 | 111.8865 | 24.1630 | 23.6710 | 7.33x | 1.55x | `PASS` |
| 160 seq, len 37-120, H=256 | 1.484x | inference | 42.6524 | 72.6175 | 59.8880 | 60.4178 | 1.70x | 1.40x | `PASS` |
| 160 seq, len 37-120, H=256 | 1.484x | training | 121.5685 | 1528.7471 | 196.7136 | 201.1146 | 12.58x | 1.62x | `PASS` |
| 36 seq, len 22-70, I=300, H=100 | 1.429x | inference | 1.8246 | 8.3020 | 3.5138 | 3.5432 | 4.55x | 1.93x | `PASS` |
| 36 seq, len 22-70, I=300, H=100 | 1.429x | training | 6.2812 | 34.7163 | 10.8735 | 10.9506 | 5.53x | 1.73x | `PASS` |
| 36 seq, len 22-70, I=300, H=200 | 1.429x | inference | 4.0222 | 13.1435 | 6.8843 | 6.6470 | 3.27x | 1.65x | `PASS` |
| 36 seq, len 22-70, I=300, H=200 | 1.429x | training | 15.0366 | 53.7089 | 24.8323 | 24.4212 | 3.57x | 1.62x | `PASS` |
| 80 seq, len 2-110, mostly short, H=64 | 3.211x | inference | 1.2752 | 9.4633 | 3.3475 | 3.4189 | 7.42x | 2.63x | `PASS` |
| 80 seq, len 2-110, mostly short, H=64 | 3.211x | training | 3.6594 | 52.4401 | 14.2450 | 13.5437 | 14.33x | 3.70x | `PASS` |
| 80 seq, len 2-110, mostly short, H=128 | 3.211x | inference | 2.7057 | 13.1178 | 8.8811 | 8.7955 | 4.85x | 3.25x | `PASS` |
| 80 seq, len 2-110, mostly short, H=128 | 3.211x | training | 9.1230 | 64.0838 | 30.7829 | 30.0492 | 7.02x | 3.29x | `PASS` |
| 80 seq, len 2-110, mostly short, H=256 | 3.211x | inference | 9.6548 | 25.6385 | 27.8386 | 27.6750 | 2.66x | 2.87x | `PASS` |
| 80 seq, len 2-110, mostly short, H=256 | 3.211x | training | 31.0363 | 115.6764 | 93.9375 | 95.8680 | 3.73x | 3.03x | `PASS` |
| 16 seq, one of 150 and 15 of 6, H=32 | 10.000x | inference | 0.1706 | 4.4390 | 0.9764 | 1.0399 | 26.02x | 5.72x | `PASS` |
| 16 seq, one of 150 and 15 of 6, H=32 | 10.000x | training | 0.6125 | 39.7263 | 3.1302 | 3.0237 | 64.86x | 4.94x | `PASS` |
| 16 seq, one of 150 and 15 of 6, H=256 | 10.000x | inference | 2.8300 | 10.8821 | 8.0427 | 8.0775 | 3.85x | 2.84x | `PASS` |
| 16 seq, one of 150 and 15 of 6, H=256 | 10.000x | training | 6.7594 | 62.3316 | 27.1313 | 28.6621 | 9.22x | 4.01x | `PASS` |
| 17 seq, one of 16 and 16 of 1, H=32 | 8.500x | inference | 0.0984 | 0.6134 | 0.2473 | 0.2817 | 6.23x | 2.51x | `PASS` |
| 17 seq, one of 16 and 16 of 1, H=32 | 8.500x | training | 0.4314 | 4.5434 | 0.8150 | 0.8422 | 10.53x | 1.89x | `PASS` |
| 17 seq, one of 16 and 16 of 1, H=256 | 8.500x | inference | 0.4149 | 1.2638 | 1.0948 | 1.1664 | 3.05x | 2.64x | `PASS` |
| 17 seq, one of 16 and 16 of 1, H=256 | 8.500x | training | 1.2849 | 6.6427 | 4.0567 | 4.1906 | 5.17x | 3.16x | `PASS` |
| outside the rule: 4 seq, len 35-45, H=128 | 1.104x | inference | 0.4129 | 2.5969 | 0.5523 | 0.5265 | 6.29x | 1.28x | information |
| outside the rule: 4 seq, len 35-45, H=128 | 1.104x | training | 1.1358 | 12.9295 | 1.7455 | 1.8020 | 11.38x | 1.54x | information |
| outside the rule: 4 seq, len 35-45, H=256 | 1.104x | inference | 1.4658 | 3.7714 | 1.0007 | 1.0249 | 2.57x | 0.68x | information |
| outside the rule: 4 seq, len 35-45, H=256 | 1.104x | training | 3.9664 | 18.2218 | 3.4135 | 3.6036 | 4.59x | 0.86x | information |
| outside the rule: 40 seq, len 7-8, H=128 | 1.067x | inference | 0.4013 | 1.2843 | 0.5081 | 0.5401 | 3.20x | 1.27x | information |
| outside the rule: 40 seq, len 7-8, H=128 | 1.067x | training | 1.3826 | 4.1225 | 1.6877 | 1.7169 | 2.98x | 1.22x | information |
| outside the rule: 40 seq, len 7-8, H=256 | 1.067x | inference | 1.5355 | 2.1332 | 1.1929 | 1.2081 | 1.39x | 0.78x | information |
| outside the rule: 40 seq, len 7-8, H=256 | 1.067x | training | 5.5606 | 7.3870 | 4.8900 | 4.8719 | 1.33x | 0.88x | information |
| outside the rule: 40 seq, all of 46, H=128 | 1.000x | inference | 1.9851 | 2.1752 | 2.1716 | 2.1750 | 1.10x | 1.09x | information |
| outside the rule: 40 seq, all of 46, H=128 | 1.000x | training | 5.9649 | 6.5244 | 6.7615 | 6.5711 | 1.09x | 1.10x | information |
| 48 seq, len 25-75, H=128, packing included | 1.436x | inference | 3.3391 | 10.7104 | 3.6874 | — | 3.21x | 1.10x | information |

`GATE PASSED`: 60 of 60 target rows reached 1.3x over PyTorch's packed route.

Against padded PyTorch, not part of the gate: 35 of 60 rows reached 1.3x, and in 5 padding was faster than alrust. Range 0.71x to 5.72x.
<!-- lstm-packed:end -->

### GRU, packed input

<!-- gru-packed:begin -->
**VERIFIED (local)** 2026-12-20 21:05, `python python/benchmarks/bench_gated.py --update-benchmarks`. Windows-10-10.0.19045-SP0, AMD64 Family 25 Model 33 Stepping 0, AuthenticAMD, Python 3.12.10, PyTorch 2.14.1+cu126, 8 threads each, median ms per call.

| Shape | Padding | Mode | `alrust` (ms) | PyTorch packed (ms) | PyTorch padded (ms) | padded + `torch.compile` (ms) | Over packed (gate) | Over padded | Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 40 seq, len 44-48, H=32 | 1.042x | inference | 0.2555 | 2.9764 | 2.5569 | 2.6811 | 11.65x | 10.01x | `PASS` |
| 40 seq, len 44-48, H=32 | 1.042x | training | 1.1961 | 16.3353 | 13.2606 | 13.2053 | 13.66x | 11.04x | `PASS` |
| 40 seq, len 44-48, H=64 | 1.042x | inference | 0.3510 | 3.3269 | 3.3115 | 3.2548 | 9.48x | 9.27x | `PASS` |
| 40 seq, len 44-48, H=64 | 1.042x | training | 2.0511 | 16.9648 | 14.5063 | 15.5136 | 8.27x | 7.07x | `PASS` |
| 40 seq, len 44-48, H=128 | 1.042x | inference | 0.8721 | 4.9761 | 4.7135 | 4.4457 | 5.71x | 5.10x | `PASS` |
| 40 seq, len 44-48, H=128 | 1.042x | training | 4.6830 | 22.8032 | 18.8365 | 20.3828 | 4.87x | 4.02x | `PASS` |
| 40 seq, len 44-48, H=256 | 1.042x | inference | 3.6468 | 10.3069 | 10.7286 | 10.9661 | 2.83x | 2.94x | `PASS` |
| 40 seq, len 44-48, H=256 | 1.042x | training | 14.4052 | 39.6169 | 37.7944 | 38.3052 | 2.75x | 2.62x | `PASS` |
| 16 seq, len 99-100, H=32 | 1.004x | inference | 0.2473 | 5.0313 | 4.6180 | 4.3689 | 20.34x | 17.67x | `PASS` |
| 16 seq, len 99-100, H=32 | 1.004x | training | 1.1816 | 31.3418 | 24.8443 | 26.8717 | 26.53x | 21.03x | `PASS` |
| 16 seq, len 99-100, H=128 | 1.004x | inference | 1.3236 | 6.8413 | 6.4786 | 6.6961 | 5.17x | 4.89x | `PASS` |
| 16 seq, len 99-100, H=128 | 1.004x | training | 4.7987 | 41.3607 | 31.5806 | 32.2085 | 8.62x | 6.58x | `PASS` |
| 16 seq, len 99-100, H=256 | 1.004x | inference | 4.7291 | 12.1988 | 12.1567 | 12.5961 | 2.58x | 2.57x | `PASS` |
| 16 seq, len 99-100, H=256 | 1.004x | training | 15.1307 | 63.7776 | 52.9951 | 52.8506 | 4.22x | 3.49x | `PASS` |
| 56 seq, 55 of 30 and one of 29, H=64 | 1.001x | inference | 0.4056 | 2.6548 | 2.6056 | 2.4535 | 6.55x | 6.05x | `PASS` |
| 56 seq, 55 of 30 and one of 29, H=64 | 1.001x | training | 2.1370 | 12.4346 | 10.2276 | 10.8638 | 5.82x | 4.79x | `PASS` |
| 56 seq, 55 of 30 and one of 29, H=128 | 1.001x | inference | 1.0338 | 3.7766 | 3.9156 | 3.7520 | 3.65x | 3.63x | `PASS` |
| 56 seq, 55 of 30 and one of 29, H=128 | 1.001x | training | 4.9191 | 17.2113 | 14.9693 | 14.8315 | 3.50x | 3.02x | `PASS` |
| 56 seq, 55 of 30 and one of 29, H=256 | 1.001x | inference | 3.4183 | 8.2787 | 7.9850 | 7.9555 | 2.42x | 2.33x | `PASS` |
| 56 seq, 55 of 30 and one of 29, H=256 | 1.001x | training | 14.6336 | 31.8394 | 25.3483 | 27.1086 | 2.18x | 1.73x | `PASS` |
| 20 seq, len 15-16, H=32 | 1.036x | inference | 0.1488 | 0.8302 | 0.7650 | 0.8306 | 5.58x | 5.14x | `PASS` |
| 20 seq, len 15-16, H=32 | 1.036x | training | 0.5425 | 5.2356 | 4.3179 | 4.4586 | 9.65x | 7.96x | `PASS` |
| 20 seq, len 15-16, H=128 | 1.036x | inference | 0.3758 | 1.4040 | 1.3246 | 1.4257 | 3.74x | 3.53x | `PASS` |
| 20 seq, len 15-16, H=128 | 1.036x | training | 1.4152 | 7.2793 | 5.7073 | 5.9220 | 5.14x | 4.03x | `PASS` |
| 20 seq, len 15-16, H=256 | 1.036x | inference | 1.0286 | 2.2649 | 2.2499 | 2.2600 | 2.20x | 2.19x | `PASS` |
| 20 seq, len 15-16, H=256 | 1.036x | training | 3.2854 | 9.0172 | 8.4242 | 8.6846 | 2.74x | 2.56x | `PASS` |
| 96 seq, len 21-23, H=64 | 1.040x | inference | 0.4504 | 2.4809 | 2.4663 | 2.4903 | 5.51x | 5.48x | `PASS` |
| 96 seq, len 21-23, H=64 | 1.040x | training | 2.4344 | 11.8870 | 9.6848 | 9.5773 | 4.88x | 3.93x | `PASS` |
| 96 seq, len 21-23, H=256 | 1.040x | inference | 4.2276 | 9.3521 | 9.5758 | 9.9481 | 2.21x | 2.27x | `PASS` |
| 96 seq, len 21-23, H=256 | 1.040x | training | 16.7759 | 33.9735 | 29.4110 | 30.8699 | 2.03x | 1.75x | `PASS` |
| 48 seq, len 25-75, H=32 | 1.436x | inference | 0.2885 | 4.2546 | 4.2682 | 4.1846 | 14.75x | 14.50x | `PASS` |
| 48 seq, len 25-75, H=32 | 1.436x | training | 1.3940 | 26.4381 | 22.2610 | 21.5009 | 18.97x | 15.42x | `PASS` |
| 48 seq, len 25-75, H=64 | 1.436x | inference | 0.4842 | 5.5059 | 5.6781 | 5.9496 | 11.37x | 11.73x | `PASS` |
| 48 seq, len 25-75, H=64 | 1.436x | training | 2.6035 | 30.4216 | 23.2756 | 27.1966 | 11.68x | 8.94x | `PASS` |
| 48 seq, len 25-75, H=128 | 1.436x | inference | 1.3042 | 7.3958 | 8.9588 | 8.7613 | 5.67x | 6.72x | `PASS` |
| 48 seq, len 25-75, H=128 | 1.436x | training | 6.4479 | 41.6745 | 34.2209 | 39.1102 | 6.46x | 5.31x | `PASS` |
| 48 seq, len 25-75, H=256 | 1.436x | inference | 5.3028 | 15.5082 | 18.9865 | 19.1992 | 2.92x | 3.58x | `PASS` |
| 48 seq, len 25-75, H=256 | 1.436x | training | 20.5582 | 61.6703 | 63.8388 | 59.8062 | 3.00x | 2.91x | `PASS` |
| 160 seq, len 37-120, H=64 | 1.484x | inference | 1.8037 | 14.3846 | 19.4198 | 20.3770 | 7.98x | 10.77x | `PASS` |
| 160 seq, len 37-120, H=64 | 1.484x | training | 13.3905 | 83.9044 | 75.8259 | 74.3080 | 6.27x | 5.55x | `PASS` |
| 160 seq, len 37-120, H=256 | 1.484x | inference | 28.3415 | 58.2214 | 78.8245 | 79.8673 | 2.05x | 2.78x | `PASS` |
| 160 seq, len 37-120, H=256 | 1.484x | training | 91.5984 | 1109.8147 | 271.4283 | 286.5902 | 12.12x | 2.96x | `PASS` |
| 36 seq, len 22-70, I=300, H=100 | 1.429x | inference | 1.4243 | 7.1053 | 7.9174 | 8.1368 | 4.99x | 5.56x | `PASS` |
| 36 seq, len 22-70, I=300, H=100 | 1.429x | training | 5.6388 | 34.6207 | 33.4309 | 33.0355 | 6.14x | 5.86x | `PASS` |
| 36 seq, len 22-70, I=300, H=200 | 1.429x | inference | 3.2224 | 10.8920 | 12.9497 | 13.0261 | 3.38x | 4.02x | `PASS` |
| 36 seq, len 22-70, I=300, H=200 | 1.429x | training | 12.3749 | 48.0751 | 45.4486 | 42.5634 | 3.88x | 3.44x | `PASS` |
| 80 seq, len 2-110, mostly short, H=64 | 3.211x | inference | 0.5881 | 6.6498 | 11.2022 | 11.8632 | 11.31x | 19.05x | `PASS` |
| 80 seq, len 2-110, mostly short, H=64 | 3.211x | training | 3.0756 | 46.2205 | 49.8823 | 51.3340 | 15.03x | 16.22x | `PASS` |
| 80 seq, len 2-110, mostly short, H=128 | 3.211x | inference | 1.7223 | 9.5488 | 19.7990 | 21.0991 | 5.54x | 11.50x | `PASS` |
| 80 seq, len 2-110, mostly short, H=128 | 3.211x | training | 7.9219 | 54.9831 | 68.8526 | 71.3322 | 6.94x | 8.69x | `PASS` |
| 80 seq, len 2-110, mostly short, H=256 | 3.211x | inference | 6.0486 | 19.9887 | 44.1784 | 44.9563 | 3.30x | 7.30x | `PASS` |
| 80 seq, len 2-110, mostly short, H=256 | 3.211x | training | 25.3002 | 87.2353 | 137.1367 | 137.6937 | 3.45x | 5.42x | `PASS` |
| 16 seq, one of 150 and 15 of 6, H=32 | 10.000x | inference | 0.1486 | 5.2758 | 7.1401 | 6.8156 | 35.50x | 45.86x | `PASS` |
| 16 seq, one of 150 and 15 of 6, H=32 | 10.000x | training | 0.5443 | 41.4797 | 44.2125 | 45.7908 | 76.20x | 81.22x | `PASS` |
| 16 seq, one of 150 and 15 of 6, H=256 | 10.000x | inference | 2.3244 | 9.6522 | 20.2762 | 20.0590 | 4.15x | 8.63x | `PASS` |
| 16 seq, one of 150 and 15 of 6, H=256 | 10.000x | training | 5.3993 | 60.3024 | 85.3824 | 86.4504 | 11.17x | 15.81x | `PASS` |
| 17 seq, one of 16 and 16 of 1, H=32 | 8.500x | inference | 0.0835 | 0.6462 | 0.8226 | 0.8917 | 7.74x | 9.85x | `PASS` |
| 17 seq, one of 16 and 16 of 1, H=32 | 8.500x | training | 0.3749 | 4.5639 | 4.6553 | 4.6506 | 12.17x | 12.40x | `PASS` |
| 17 seq, one of 16 and 16 of 1, H=256 | 8.500x | inference | 0.3764 | 1.2011 | 2.1808 | 2.1910 | 3.19x | 5.79x | `PASS` |
| 17 seq, one of 16 and 16 of 1, H=256 | 8.500x | training | 1.0751 | 5.9900 | 8.4302 | 7.8777 | 5.57x | 7.33x | `PASS` |
| outside the rule: 4 seq, len 35-45, H=128 | 1.104x | inference | 0.3303 | 2.5778 | 2.1957 | 2.2746 | 7.80x | 6.65x | information |
| outside the rule: 4 seq, len 35-45, H=128 | 1.104x | training | 1.0123 | 15.3287 | 14.0380 | 14.3108 | 15.14x | 13.87x | information |
| outside the rule: 4 seq, len 35-45, H=256 | 1.104x | inference | 0.9403 | 3.3702 | 3.4079 | 3.5714 | 3.58x | 3.62x | information |
| outside the rule: 4 seq, len 35-45, H=256 | 1.104x | training | 3.0183 | 17.9505 | 16.4496 | 15.8814 | 5.95x | 5.26x | information |
| outside the rule: 40 seq, len 7-8, H=128 | 1.067x | inference | 0.3245 | 0.9803 | 0.9219 | 0.9726 | 3.02x | 2.84x | information |
| outside the rule: 40 seq, len 7-8, H=128 | 1.067x | training | 1.3635 | 3.7511 | 3.4990 | 3.4649 | 2.75x | 2.54x | information |
| outside the rule: 40 seq, len 7-8, H=256 | 1.067x | inference | 0.7907 | 1.7413 | 1.7300 | 1.8070 | 2.20x | 2.19x | information |
| outside the rule: 40 seq, len 7-8, H=256 | 1.067x | training | 2.8863 | 5.4497 | 5.6306 | 5.7670 | 1.89x | 1.95x | information |
| outside the rule: 40 seq, all of 46, H=128 | 1.000x | inference | 0.9341 | 5.0274 | 4.9835 | 4.9835 | 5.38x | 5.33x | information |
| outside the rule: 40 seq, all of 46, H=128 | 1.000x | training | 4.7171 | 23.3609 | 19.5055 | 19.3687 | 4.95x | 4.11x | information |
| 48 seq, len 25-75, H=128, packing included | 1.436x | inference | 2.3095 | 7.8465 | 8.3841 | — | 3.40x | 3.63x | information |

`GATE PASSED`: 60 of 60 target rows reached 1.3x over PyTorch's packed route.

Against padded PyTorch, not part of the gate: 60 of 60 rows reached 1.3x, and in 0 padding was faster than alrust. Range 1.73x to 81.22x.
<!-- gru-packed:end -->

### Several layers, both directions, dropout

**Status, 2026-12-20: `GATE PASSED` for both models**, 50 of 50 rows each. Rule, shapes and pass mark were committed
before the first trial run.

| Reference machine, `VERIFIED (local)` | Against the packed route (gate) | Against padding (information) |
| :--- | :--- | :--- |
| LSTM, less than 5 % padding, 22 rows | 1.41x to 13x | 0.59x to 1.5x; 5 rows reach 1.3x, 6 are below 1x |
| LSTM, 42 % padding and more, 28 rows | 1.96x to 17x | 1.06x to 4.8x |
| GRU, less than 5 % padding, 22 rows | 1.52x to 15x | 1.61x to 13x |
| GRU, the other 28 rows | 2.45x to 22x | 2.60x to 27x |

The lowest rows are short sequences (16 to 17 steps) with H=256 in inference. Dropout in training reaches 1.96x to 9.3x
(LSTM) and 2.45x to 13x (GRU), so the PyTorch operation between the layers does not endanger the gate.

The routing rule is the one above; the number of layers and directions does not change it. Every layer and direction uses
the kernels that passed the gate above. New are the copies that reverse the sequences and join both directions: 1.5 %
(H=256) to 11 % (H=32) of an inference call with two layers and both directions on the development server.

**Gate:** 50 target rows per model with lengths not used before, through `bench_stacked.py`. Every one must reach 1.30x
over PyTorch's packed route. Padding is measured for information.

Development server before that: 41 of 50 for both, `UNVERIFIED (server)`. Nothing was changed after that run.

#### LSTM, stacked

<!-- lstm-stacked:begin -->
**VERIFIED (local)** 2026-12-20 20:54, `python python/benchmarks/bench_stacked.py --update-benchmarks`. Windows-10-10.0.19045-SP0, AMD64 Family 25 Model 33 Stepping 0, AuthenticAMD, Python 3.12.10, PyTorch 2.14.1+cu126, 8 threads each, median ms per call.

| Shape | Padding | Mode | `alrust` (ms) | PyTorch packed (ms) | PyTorch padded (ms) | Over packed (gate) | Over padded | Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 2 layers, both directions: 28 seq, len 52-56, H=32 | 1.042x | inference | 1.3766 | 14.9401 | 2.3794 | 10.85x | 1.73x | `PASS` |
| 2 layers, both directions: 28 seq, len 52-56, H=32 | 1.042x | training | 5.3927 | 78.5211 | 8.3714 | 14.56x | 1.55x | `PASS` |
| 2 layers, both directions: 28 seq, len 52-56, H=64 | 1.042x | inference | 3.8779 | 19.9422 | 4.7768 | 5.14x | 1.23x | `PASS` |
| 2 layers, both directions: 28 seq, len 52-56, H=64 | 1.042x | training | 12.0852 | 91.6291 | 16.2803 | 7.58x | 1.35x | `PASS` |
| 2 layers, both directions: 28 seq, len 52-56, H=128 | 1.042x | inference | 8.0251 | 31.9512 | 10.0740 | 3.98x | 1.26x | `PASS` |
| 2 layers, both directions: 28 seq, len 52-56, H=128 | 1.042x | training | 28.2844 | 135.5234 | 36.3404 | 4.79x | 1.28x | `PASS` |
| 2 layers, both directions: 28 seq, len 52-56, H=256 | 1.042x | inference | 28.3182 | 58.4503 | 28.4286 | 2.06x | 1.00x | `PASS` |
| 2 layers, both directions: 28 seq, len 52-56, H=256 | 1.042x | training | 96.0242 | 228.6231 | 112.0256 | 2.38x | 1.17x | `PASS` |
| 2 layers: 28 seq, len 52-56, H=128 | 1.042x | inference | 3.4375 | 15.4467 | 4.0961 | 4.49x | 1.19x | `PASS` |
| 2 layers: 28 seq, len 52-56, H=128 | 1.042x | training | 12.0979 | 61.0482 | 13.4335 | 5.05x | 1.11x | `PASS` |
| 2 layers: 28 seq, len 52-56, H=256 | 1.042x | inference | 11.0739 | 26.3833 | 11.6130 | 2.38x | 1.05x | `PASS` |
| 2 layers: 28 seq, len 52-56, H=256 | 1.042x | training | 38.4440 | 103.8966 | 41.3985 | 2.70x | 1.08x | `PASS` |
| 1 layer, both directions: 18 seq, len 16-17, H=32 | 1.023x | inference | 0.4158 | 2.2376 | 0.5785 | 5.38x | 1.39x | `PASS` |
| 1 layer, both directions: 18 seq, len 16-17, H=32 | 1.023x | training | 1.3977 | 11.0736 | 1.7453 | 7.92x | 1.25x | `PASS` |
| 1 layer, both directions: 18 seq, len 16-17, H=128 | 1.023x | inference | 1.0342 | 3.6215 | 1.2356 | 3.50x | 1.19x | `PASS` |
| 1 layer, both directions: 18 seq, len 16-17, H=128 | 1.023x | training | 3.3434 | 16.4533 | 4.1344 | 4.92x | 1.24x | `PASS` |
| 1 layer, both directions: 18 seq, len 16-17, H=256 | 1.023x | inference | 3.9478 | 6.6497 | 2.7526 | 1.68x | 0.70x | `PASS` |
| 1 layer, both directions: 18 seq, len 16-17, H=256 | 1.023x | training | 10.9067 | 24.3410 | 9.5664 | 2.23x | 0.88x | `PASS` |
| 2 layers, both directions: 18 seq, len 16-17, H=64 | 1.023x | inference | 1.0928 | 5.0783 | 1.6311 | 4.65x | 1.49x | `PASS` |
| 2 layers, both directions: 18 seq, len 16-17, H=64 | 1.023x | training | 4.4128 | 24.4200 | 5.1148 | 5.53x | 1.16x | `PASS` |
| 2 layers, both directions: 18 seq, len 16-17, H=256 | 1.023x | inference | 9.6788 | 13.5518 | 6.6047 | 1.40x | 0.68x | `PASS` |
| 2 layers, both directions: 18 seq, len 16-17, H=256 | 1.023x | training | 27.5501 | 47.6320 | 23.3801 | 1.73x | 0.85x | `PASS` |
| 1 layer, both directions: 44 seq, len 20-85, H=64 | 1.701x | inference | 2.0702 | 13.5728 | 4.0172 | 6.56x | 1.94x | `PASS` |
| 1 layer, both directions: 44 seq, len 20-85, H=64 | 1.701x | training | 7.7335 | 78.4653 | 14.6732 | 10.15x | 1.90x | `PASS` |
| 1 layer, both directions: 44 seq, len 20-85, H=256 | 1.701x | inference | 16.1450 | 44.0397 | 29.9626 | 2.73x | 1.86x | `PASS` |
| 1 layer, both directions: 44 seq, len 20-85, H=256 | 1.701x | training | 53.0568 | 156.5401 | 89.9753 | 2.95x | 1.70x | `PASS` |
| 3 layers, dropout: 44 seq, len 20-85, H=128 | 1.701x | inference | 6.2985 | 26.2670 | 11.4746 | 4.17x | 1.82x | `PASS` |
| 3 layers, dropout: 44 seq, len 20-85, H=128 | 1.701x | training | 28.8574 | 138.7429 | 53.7543 | 4.81x | 1.86x | `PASS` |
| 3 layers, dropout: 44 seq, len 20-85, H=256 | 1.701x | inference | 25.1513 | 56.4239 | 40.2617 | 2.24x | 1.60x | `PASS` |
| 3 layers, dropout: 44 seq, len 20-85, H=256 | 1.701x | training | 97.7255 | 256.1751 | 169.1667 | 2.62x | 1.73x | `PASS` |
| 2 layers, both directions, dropout: 44 seq, len 20-85, H=32 | 1.701x | inference | 2.4232 | 19.6502 | 3.6740 | 8.11x | 1.52x | `PASS` |
| 2 layers, both directions, dropout: 44 seq, len 20-85, H=32 | 1.701x | training | 9.8042 | 110.1852 | 18.0067 | 11.24x | 1.84x | `PASS` |
| 2 layers, both directions, dropout: 44 seq, len 20-85, H=128 | 1.701x | inference | 9.9232 | 40.6687 | 19.0965 | 4.10x | 1.92x | `PASS` |
| 2 layers, both directions, dropout: 44 seq, len 20-85, H=128 | 1.701x | training | 46.4465 | 184.3412 | 83.3952 | 3.97x | 1.80x | `PASS` |
| 2 layers, both directions, dropout: 44 seq, len 20-85, H=256 | 1.701x | inference | 46.7526 | 92.4466 | 66.5390 | 1.98x | 1.42x | `PASS` |
| 2 layers, both directions, dropout: 44 seq, len 20-85, H=256 | 1.701x | training | 159.6492 | 451.9234 | 309.6516 | 2.83x | 1.94x | `PASS` |
| 2 layers, both directions: 72 seq, len 3-95, mostly short, H=64 | 2.740x | inference | 4.3249 | 26.7820 | 11.6948 | 6.19x | 2.70x | `PASS` |
| 2 layers, both directions: 72 seq, len 3-95, mostly short, H=64 | 2.740x | training | 16.7110 | 157.2761 | 47.2271 | 9.41x | 2.83x | `PASS` |
| 2 layers, both directions: 72 seq, len 3-95, mostly short, H=256 | 2.740x | inference | 41.9054 | 94.6647 | 114.5171 | 2.26x | 2.73x | `PASS` |
| 2 layers, both directions: 72 seq, len 3-95, mostly short, H=256 | 2.740x | training | 149.2908 | 453.7725 | 395.7390 | 3.04x | 2.65x | `PASS` |
| 2 layers: 72 seq, len 3-95, mostly short, H=32 | 2.740x | inference | 1.0411 | 10.0149 | 2.4251 | 9.62x | 2.33x | `PASS` |
| 2 layers: 72 seq, len 3-95, mostly short, H=32 | 2.740x | training | 3.6319 | 61.7367 | 8.9820 | 17.00x | 2.47x | `PASS` |
| 2 layers: 72 seq, len 3-95, mostly short, H=128 | 2.740x | inference | 5.6328 | 24.5410 | 13.7842 | 4.36x | 2.45x | `PASS` |
| 2 layers: 72 seq, len 3-95, mostly short, H=128 | 2.740x | training | 16.9210 | 105.0828 | 53.8506 | 6.21x | 3.18x | `PASS` |
| 2 layers: 100 seq, len 34-78, H=64 | 1.425x | inference | 3.6598 | 17.3876 | 5.3818 | 4.75x | 1.47x | `PASS` |
| 2 layers: 100 seq, len 34-78, H=64 | 1.425x | training | 12.0755 | 81.8884 | 18.7293 | 6.78x | 1.55x | `PASS` |
| 2 layers: 100 seq, len 34-78, H=256 | 1.425x | inference | 31.9563 | 69.8099 | 48.6527 | 2.18x | 1.52x | `PASS` |
| 2 layers: 100 seq, len 34-78, H=256 | 1.425x | training | 108.1272 | 652.7163 | 165.6675 | 6.04x | 1.53x | `PASS` |
| 1 layer, both directions: 100 seq, len 34-78, H=128 | 1.425x | inference | 10.4739 | 31.6543 | 16.6834 | 3.02x | 1.59x | `PASS` |
| 1 layer, both directions: 100 seq, len 34-78, H=128 | 1.425x | training | 38.2936 | 148.7574 | 62.9612 | 3.88x | 1.64x | `PASS` |

`GATE PASSED`: 50 of 50 target rows reached 1.3x over PyTorch's packed route.

Against padded PyTorch, not part of the gate: 33 of 50 rows reached 1.3x, and in 4 padding was faster than alrust. Range 0.68x to 3.18x.
<!-- lstm-stacked:end -->

#### GRU, stacked

<!-- gru-stacked:begin -->
**VERIFIED (local)** 2026-12-20 20:57, `python python/benchmarks/bench_stacked.py --update-benchmarks`. Windows-10-10.0.19045-SP0, AMD64 Family 25 Model 33 Stepping 0, AuthenticAMD, Python 3.12.10, PyTorch 2.14.1+cu126, 8 threads each, median ms per call.

| Shape | Padding | Mode | `alrust` (ms) | PyTorch packed (ms) | PyTorch padded (ms) | Over packed (gate) | Over padded | Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 2 layers, both directions: 28 seq, len 52-56, H=32 | 1.042x | inference | 1.0729 | 11.7188 | 11.4548 | 10.92x | 10.68x | `PASS` |
| 2 layers, both directions: 28 seq, len 52-56, H=32 | 1.042x | training | 4.7523 | 69.0560 | 61.5572 | 14.53x | 12.95x | `PASS` |
| 2 layers, both directions: 28 seq, len 52-56, H=64 | 1.042x | inference | 1.8079 | 13.5186 | 13.3455 | 7.48x | 7.38x | `PASS` |
| 2 layers, both directions: 28 seq, len 52-56, H=64 | 1.042x | training | 9.8771 | 77.2652 | 63.2537 | 7.82x | 6.40x | `PASS` |
| 2 layers, both directions: 28 seq, len 52-56, H=128 | 1.042x | inference | 4.9385 | 20.8199 | 20.1148 | 4.22x | 4.07x | `PASS` |
| 2 layers, both directions: 28 seq, len 52-56, H=128 | 1.042x | training | 23.3178 | 101.5461 | 94.4039 | 4.35x | 4.05x | `PASS` |
| 2 layers, both directions: 28 seq, len 52-56, H=256 | 1.042x | inference | 17.3066 | 39.2603 | 42.3134 | 2.27x | 2.44x | `PASS` |
| 2 layers, both directions: 28 seq, len 52-56, H=256 | 1.042x | training | 78.0715 | 177.6954 | 148.4944 | 2.28x | 1.90x | `PASS` |
| 2 layers: 28 seq, len 52-56, H=128 | 1.042x | inference | 1.8950 | 10.1256 | 9.7368 | 5.34x | 5.14x | `PASS` |
| 2 layers: 28 seq, len 52-56, H=128 | 1.042x | training | 9.8244 | 53.6142 | 46.2540 | 5.46x | 4.71x | `PASS` |
| 2 layers: 28 seq, len 52-56, H=256 | 1.042x | inference | 6.6660 | 19.2268 | 20.5392 | 2.88x | 3.08x | `PASS` |
| 2 layers: 28 seq, len 52-56, H=256 | 1.042x | training | 28.7939 | 81.9273 | 70.0816 | 2.85x | 2.43x | `PASS` |
| 1 layer, both directions: 18 seq, len 16-17, H=32 | 1.023x | inference | 0.3020 | 1.8814 | 1.7600 | 6.23x | 5.83x | `PASS` |
| 1 layer, both directions: 18 seq, len 16-17, H=32 | 1.023x | training | 1.0449 | 9.1173 | 8.4617 | 8.73x | 8.10x | `PASS` |
| 1 layer, both directions: 18 seq, len 16-17, H=128 | 1.023x | inference | 0.7594 | 2.6147 | 2.4686 | 3.44x | 3.25x | `PASS` |
| 1 layer, both directions: 18 seq, len 16-17, H=128 | 1.023x | training | 2.7905 | 12.5030 | 11.2188 | 4.48x | 4.02x | `PASS` |
| 1 layer, both directions: 18 seq, len 16-17, H=256 | 1.023x | inference | 2.1768 | 4.5990 | 4.7779 | 2.11x | 2.19x | `PASS` |
| 1 layer, both directions: 18 seq, len 16-17, H=256 | 1.023x | training | 6.7529 | 18.6636 | 16.7674 | 2.76x | 2.48x | `PASS` |
| 2 layers, both directions: 18 seq, len 16-17, H=64 | 1.023x | inference | 0.7828 | 3.9087 | 3.7549 | 4.99x | 4.80x | `PASS` |
| 2 layers, both directions: 18 seq, len 16-17, H=64 | 1.023x | training | 4.0244 | 21.2135 | 17.8235 | 5.27x | 4.43x | `PASS` |
| 2 layers, both directions: 18 seq, len 16-17, H=256 | 1.023x | inference | 5.8233 | 10.1619 | 9.3996 | 1.75x | 1.61x | `PASS` |
| 2 layers, both directions: 18 seq, len 16-17, H=256 | 1.023x | training | 19.2890 | 40.7850 | 39.5722 | 2.11x | 2.05x | `PASS` |
| 1 layer, both directions: 44 seq, len 20-85, H=64 | 1.701x | inference | 1.3255 | 12.6516 | 13.2932 | 9.54x | 10.03x | `PASS` |
| 1 layer, both directions: 44 seq, len 20-85, H=64 | 1.701x | training | 5.5376 | 61.5165 | 55.2383 | 11.11x | 9.98x | `PASS` |
| 1 layer, both directions: 44 seq, len 20-85, H=256 | 1.701x | inference | 9.8062 | 30.2007 | 46.0708 | 3.08x | 4.70x | `PASS` |
| 1 layer, both directions: 44 seq, len 20-85, H=256 | 1.701x | training | 52.3073 | 143.1846 | 152.9247 | 2.74x | 2.92x | `PASS` |
| 3 layers, dropout: 44 seq, len 20-85, H=128 | 1.701x | inference | 3.9261 | 24.1270 | 28.5289 | 6.15x | 7.27x | `PASS` |
| 3 layers, dropout: 44 seq, len 20-85, H=128 | 1.701x | training | 28.2454 | 146.6371 | 158.0897 | 5.19x | 5.60x | `PASS` |
| 3 layers, dropout: 44 seq, len 20-85, H=256 | 1.701x | inference | 16.8531 | 61.8200 | 93.0028 | 3.67x | 5.52x | `PASS` |
| 3 layers, dropout: 44 seq, len 20-85, H=256 | 1.701x | training | 95.0330 | 291.4144 | 361.4901 | 3.07x | 3.80x | `PASS` |
| 2 layers, both directions, dropout: 44 seq, len 20-85, H=32 | 1.701x | inference | 1.3226 | 19.6847 | 17.9398 | 14.88x | 13.56x | `PASS` |
| 2 layers, both directions, dropout: 44 seq, len 20-85, H=32 | 1.701x | training | 7.2776 | 105.3389 | 98.4904 | 14.47x | 13.53x | `PASS` |
| 2 layers, both directions, dropout: 44 seq, len 20-85, H=128 | 1.701x | inference | 6.6413 | 32.3655 | 42.3717 | 4.87x | 6.38x | `PASS` |
| 2 layers, both directions, dropout: 44 seq, len 20-85, H=128 | 1.701x | training | 37.4967 | 169.5595 | 193.1056 | 4.52x | 5.15x | `PASS` |
| 2 layers, both directions, dropout: 44 seq, len 20-85, H=256 | 1.701x | inference | 24.1458 | 59.5573 | 92.7311 | 2.47x | 3.84x | `PASS` |
| 2 layers, both directions, dropout: 44 seq, len 20-85, H=256 | 1.701x | training | 118.8192 | 287.5674 | 358.1165 | 2.42x | 3.01x | `PASS` |
| 2 layers, both directions: 72 seq, len 3-95, mostly short, H=64 | 2.740x | inference | 2.7090 | 24.3654 | 36.0634 | 8.99x | 13.31x | `PASS` |
| 2 layers, both directions: 72 seq, len 3-95, mostly short, H=64 | 2.740x | training | 14.0370 | 142.7103 | 167.3751 | 10.17x | 11.92x | `PASS` |
| 2 layers, both directions: 72 seq, len 3-95, mostly short, H=256 | 2.740x | inference | 26.9431 | 69.9830 | 148.8770 | 2.60x | 5.53x | `PASS` |
| 2 layers, both directions: 72 seq, len 3-95, mostly short, H=256 | 2.740x | training | 117.1727 | 311.1673 | 526.6429 | 2.66x | 4.49x | `PASS` |
| 2 layers: 72 seq, len 3-95, mostly short, H=32 | 2.740x | inference | 0.4610 | 9.6058 | 10.7580 | 20.84x | 23.34x | `PASS` |
| 2 layers: 72 seq, len 3-95, mostly short, H=32 | 2.740x | training | 2.5334 | 60.2299 | 58.3958 | 23.77x | 23.05x | `PASS` |
| 2 layers: 72 seq, len 3-95, mostly short, H=128 | 2.740x | inference | 2.9486 | 15.8426 | 30.5929 | 5.37x | 10.38x | `PASS` |
| 2 layers: 72 seq, len 3-95, mostly short, H=128 | 2.740x | training | 14.2024 | 92.7980 | 120.9408 | 6.53x | 8.52x | `PASS` |
| 2 layers: 100 seq, len 34-78, H=64 | 1.425x | inference | 1.5648 | 14.2134 | 16.4651 | 9.08x | 10.52x | `PASS` |
| 2 layers: 100 seq, len 34-78, H=64 | 1.425x | training | 10.3831 | 73.5037 | 68.5082 | 7.08x | 6.60x | `PASS` |
| 2 layers: 100 seq, len 34-78, H=256 | 1.425x | inference | 19.2566 | 52.3952 | 69.6276 | 2.72x | 3.62x | `PASS` |
| 2 layers: 100 seq, len 34-78, H=256 | 1.425x | training | 84.4454 | 411.4170 | 232.6663 | 4.87x | 2.76x | `PASS` |
| 1 layer, both directions: 100 seq, len 34-78, H=128 | 1.425x | inference | 5.4635 | 25.1990 | 35.3657 | 4.61x | 6.47x | `PASS` |
| 1 layer, both directions: 100 seq, len 34-78, H=128 | 1.425x | training | 29.7781 | 121.7523 | 118.8195 | 4.09x | 3.99x | `PASS` |

`GATE PASSED`: 50 of 50 target rows reached 1.3x over PyTorch's packed route.

Against padded PyTorch, not part of the gate: 50 of 50 rows reached 1.3x, and in 0 padding was faster than alrust. Range 1.61x to 23.34x.
<!-- gru-stacked:end -->

### Dense LSTM input, inference on 1 to 4 sequences

**Status, 2026-12-20: `GATE PASSED` in the second attempt**, 41 of 41 rows. The first attempt, with a hidden size up to
512, was `NOT PASSED`; it is kept below.

The margin is thinner than for packed input: median 2.0x, and the lowest row (`B=4 T=25 H=64`) reached 1.31x, so it may
fall below 1.30x in another run. Right after a PyTorch operation the gain is 1.34x to 1.87x.

The [first LSTM gate of all](#phase-2--one-layer-lstm-gate) was missed by small dense batches with H=256. The reason and the
idea are in [RESEARCH_LOG.md](RESEARCH_LOG.md#r2-dense-lstm): the threads now share every time step of a sequence. The
recurrence alone became 4.17x faster with 4 threads than with one, `VERIFIED (local)` 2026-12-20.

**Rule** (`alrust.router.use_rust_dense_lstm`): LSTM only, no gradients, 1 to 4 sequences of equal length, hidden size 64
to 256, `float32`, AVX2. Training, larger dense batches and the dense GRU stay in PyTorch.

**Second gate**, fixed before its first run on the reference machine; one miss and it is not passed:

1. 37 rows, all with new shapes, at least 1.30x faster than the fastest of `nn.LSTM` and `torch.compile`.
2. 4 rows right after a parallel PyTorch operation must not be slower than PyTorch. Its threads keep spinning on the
   cores for a while, and here every thread waits for the slowest one.

Three rows outside the rule reached 1.55x to 1.74x (6 sequences; H=384 with one sequence). In the first attempt 8
sequences with H=256 reached only 0.62x, so the rule stays at 4.

<!-- lstm-dense:begin -->
**VERIFIED (local)** 2026-12-20 22:01, `python python/benchmarks/bench_dense.py --update-benchmarks`. Windows-10-10.0.19045-SP0, AMD64 Family 25 Model 33 Stepping 0, AuthenticAMD, Python 3.12.10, PyTorch 2.14.1+cu126, 8 threads each, inference, median ms per call.

| Shape | `alrust` (ms) | `nn.LSTM` (ms) | `torch.compile` (ms) | Speedup | Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| B=1 T=2 H=128 | 0.0802 | 0.1874 | 0.2212 | 2.34x | `PASS` (needs 1.3x) |
| B=1 T=2 H=256 | 0.1356 | 0.2257 | 0.2596 | 1.66x | `PASS` (needs 1.3x) |
| B=1 T=10 H=64 | 0.0783 | 0.1813 | 0.2043 | 2.32x | `PASS` (needs 1.3x) |
| B=1 T=10 H=96 | 0.0980 | 0.2103 | 0.2362 | 2.15x | `PASS` (needs 1.3x) |
| B=1 T=10 H=128 | 0.1359 | 0.2196 | 0.2458 | 1.62x | `PASS` (needs 1.3x) |
| B=1 T=10 H=192 | 0.1407 | 0.2579 | 0.2805 | 1.83x | `PASS` (needs 1.3x) |
| B=1 T=10 H=256 | 0.1486 | 0.3099 | 0.3438 | 2.09x | `PASS` (needs 1.3x) |
| B=1 T=30 H=80 | 0.1473 | 0.2618 | 0.3063 | 1.78x | `PASS` (needs 1.3x) |
| B=1 T=30 H=128 | 0.1562 | 0.3112 | 0.3306 | 1.99x | `PASS` (needs 1.3x) |
| B=1 T=30 H=256 | 0.2374 | 0.5093 | 0.5236 | 2.15x | `PASS` (needs 1.3x) |
| B=1 T=200 H=64 | 0.2248 | 0.6215 | 0.6796 | 2.76x | `PASS` (needs 1.3x) |
| B=1 T=200 H=128 | 0.3598 | 1.0685 | 1.1461 | 2.97x | `PASS` (needs 1.3x) |
| B=1 T=200 H=256 | 0.8650 | 2.1464 | 2.1152 | 2.45x | `PASS` (needs 1.3x) |
| B=2 T=1 H=256 | 0.1357 | 0.2235 | 0.2514 | 1.65x | `PASS` (needs 1.3x) |
| B=2 T=14 H=64 | 0.1044 | 0.2419 | 0.2661 | 2.32x | `PASS` (needs 1.3x) |
| B=2 T=14 H=128 | 0.1528 | 0.2737 | 0.2961 | 1.79x | `PASS` (needs 1.3x) |
| B=2 T=14 H=224 | 0.2122 | 0.4140 | 0.4577 | 1.95x | `PASS` (needs 1.3x) |
| B=2 T=60 H=128 | 0.2364 | 0.6163 | 0.6455 | 2.61x | `PASS` (needs 1.3x) |
| B=2 T=60 H=256 | 0.4798 | 1.1052 | 1.1326 | 2.30x | `PASS` (needs 1.3x) |
| B=3 T=8 H=128 | 0.1459 | 0.2346 | 0.2740 | 1.61x | `PASS` (needs 1.3x) |
| B=3 T=8 H=256 | 0.1786 | 0.3389 | 0.3670 | 1.90x | `PASS` (needs 1.3x) |
| B=3 T=100 H=64 | 0.2512 | 0.6363 | 0.6522 | 2.53x | `PASS` (needs 1.3x) |
| B=3 T=100 H=192 | 0.8231 | 1.3202 | 1.3430 | 1.60x | `PASS` (needs 1.3x) |
| B=3 T=100 H=256 | 1.1160 | 1.8683 | 1.8726 | 1.67x | `PASS` (needs 1.3x) |
| B=4 T=3 H=128 | 0.1533 | 0.2138 | 0.2436 | 1.39x | `PASS` (needs 1.3x) |
| B=4 T=3 H=256 | 0.1488 | 0.2655 | 0.2988 | 1.78x | `PASS` (needs 1.3x) |
| B=4 T=25 H=64 | 0.2271 | 0.2981 | 0.3337 | 1.31x | `PASS` (needs 1.3x) |
| B=4 T=25 H=128 | 0.2066 | 0.4181 | 0.4708 | 2.02x | `PASS` (needs 1.3x) |
| B=4 T=25 H=256 | 0.4382 | 0.6972 | 0.6956 | 1.59x | `PASS` (needs 1.3x) |
| B=4 T=120 H=96 | 0.3449 | 0.9203 | 0.9540 | 2.67x | `PASS` (needs 1.3x) |
| B=4 T=120 H=256 | 1.3062 | 2.3878 | 2.3673 | 1.81x | `PASS` (needs 1.3x) |
| B=1 T=50 H=128 I=40 | 0.1578 | 0.4041 | 0.4177 | 2.56x | `PASS` (needs 1.3x) |
| B=2 T=33 H=256 I=512 | 0.3771 | 0.8485 | 0.8891 | 2.25x | `PASS` (needs 1.3x) |
| B=1 T=18 H=64, 2 layers, both directions | 0.3243 | 0.6883 | 0.7598 | 2.12x | `PASS` (needs 1.3x) |
| B=1 T=18 H=256, 2 layers, both directions | 0.6806 | 1.6195 | 1.6059 | 2.36x | `PASS` (needs 1.3x) |
| B=3 T=22 H=128, 3 layers | 0.4046 | 0.9155 | 0.8993 | 2.22x | `PASS` (needs 1.3x) |
| B=4 T=16 H=256, both directions | 0.5478 | 0.9598 | 1.0035 | 1.75x | `PASS` (needs 1.3x) |
| B=6 T=25 H=128 | 0.2370 | 0.4110 | 0.4143 | 1.73x | outside the rule |
| B=6 T=25 H=256 | 0.5100 | 0.7898 | 0.8213 | 1.55x | outside the rule |
| B=1 T=30 H=384 | 0.4989 | 0.8733 | 0.8674 | 1.74x | outside the rule |
| B=1 T=10 H=128, right after a PyTorch op | 0.1836 | 0.2458 | — | 1.34x | `PASS` (needs 1.0x) |
| B=1 T=30 H=256, right after a PyTorch op | 0.2818 | 0.5257 | — | 1.87x | `PASS` (needs 1.0x) |
| B=2 T=14 H=128, right after a PyTorch op | 0.1750 | 0.2518 | — | 1.44x | `PASS` (needs 1.0x) |
| B=4 T=25 H=256, right after a PyTorch op | 0.4707 | 0.6715 | — | 1.43x | `PASS` (needs 1.0x) |

`GATE PASSED`: 41 of 41 rows reached what they need.
<!-- lstm-dense:end -->

#### First attempt, hidden size up to 512

Same two conditions, 33 and 3 rows, and a rule that went up to H=512. The three misses have H=384 or 512 and 3 or 4
sequences: there the weights of one thread (576 KB and 1 MB) no longer fit into its 512 KB L2 cache, while PyTorch becomes
more efficient. The rule was narrowed to H=256 (256 KB per thread) after seeing this table. Calls between about 1 and 4
million multiply-adds, such as `B=1 T=24 H=128` here, ran on one thread; since then they are split as well.

**VERIFIED (local)** 2026-12-20 20:50, `python python/benchmarks/bench_dense.py --update-benchmarks`. Windows-10-10.0.19045-SP0, AMD64 Family 25 Model 33 Stepping 0, AuthenticAMD, Python 3.12.10, PyTorch 2.14.1+cu126, 8 threads each, inference, median ms per call.

| Shape | `alrust` (ms) | `nn.LSTM` (ms) | `torch.compile` (ms) | Speedup | Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| B=1 T=1 H=96 | 0.0678 | 0.1959 | 0.2421 | 2.89x | `PASS` (needs 1.3x) |
| B=1 T=1 H=200 | 0.1070 | 0.2849 | 0.3095 | 2.66x | `PASS` (needs 1.3x) |
| B=1 T=1 H=320 | 0.1099 | 0.2771 | 0.3028 | 2.52x | `PASS` (needs 1.3x) |
| B=1 T=1 H=512 | 0.1934 | 0.4976 | 0.5153 | 2.57x | `PASS` (needs 1.3x) |
| B=1 T=6 H=128 | 0.0994 | 0.2384 | 0.2551 | 2.40x | `PASS` (needs 1.3x) |
| B=1 T=6 H=256 | 0.2238 | 0.3210 | 0.3466 | 1.43x | `PASS` (needs 1.3x) |
| B=1 T=6 H=512 | 0.2501 | 0.6194 | 0.6689 | 2.48x | `PASS` (needs 1.3x) |
| B=1 T=24 H=64 | 0.1009 | 0.2388 | 0.2865 | 2.37x | `PASS` (needs 1.3x) |
| B=1 T=24 H=128 | 0.2424 | 0.3179 | 0.3529 | 1.31x | `PASS` (needs 1.3x) |
| B=1 T=24 H=256 | 0.2435 | 0.5035 | 0.5203 | 2.07x | `PASS` (needs 1.3x) |
| B=1 T=24 H=384 | 0.3989 | 0.7561 | 0.7931 | 1.90x | `PASS` (needs 1.3x) |
| B=1 T=24 H=512 | 0.6875 | 1.3025 | 1.2142 | 1.77x | `PASS` (needs 1.3x) |
| B=1 T=150 H=64 | 0.1999 | 0.5505 | 0.6355 | 2.75x | `PASS` (needs 1.3x) |
| B=1 T=150 H=128 | 0.3444 | 0.9210 | 1.0426 | 2.67x | `PASS` (needs 1.3x) |
| B=1 T=150 H=256 | 0.9521 | 1.9133 | 1.9559 | 2.01x | `PASS` (needs 1.3x) |
| B=1 T=150 H=512 | 3.8059 | 5.4474 | 5.5598 | 1.43x | `PASS` (needs 1.3x) |
| B=2 T=20 H=128 | 0.1763 | 0.3876 | 0.4026 | 2.20x | `PASS` (needs 1.3x) |
| B=2 T=20 H=256 | 0.2915 | 0.5968 | 0.6395 | 2.05x | `PASS` (needs 1.3x) |
| B=2 T=20 H=512 | 0.7712 | 1.3116 | 1.3242 | 1.70x | `PASS` (needs 1.3x) |
| B=3 T=45 H=64 | 0.1835 | 0.4310 | 0.4824 | 2.35x | `PASS` (needs 1.3x) |
| B=3 T=45 H=256 | 0.7248 | 1.0898 | 1.1608 | 1.50x | `PASS` (needs 1.3x) |
| B=3 T=45 H=384 | 1.3858 | 1.8179 | 1.7797 | 1.28x | `BELOW GATE` (needs 1.3x) |
| B=4 T=12 H=128 | 0.1920 | 0.3107 | 0.3693 | 1.62x | `PASS` (needs 1.3x) |
| B=4 T=12 H=256 | 0.3186 | 0.5177 | 0.5327 | 1.63x | `PASS` (needs 1.3x) |
| B=4 T=12 H=512 | 0.8087 | 1.0903 | 1.0324 | 1.28x | `BELOW GATE` (needs 1.3x) |
| B=4 T=80 H=64 | 0.2903 | 0.6407 | 0.6821 | 2.21x | `PASS` (needs 1.3x) |
| B=4 T=80 H=128 | 0.5037 | 0.8482 | 0.8892 | 1.68x | `PASS` (needs 1.3x) |
| B=4 T=80 H=256 | 1.2003 | 1.9827 | 2.0332 | 1.65x | `PASS` (needs 1.3x) |
| B=4 T=80 H=512 | 4.7699 | 5.5707 | 5.3382 | 1.12x | `BELOW GATE` (needs 1.3x) |
| B=1 T=36 H=256 I=80 | 0.2906 | 0.6651 | 0.6699 | 2.29x | `PASS` (needs 1.3x) |
| B=1 T=40 H=128, 2 layers, both directions | 0.8381 | 1.9312 | 1.5566 | 1.86x | `PASS` (needs 1.3x) |
| B=1 T=40 H=256, 2 layers, both directions | 1.4532 | 2.9769 | 2.8051 | 1.93x | `PASS` (needs 1.3x) |
| B=2 T=28 H=256, 3 layers | 1.1636 | 1.9048 | 1.9675 | 1.64x | `PASS` (needs 1.3x) |
| B=8 T=24 H=128 | 0.4323 | 0.5447 | 0.5555 | 1.26x | outside the rule |
| B=8 T=24 H=256 | 1.5927 | 0.9864 | 1.0478 | 0.62x | outside the rule |
| B=1 T=24 H=128, right after a PyTorch op | 0.2607 | 0.3731 | — | 1.43x | `PASS` (needs 1.0x) |
| B=1 T=24 H=256, right after a PyTorch op | 0.3104 | 0.5489 | — | 1.77x | `PASS` (needs 1.0x) |
| B=4 T=12 H=256, right after a PyTorch op | 0.3236 | 0.4688 | — | 1.45x | `PASS` (needs 1.0x) |

`GATE NOT PASSED`: 33 of 36 rows reached what they need.
- B=3 T=45 H=384: 1.28x
- B=4 T=12 H=512: 1.28x
- B=4 T=80 H=512: 1.12x

### Earlier gate, against padding

History, measured on 2026-12-20 with an earlier version of `bench_gated.py`. Target: at least 1.30x against the
fastest of packed, padded and compiled PyTorch in 32 rows per model, for batches of at least 16 sequences where
padding would add half or more (1.7 times the size above H=128).

| Model | Gate | Decision that day |
| :--- | :--- | :--- |
| LSTM | `GATE NOT PASSED`, 31 of 32. The miss: 16 sequences of length 5 to 50, H=256, inference, 1.25x | H above 128 went to PyTorch. The 22 rows up to H=128 all passed |
| GRU | `GATE PASSED`, 32 of 32 | Adopted as tested |

#### LSTM, against padding

<!-- lstm-variable:begin -->
**VERIFIED (local)** 2026-12-20 15:12, `python python/benchmarks/bench_gated.py --update-benchmarks`. Windows-10-10.0.19045-SP0, AMD64 Family 25 Model 33 Stepping 0, AuthenticAMD, Python 3.12.10, PyTorch 2.14.1+cu126, 8 threads each, median ms per call.

| Shape | Padding | Mode | `alrust` (ms) | PyTorch packed (ms) | PyTorch padded (ms) | padded + `torch.compile` (ms) | Speedup | Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 32 seq, len 32-96, H=32 | 1.50x | inference | 0.5477 | 5.4911 | 0.8140 | 0.8776 | 1.49x | `PASS` |
| 32 seq, len 32-96, H=32 | 1.50x | training | 1.7471 | 32.8160 | 3.0921 | 3.1463 | 1.77x | `PASS` |
| 32 seq, len 32-96, H=64 | 1.50x | inference | 0.9941 | 6.6310 | 1.4046 | 1.4294 | 1.41x | `PASS` |
| 32 seq, len 32-96, H=64 | 1.50x | training | 2.9644 | 36.8199 | 5.1408 | 5.3536 | 1.73x | `PASS` |
| 32 seq, len 32-96, H=128 | 1.50x | inference | 2.2581 | 9.8847 | 3.3169 | 3.3326 | 1.47x | `PASS` |
| 32 seq, len 32-96, H=128 | 1.50x | training | 8.1895 | 51.9324 | 12.1685 | 12.1489 | 1.48x | `PASS` |
| 16 seq, len 5-50, H=32 | 1.82x | inference | 0.2215 | 2.3743 | 0.4579 | 0.4538 | 2.05x | `PASS` |
| 16 seq, len 5-50, H=32 | 1.82x | training | 0.7270 | 15.9265 | 1.3728 | 1.3988 | 1.89x | `PASS` |
| 16 seq, len 5-50, H=64 | 1.82x | inference | 0.2942 | 2.4830 | 0.5601 | 0.6139 | 1.90x | `PASS` |
| 16 seq, len 5-50, H=64 | 1.82x | training | 0.9303 | 17.0743 | 2.3553 | 2.4255 | 2.53x | `PASS` |
| 16 seq, len 5-50, H=128 | 1.82x | inference | 0.6799 | 4.8699 | 1.2071 | 1.2008 | 1.77x | `PASS` |
| 16 seq, len 5-50, H=128 | 1.82x | training | 1.9336 | 20.9261 | 3.8416 | 3.6816 | 1.90x | `PASS` |
| 16 seq, len 5-50, H=256 | 1.82x | inference | 2.3157 | 5.9034 | 2.8965 | 2.9047 | 1.25x | `BELOW GATE` |
| 16 seq, len 5-50, H=256 | 1.82x | training | 6.7173 | 26.2070 | 10.0098 | 9.8632 | 1.47x | `PASS` |
| 64 seq, len 3-60, mostly short, H=64 | 2.71x | inference | 0.7261 | 4.5186 | 1.4634 | 1.5509 | 2.02x | `PASS` |
| 64 seq, len 3-60, mostly short, H=64 | 2.71x | training | 2.2081 | 23.8836 | 5.2657 | 5.3112 | 2.38x | `PASS` |
| 64 seq, len 3-60, mostly short, H=128 | 2.71x | inference | 1.5648 | 6.8923 | 4.0124 | 3.9643 | 2.53x | `PASS` |
| 64 seq, len 3-60, mostly short, H=128 | 2.71x | training | 5.2042 | 30.5074 | 13.7504 | 13.3693 | 2.57x | `PASS` |
| 64 seq, len 3-60, mostly short, H=256 | 2.71x | inference | 5.6115 | 14.6281 | 12.7463 | 12.6661 | 2.26x | `PASS` |
| 64 seq, len 3-60, mostly short, H=256 | 2.71x | training | 17.4015 | 52.3053 | 46.0631 | 47.0732 | 2.65x | `PASS` |
| 128 seq, len 1-200, H=64 | 1.99x | inference | 4.8315 | 23.6985 | 8.8769 | 8.8914 | 1.84x | `PASS` |
| 128 seq, len 1-200, H=64 | 1.99x | training | 17.1302 | 201.3943 | 36.8541 | 37.7485 | 2.15x | `PASS` |
| 128 seq, len 1-200, H=256 | 1.99x | inference | 39.2798 | 90.1461 | 81.2084 | 79.4663 | 2.02x | `PASS` |
| 128 seq, len 1-200, H=256 | 1.99x | training | 112.2293 | 2382.6152 | 261.8101 | 257.8837 | 2.30x | `PASS` |
| 24 seq, 4 of 96 and 20 of 12, H=128 | 3.69x | inference | 1.2880 | 6.1553 | 2.4784 | 2.5254 | 1.92x | `PASS` |
| 24 seq, 4 of 96 and 20 of 12, H=128 | 3.69x | training | 3.5424 | 30.0609 | 8.2315 | 8.2292 | 2.32x | `PASS` |
| 24 seq, 4 of 96 and 20 of 12, H=256 | 3.69x | inference | 4.0296 | 8.8924 | 7.5108 | 7.4576 | 1.85x | `PASS` |
| 24 seq, 4 of 96 and 20 of 12, H=256 | 3.69x | training | 10.7922 | 43.4183 | 25.8482 | 27.2150 | 2.40x | `PASS` |
| 32 seq, len 13-80, H=256 | 1.72x | inference | 5.6279 | 12.9005 | 8.2479 | 8.1920 | 1.46x | `PASS` |
| 32 seq, len 13-80, H=256 | 1.72x | training | 18.4949 | 55.4394 | 30.3526 | 30.1180 | 1.63x | `PASS` |
| 32 seq, len 10-80, I=300, H=128 | 1.78x | inference | 2.3814 | 8.8314 | 3.8634 | 3.9120 | 1.62x | `PASS` |
| 32 seq, len 10-80, I=300, H=128 | 1.78x | training | 6.8535 | 38.3492 | 13.4976 | 13.4238 | 1.96x | `PASS` |
| 64 seq, len 3-60, mostly short, H=128, packing included | 2.71x | inference | 1.8392 | 6.7591 | 3.8362 | — | 2.09x | information |
| 32 seq, len 58-64, H=128, outside the rule, Rust forced | 1.05x | inference | 1.8713 | 7.7027 | 2.2583 | — | 1.21x | information |

`GATE NOT PASSED`: 31 of 32 target rows reached 1.3x.
- 16 seq, len 5-50, H=256, inference: 1.25x
<!-- lstm-variable:end -->

#### GRU, against padding

<!-- gru-variable:begin -->
**VERIFIED (local)** 2026-12-20 15:14, `python python/benchmarks/bench_gated.py --update-benchmarks`. Windows-10-10.0.19045-SP0, AMD64 Family 25 Model 33 Stepping 0, AuthenticAMD, Python 3.12.10, PyTorch 2.14.1+cu126, 8 threads each, median ms per call.

| Shape | Padding | Mode | `alrust` (ms) | PyTorch packed (ms) | PyTorch padded (ms) | padded + `torch.compile` (ms) | Speedup | Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 32 seq, len 32-96, H=32 | 1.50x | inference | 0.2684 | 4.6315 | 4.7592 | 4.5454 | 16.93x | `PASS` |
| 32 seq, len 32-96, H=32 | 1.50x | training | 1.2156 | 25.9611 | 23.6437 | 23.4261 | 19.27x | `PASS` |
| 32 seq, len 32-96, H=64 | 1.50x | inference | 0.5047 | 5.2402 | 5.4718 | 6.0573 | 10.38x | `PASS` |
| 32 seq, len 32-96, H=64 | 1.50x | training | 2.5099 | 33.7412 | 29.0779 | 28.2850 | 11.27x | `PASS` |
| 32 seq, len 32-96, H=128 | 1.50x | inference | 1.4317 | 7.8903 | 9.4155 | 9.0883 | 5.51x | `PASS` |
| 32 seq, len 32-96, H=128 | 1.50x | training | 6.4535 | 42.4067 | 37.6060 | 38.4949 | 5.83x | `PASS` |
| 16 seq, len 5-50, H=32 | 1.82x | inference | 0.1802 | 2.2072 | 2.1724 | 2.1618 | 12.00x | `PASS` |
| 16 seq, len 5-50, H=32 | 1.82x | training | 0.6286 | 14.3350 | 11.8405 | 12.8784 | 18.84x | `PASS` |
| 16 seq, len 5-50, H=64 | 1.82x | inference | 0.2492 | 2.4984 | 2.7388 | 2.6943 | 10.02x | `PASS` |
| 16 seq, len 5-50, H=64 | 1.82x | training | 0.8999 | 16.2897 | 14.5651 | 15.4305 | 16.19x | `PASS` |
| 16 seq, len 5-50, H=128 | 1.82x | inference | 0.4257 | 3.0033 | 3.1476 | 3.2399 | 7.05x | `PASS` |
| 16 seq, len 5-50, H=128 | 1.82x | training | 1.6250 | 17.2967 | 15.7302 | 15.2761 | 9.40x | `PASS` |
| 16 seq, len 5-50, H=256 | 1.82x | inference | 1.2282 | 4.6263 | 5.5745 | 6.0832 | 3.77x | `PASS` |
| 16 seq, len 5-50, H=256 | 1.82x | training | 4.5232 | 22.2905 | 22.6687 | 22.3556 | 4.93x | `PASS` |
| 64 seq, len 3-60, mostly short, H=64 | 2.71x | inference | 0.3567 | 3.6771 | 4.9286 | 4.8108 | 10.31x | `PASS` |
| 64 seq, len 3-60, mostly short, H=64 | 2.71x | training | 1.8679 | 21.8659 | 23.9895 | 23.1631 | 11.71x | `PASS` |
| 64 seq, len 3-60, mostly short, H=128 | 2.71x | inference | 0.9467 | 5.1537 | 7.7873 | 7.9458 | 5.44x | `PASS` |
| 64 seq, len 3-60, mostly short, H=128 | 2.71x | training | 4.3206 | 24.7980 | 33.1101 | 30.5499 | 5.74x | `PASS` |
| 64 seq, len 3-60, mostly short, H=256 | 2.71x | inference | 3.1807 | 8.7953 | 17.9154 | 17.8665 | 2.77x | `PASS` |
| 64 seq, len 3-60, mostly short, H=256 | 2.71x | training | 13.4476 | 39.7728 | 62.6494 | 60.4838 | 2.96x | `PASS` |
| 128 seq, len 1-200, H=64 | 1.99x | inference | 1.8119 | 18.1016 | 26.8126 | 27.2210 | 9.99x | `PASS` |
| 128 seq, len 1-200, H=64 | 1.99x | training | 11.6438 | 118.5700 | 100.3898 | 103.0583 | 8.62x | `PASS` |
| 128 seq, len 1-200, H=256 | 1.99x | inference | 23.4790 | 65.7378 | 124.6551 | 124.3544 | 2.80x | `PASS` |
| 128 seq, len 1-200, H=256 | 1.99x | training | 93.1678 | 1792.8767 | 436.8828 | 395.3371 | 4.24x | `PASS` |
| 24 seq, 4 of 96 and 20 of 12, H=128 | 3.69x | inference | 1.0963 | 5.8787 | 8.1586 | 8.8246 | 5.36x | `PASS` |
| 24 seq, 4 of 96 and 20 of 12, H=128 | 3.69x | training | 2.8302 | 35.4365 | 39.3733 | 39.5506 | 12.52x | `PASS` |
| 24 seq, 4 of 96 and 20 of 12, H=256 | 3.69x | inference | 3.6611 | 8.2349 | 15.2779 | 15.4066 | 2.25x | `PASS` |
| 24 seq, 4 of 96 and 20 of 12, H=256 | 3.69x | training | 10.1879 | 46.2786 | 56.6260 | 58.6777 | 4.54x | `PASS` |
| 32 seq, len 13-80, H=256 | 1.72x | inference | 4.8507 | 13.3725 | 16.8187 | 18.0078 | 2.76x | `PASS` |
| 32 seq, len 13-80, H=256 | 1.72x | training | 16.6118 | 53.3984 | 67.5839 | 66.5577 | 3.21x | `PASS` |
| 32 seq, len 10-80, I=300, H=128 | 1.78x | inference | 1.9898 | 7.8953 | 9.6620 | 10.2194 | 3.97x | `PASS` |
| 32 seq, len 10-80, I=300, H=128 | 1.78x | training | 6.9046 | 39.3472 | 39.0636 | 38.1326 | 5.52x | `PASS` |
| 64 seq, len 3-60, mostly short, H=128, packing included | 2.71x | inference | 1.3391 | 6.2251 | 9.0297 | — | 4.65x | information |
| 32 seq, len 58-64, H=128, outside the rule, Rust forced | 1.05x | inference | 1.0951 | 6.0218 | 6.0859 | — | 5.50x | information |

`GATE PASSED`: 32 of 32 target rows reached 1.3x.
<!-- gru-variable:end -->

---

## B1 — layers with an element-wise time loop

`MinGRU`, `MinLSTM`, `QRNN`, `RGLRU`, `LRU`, `IndRNN` and `SRU` (`alrust.nn`). The rule was fixed before any gate
measurement: see [DECISIONS.md, Batch B1](DECISIONS.md#batch-b1-layers-with-an-element-wise-time-loop). 60 rows per layer,
against the faster of the PyTorch loop and that loop under `torch.compile`. The decision uses the
[tiered gate](DECISIONS.md#batch-b1-tiered-gate), fixed before the gate run: 50 timed runs per contender, s = min(p50, p95
speedup), a significant win, and then `HERO` (s >= 1.30), `ADOPT` (1.15 to 1.29), `CANDIDATE_LOW_MARGIN` (1.02 to 1.14) or
`DELEGATE`. Only `HERO` rows may be quoted as headline numbers. The original rule (1.30x in all 60 rows) is reported beside it.

**Status: gate run on the reference machine, `VERIFIED (local)`, 2026-12-22.** All 7 layers passed gradcheck and the
Rust-against-PyTorch check. 416 rows `HERO`, 3 `ADOPT`, 0 `CANDIDATE_LOW_MARGIN`, 1 `DELEGATE`.

**Read with two limits:**

- `torch.compile` was not available on the reference machine (`InvalidCxxCompiler: Compiler: cl is not found`, no MSVC).
  The 168 dense rows with at most 128 steps were therefore compared with the PyTorch loop only, and the `torch.compile`
  column is empty. The script's summary line said `compile baseline: yes` because it reported the setting, not the
  result; it now reports what happened.
- The one `DELEGATE` row (MinLSTM, packed `T=16, B=8, H=64`, inference) wins clearly on p50 (2.58x, lower bound 2.54) but
  not significantly on p95: one of its 50 Rust runs took 1.13 ms against about 0.20 ms for the rest.

**Routing** ([DECISIONS.md, "Batch B1, routing"](DECISIONS.md#batch-b1-routing)): Rust on AVX2 CPUs for `float32`, hidden
size up to 256 and up to 64 sequences, for packed input and for dense input with at least 256 steps; MinLSTM keeps short,
narrow, small-batch packed inference in PyTorch. Of the 420 gate rows that is 251 in Rust (250 `HERO`, 1 `ADOPT`) and
169 in PyTorch (the 168 dense rows without a `torch.compile` comparison, and the `DELEGATE` row). Every other shape,
`float64` and every other CPU run the PyTorch loop.

### Gate (reference machine)

<!-- b1-scan:begin -->
Gate run. **VERIFIED (local)** 2026-12-22 12:57, `python python/benchmarks/bench_b1_scan.py --update-benchmarks`. Windows-10-10.0.19045-SP0, AMD64 Family 25 Model 33 Stepping 0, AuthenticAMD, Python 3.12.10, PyTorch 2.14.1+cu126, 8 threads, CPU capability AVX2, 457 minutes.

s = min(p50 speedup, p95 speedup) over the fastest PyTorch baseline, 50 runs each. Tiers: HERO s >= 1.30, ADOPT 1.15 to 1.29, CANDIDATE_LOW_MARGIN 1.02 to 1.14 (all three need a significant win), DELEGATE otherwise. Original rule: 1.30x on p50 in all 60 rows.

| Layer | Checks | HERO | ADOPT | LOW_MARGIN | DELEGATE | s | Median s | Original rule |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| MinGRU | gradcheck dense ok, gradcheck packed ok, parity 1.4e-07 ok | 60 | 0 | 0 | 0 | 1.36x to 85.00x | 4.69x | 60/60 VERIFIED-PASS |
| MinLSTM | gradcheck dense ok, gradcheck packed ok, parity 1.7e-07 ok | 58 | 1 | 0 | 1 | 1.29x to 69.37x | 3.90x | 59/60 NOT ADOPTED |
| QRNN | gradcheck dense ok, gradcheck packed ok, parity 1.9e-07 ok | 58 | 2 | 0 | 0 | 1.20x to 51.17x | 2.66x | 58/60 NOT ADOPTED |
| RGLRU | gradcheck dense ok, gradcheck packed ok, parity 2.1e-07 ok | 60 | 0 | 0 | 0 | 1.43x to 55.60x | 4.56x | 60/60 VERIFIED-PASS |
| LRU | gradcheck dense ok, gradcheck packed ok, parity 1.3e-07 ok | 60 | 0 | 0 | 0 | 1.73x to 81.03x | 7.08x | 60/60 VERIFIED-PASS |
| IndRNN | gradcheck dense ok, gradcheck packed ok, parity 3.3e-08 ok | 60 | 0 | 0 | 0 | 1.48x to 89.88x | 5.49x | 60/60 VERIFIED-PASS |
| SRU | gradcheck dense ok, gradcheck packed ok, parity 2.1e-07 ok | 60 | 0 | 0 | 0 | 1.95x to 148.67x | 8.28x | 60/60 VERIFIED-PASS |

#### MinGRU

| Shape | Mode | `alrust` p50 / p95 (ms) | PyTorch loop p50 / p95 (ms) | `torch.compile` p50 / p95 (ms) | p50 speedup (95 % bound) | p95 speedup (95 % bound) | Tier |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| dense T=16 B=1 H=64 | inference | 0.1021 / 0.1172 | 0.2879 / 0.3805 | — | 2.82x (>= 2.74) | 3.25x (>= 2.99) | `HERO` |
| dense T=16 B=1 H=64 | training | 0.3945 / 0.4713 | 1.5239 / 1.8507 | — | 3.86x (>= 3.69) | 3.93x (>= 3.69) | `HERO` |
| dense T=16 B=1 H=256 | inference | 0.1187 / 0.1449 | 0.3709 / 0.4333 | — | 3.13x (>= 2.65) | 2.99x (>= 2.75) | `HERO` |
| dense T=16 B=1 H=256 | training | 0.5440 / 0.8984 | 2.0277 / 2.7186 | — | 3.73x (>= 3.63) | 3.03x (>= 2.55) | `HERO` |
| dense T=16 B=8 H=64 | inference | 0.1232 / 0.1411 | 0.3595 / 0.4322 | — | 2.92x (>= 2.71) | 3.06x (>= 2.86) | `HERO` |
| dense T=16 B=8 H=64 | training | 0.5095 / 0.5922 | 1.8277 / 2.4062 | — | 3.59x (>= 3.11) | 4.06x (>= 3.79) | `HERO` |
| dense T=16 B=8 H=256 | inference | 0.2528 / 0.3308 | 0.5747 / 0.7351 | — | 2.27x (>= 2.18) | 2.22x (>= 1.88) | `HERO` |
| dense T=16 B=8 H=256 | training | 0.8245 / 0.9335 | 2.7080 / 3.1267 | — | 3.28x (>= 3.16) | 3.35x (>= 3.03) | `HERO` |
| dense T=16 B=64 H=64 | inference | 0.2532 / 0.2860 | 0.4667 / 1.6915 | — | 1.84x (>= 1.77) | 5.91x (>= 2.55) | `HERO` |
| dense T=16 B=64 H=64 | training | 0.8158 / 0.9554 | 2.3861 / 3.0642 | — | 2.92x (>= 2.83) | 3.21x (>= 3.07) | `HERO` |
| dense T=16 B=64 H=256 | inference | 0.9348 / 0.9955 | 1.2690 / 1.3802 | — | 1.36x (>= 1.32) | 1.39x (>= 1.27) | `HERO` |
| dense T=16 B=64 H=256 | training | 2.3504 / 2.5167 | 5.1518 / 6.1961 | — | 2.19x (>= 2.16) | 2.46x (>= 2.32) | `HERO` |
| dense T=128 B=1 H=64 | inference | 0.1112 / 0.1293 | 1.4930 / 2.0825 | — | 13.43x (>= 12.63) | 16.11x (>= 14.61) | `HERO` |
| dense T=128 B=1 H=64 | training | 0.5116 / 0.6956 | 12.3322 / 14.9098 | — | 24.11x (>= 21.48) | 21.43x (>= 19.02) | `HERO` |
| dense T=128 B=1 H=256 | inference | 0.2424 / 0.2834 | 2.1471 / 2.3949 | — | 8.86x (>= 7.40) | 8.45x (>= 7.87) | `HERO` |
| dense T=128 B=1 H=256 | training | 0.8142 / 0.8765 | 13.9182 / 16.3703 | — | 17.09x (>= 16.57) | 18.68x (>= 18.11) | `HERO` |
| dense T=128 B=8 H=64 | inference | 0.2610 / 0.3229 | 1.9897 / 2.6240 | — | 7.62x (>= 6.56) | 8.13x (>= 7.24) | `HERO` |
| dense T=128 B=8 H=64 | training | 0.8421 / 0.9680 | 14.9749 / 19.0142 | — | 17.78x (>= 16.83) | 19.64x (>= 18.78) | `HERO` |
| dense T=128 B=8 H=256 | inference | 0.9559 / 1.4569 | 3.1298 / 3.6994 | — | 3.27x (>= 3.20) | 2.54x (>= 2.12) | `HERO` |
| dense T=128 B=8 H=256 | training | 2.3868 / 2.7522 | 21.9539 / 30.2880 | — | 9.20x (>= 8.80) | 11.01x (>= 9.71) | `HERO` |
| dense T=128 B=64 H=64 | inference | 0.7083 / 0.8123 | 2.5923 / 4.5380 | — | 3.66x (>= 3.46) | 5.59x (>= 4.57) | `HERO` |
| dense T=128 B=64 H=64 | training | 2.0178 / 2.2324 | 23.0014 / 25.3558 | — | 11.40x (>= 11.00) | 11.36x (>= 11.05) | `HERO` |
| dense T=128 B=64 H=256 | inference | 8.1415 / 10.1427 | 15.6378 / 22.0634 | — | 1.92x (>= 1.79) | 2.18x (>= 1.90) | `HERO` |
| dense T=128 B=64 H=256 | training | 19.8864 / 23.7105 | 93.2739 / 146.3888 | — | 4.69x (>= 4.47) | 6.17x (>= 5.56) | `HERO` |
| dense T=512 B=1 H=64 | inference | 0.1811 / 0.2378 | 6.3081 / 8.0665 | — | 34.82x (>= 32.01) | 33.92x (>= 31.20) | `HERO` |
| dense T=512 B=1 H=64 | training | 0.6873 / 0.7948 | 58.4263 / 70.5202 | — | 85.00x (>= 83.92) | 88.73x (>= 80.64) | `HERO` |
| dense T=512 B=1 H=256 | inference | 0.6062 / 0.6448 | 7.8911 / 9.4564 | — | 13.02x (>= 12.09) | 14.67x (>= 14.09) | `HERO` |
| dense T=512 B=1 H=256 | training | 1.5684 / 1.6229 | 60.4730 / 69.3488 | — | 38.56x (>= 37.45) | 42.73x (>= 41.82) | `HERO` |
| dense T=512 B=8 H=64 | inference | 0.4538 / 0.4844 | 6.1320 / 8.3516 | — | 13.51x (>= 13.31) | 17.24x (>= 15.44) | `HERO` |
| dense T=512 B=8 H=64 | training | 1.3320 / 1.4756 | 64.8195 / 73.4528 | — | 48.66x (>= 47.85) | 49.78x (>= 47.77) | `HERO` |
| dense T=512 B=8 H=256 | inference | 3.2187 / 3.3632 | 12.1119 / 13.8670 | — | 3.76x (>= 3.46) | 4.12x (>= 3.92) | `HERO` |
| dense T=512 B=8 H=256 | training | 8.0910 / 8.8105 | 113.3785 / 122.8798 | — | 14.01x (>= 13.78) | 13.95x (>= 12.58) | `HERO` |
| dense T=512 B=64 H=64 | inference | 2.7039 / 4.4772 | 14.6687 / 16.9220 | — | 5.42x (>= 5.21) | 3.78x (>= 3.55) | `HERO` |
| dense T=512 B=64 H=64 | training | 10.6292 / 11.7271 | 181.2609 / 247.6616 | — | 17.05x (>= 16.85) | 21.12x (>= 18.22) | `HERO` |
| dense T=512 B=64 H=256 | inference | 37.2783 / 45.8000 | 64.8607 / 75.9044 | — | 1.74x (>= 1.65) | 1.66x (>= 1.08) | `HERO` |
| dense T=512 B=64 H=256 | training | 82.7765 / 103.2927 | 4848.7313 / 6062.3131 | — | 58.58x (>= 53.80) | 58.69x (>= 54.38) | `HERO` |
| packed T=16 B=8 H=64 | inference | 0.1645 / 0.2061 | 0.3861 / 0.5204 | — | 2.35x (>= 2.19) | 2.53x (>= 2.17) | `HERO` |
| packed T=16 B=8 H=64 | training | 0.6082 / 0.6301 | 2.1564 / 2.4955 | — | 3.55x (>= 3.19) | 3.96x (>= 3.69) | `HERO` |
| packed T=16 B=8 H=256 | inference | 0.2712 / 0.2854 | 0.5031 / 0.6508 | — | 1.86x (>= 1.80) | 2.28x (>= 2.16) | `HERO` |
| packed T=16 B=8 H=256 | training | 0.8173 / 0.8399 | 2.2986 / 3.0167 | — | 2.81x (>= 2.77) | 3.59x (>= 3.45) | `HERO` |
| packed T=16 B=64 H=64 | inference | 0.2312 / 0.2753 | 0.5282 / 0.6807 | — | 2.28x (>= 2.24) | 2.47x (>= 2.44) | `HERO` |
| packed T=16 B=64 H=64 | training | 0.7222 / 0.8609 | 2.5378 / 3.2643 | — | 3.51x (>= 3.38) | 3.79x (>= 3.66) | `HERO` |
| packed T=16 B=64 H=256 | inference | 0.7243 / 0.7629 | 1.0459 / 1.1855 | — | 1.44x (>= 1.42) | 1.55x (>= 1.48) | `HERO` |
| packed T=16 B=64 H=256 | training | 1.8109 / 1.8876 | 3.9506 / 4.8342 | — | 2.18x (>= 2.16) | 2.56x (>= 2.45) | `HERO` |
| packed T=128 B=8 H=64 | inference | 0.2464 / 0.2881 | 2.3921 / 3.3427 | — | 9.71x (>= 8.84) | 11.60x (>= 10.45) | `HERO` |
| packed T=128 B=8 H=64 | training | 0.8491 / 0.9116 | 16.9624 / 20.6225 | — | 19.98x (>= 18.78) | 22.62x (>= 21.56) | `HERO` |
| packed T=128 B=8 H=256 | inference | 0.7582 / 0.8133 | 3.5030 / 3.9625 | — | 4.62x (>= 3.93) | 4.87x (>= 4.68) | `HERO` |
| packed T=128 B=8 H=256 | training | 1.8614 / 1.9552 | 21.0485 / 24.4517 | — | 11.31x (>= 10.86) | 12.51x (>= 12.08) | `HERO` |
| packed T=128 B=64 H=64 | inference | 0.5647 / 0.5898 | 2.9099 / 3.8415 | — | 5.15x (>= 5.12) | 6.51x (>= 5.80) | `HERO` |
| packed T=128 B=64 H=64 | training | 1.5496 / 1.6944 | 23.1421 / 28.0907 | — | 14.93x (>= 14.38) | 16.58x (>= 15.53) | `HERO` |
| packed T=128 B=64 H=256 | inference | 4.4253 / 4.7829 | 10.0191 / 11.7665 | — | 2.26x (>= 2.23) | 2.46x (>= 2.31) | `HERO` |
| packed T=128 B=64 H=256 | training | 12.8955 / 16.5622 | 66.3923 / 75.9517 | — | 5.15x (>= 4.88) | 4.59x (>= 4.34) | `HERO` |
| packed T=512 B=8 H=64 | inference | 0.4785 / 0.5377 | 9.0974 / 12.3260 | — | 19.01x (>= 18.54) | 22.92x (>= 20.20) | `HERO` |
| packed T=512 B=8 H=64 | training | 1.3112 / 1.6153 | 75.5791 / 84.6125 | — | 57.64x (>= 55.74) | 52.38x (>= 46.17) | `HERO` |
| packed T=512 B=8 H=256 | inference | 2.3982 / 2.5287 | 12.6847 / 15.3241 | — | 5.29x (>= 5.05) | 6.06x (>= 5.79) | `HERO` |
| packed T=512 B=8 H=256 | training | 5.8032 / 6.1639 | 111.4055 / 138.4554 | — | 19.20x (>= 18.72) | 22.46x (>= 21.30) | `HERO` |
| packed T=512 B=64 H=64 | inference | 1.6575 / 1.9076 | 14.1911 / 17.1008 | — | 8.56x (>= 8.38) | 8.96x (>= 8.58) | `HERO` |
| packed T=512 B=64 H=64 | training | 5.4203 / 6.3372 | 140.3873 / 170.4649 | — | 25.90x (>= 25.16) | 26.90x (>= 23.13) | `HERO` |
| packed T=512 B=64 H=256 | inference | 22.0632 / 25.6679 | 45.1410 / 51.5538 | — | 2.05x (>= 1.98) | 2.01x (>= 1.86) | `HERO` |
| packed T=512 B=64 H=256 | training | 48.7381 / 57.1437 | 1920.0156 / 2166.0035 | — | 39.39x (>= 38.20) | 37.90x (>= 35.46) | `HERO` |

#### MinLSTM

| Shape | Mode | `alrust` p50 / p95 (ms) | PyTorch loop p50 / p95 (ms) | `torch.compile` p50 / p95 (ms) | p50 speedup (95 % bound) | p95 speedup (95 % bound) | Tier |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| dense T=16 B=1 H=64 | inference | 0.0982 / 0.1145 | 0.3597 / 0.3948 | — | 3.66x (>= 2.71) | 3.45x (>= 3.23) | `HERO` |
| dense T=16 B=1 H=64 | training | 0.3847 / 0.4678 | 1.5283 / 2.0201 | — | 3.97x (>= 3.82) | 4.32x (>= 3.87) | `HERO` |
| dense T=16 B=1 H=256 | inference | 0.1451 / 0.1547 | 0.3326 / 0.4434 | — | 2.29x (>= 2.21) | 2.87x (>= 2.76) | `HERO` |
| dense T=16 B=1 H=256 | training | 0.4827 / 0.5961 | 1.6164 / 2.1521 | — | 3.35x (>= 3.23) | 3.61x (>= 3.31) | `HERO` |
| dense T=16 B=8 H=64 | inference | 0.1143 / 0.1401 | 0.3309 / 0.4401 | — | 2.90x (>= 2.73) | 3.14x (>= 3.02) | `HERO` |
| dense T=16 B=8 H=64 | training | 0.4967 / 0.5907 | 1.6208 / 2.2170 | — | 3.26x (>= 2.96) | 3.75x (>= 3.66) | `HERO` |
| dense T=16 B=8 H=256 | inference | 0.3185 / 0.3537 | 0.5544 / 0.7160 | — | 1.74x (>= 1.65) | 2.02x (>= 1.94) | `HERO` |
| dense T=16 B=8 H=256 | training | 1.0130 / 1.0701 | 2.4901 / 3.1303 | — | 2.46x (>= 2.39) | 2.93x (>= 2.88) | `HERO` |
| dense T=16 B=64 H=64 | inference | 0.3016 / 0.3202 | 0.5560 / 0.6891 | — | 1.84x (>= 1.78) | 2.15x (>= 2.07) | `HERO` |
| dense T=16 B=64 H=64 | training | 0.9340 / 0.9805 | 2.6566 / 3.5530 | — | 2.84x (>= 2.76) | 3.62x (>= 3.40) | `HERO` |
| dense T=16 B=64 H=256 | inference | 1.3140 / 1.4071 | 1.7032 / 1.8207 | — | 1.30x (>= 1.27) | 1.29x (>= 1.26) | `ADOPT` |
| dense T=16 B=64 H=256 | training | 3.0248 / 3.1584 | 5.5863 / 6.2789 | — | 1.85x (>= 1.78) | 1.99x (>= 1.97) | `HERO` |
| dense T=128 B=1 H=64 | inference | 0.1128 / 0.1392 | 1.4443 / 2.0758 | — | 12.80x (>= 12.71) | 14.91x (>= 12.35) | `HERO` |
| dense T=128 B=1 H=64 | training | 0.4518 / 0.5447 | 9.8665 / 13.0987 | — | 21.84x (>= 20.97) | 24.05x (>= 23.28) | `HERO` |
| dense T=128 B=1 H=256 | inference | 0.2982 / 0.3427 | 1.9827 / 2.3586 | — | 6.65x (>= 5.78) | 6.88x (>= 6.76) | `HERO` |
| dense T=128 B=1 H=256 | training | 0.8916 / 1.0488 | 12.4328 / 15.5242 | — | 13.94x (>= 12.53) | 14.80x (>= 13.59) | `HERO` |
| dense T=128 B=8 H=64 | inference | 0.3145 / 0.3278 | 1.7435 / 2.4444 | — | 5.54x (>= 5.50) | 7.46x (>= 7.29) | `HERO` |
| dense T=128 B=8 H=64 | training | 0.9330 / 0.9961 | 13.6266 / 17.7096 | — | 14.61x (>= 14.04) | 17.78x (>= 17.31) | `HERO` |
| dense T=128 B=8 H=256 | inference | 1.3158 / 1.3820 | 2.9453 / 3.5821 | — | 2.24x (>= 2.20) | 2.59x (>= 2.55) | `HERO` |
| dense T=128 B=8 H=256 | training | 3.0796 / 3.1883 | 19.1154 / 22.3811 | — | 6.21x (>= 5.85) | 7.02x (>= 6.87) | `HERO` |
| dense T=128 B=64 H=64 | inference | 0.9599 / 0.9961 | 2.9608 / 3.7999 | — | 3.08x (>= 3.00) | 3.81x (>= 3.44) | `HERO` |
| dense T=128 B=64 H=64 | training | 2.6145 / 2.7671 | 24.5251 / 27.9612 | — | 9.38x (>= 9.06) | 10.10x (>= 9.70) | `HERO` |
| dense T=128 B=64 H=256 | inference | 10.2579 / 12.1478 | 20.4870 / 23.3299 | — | 2.00x (>= 1.97) | 1.92x (>= 1.84) | `HERO` |
| dense T=128 B=64 H=256 | training | 26.5840 / 27.9985 | 103.6999 / 113.9985 | — | 3.90x (>= 3.83) | 4.07x (>= 3.90) | `HERO` |
| dense T=512 B=1 H=64 | inference | 0.1920 / 0.2322 | 5.5569 / 7.9504 | — | 28.94x (>= 27.25) | 34.24x (>= 32.18) | `HERO` |
| dense T=512 B=1 H=64 | training | 0.6701 / 0.8160 | 48.8686 / 56.6113 | — | 72.92x (>= 70.32) | 69.37x (>= 64.58) | `HERO` |
| dense T=512 B=1 H=256 | inference | 0.8393 / 0.9243 | 6.2349 / 8.7048 | — | 7.43x (>= 7.37) | 9.42x (>= 5.78) | `HERO` |
| dense T=512 B=1 H=256 | training | 2.0167 / 2.1744 | 58.7466 / 65.5720 | — | 29.13x (>= 28.26) | 30.16x (>= 28.74) | `HERO` |
| dense T=512 B=8 H=64 | inference | 0.6012 / 0.6403 | 6.6750 / 8.6970 | — | 11.10x (>= 10.66) | 13.58x (>= 13.26) | `HERO` |
| dense T=512 B=8 H=64 | training | 1.6576 / 1.7313 | 64.1495 / 74.6634 | — | 38.70x (>= 37.32) | 43.13x (>= 40.29) | `HERO` |
| dense T=512 B=8 H=256 | inference | 4.7480 / 4.9380 | 13.8766 / 16.1976 | — | 2.92x (>= 2.88) | 3.28x (>= 3.24) | `HERO` |
| dense T=512 B=8 H=256 | training | 11.9714 / 12.9334 | 119.9207 / 126.9367 | — | 10.02x (>= 9.90) | 9.81x (>= 9.21) | `HERO` |
| dense T=512 B=64 H=64 | inference | 4.2162 / 6.0696 | 19.3322 / 22.0582 | — | 4.59x (>= 4.49) | 3.63x (>= 3.37) | `HERO` |
| dense T=512 B=64 H=64 | training | 14.7915 / 16.0682 | 199.3756 / 210.8670 | — | 13.48x (>= 13.31) | 13.12x (>= 12.53) | `HERO` |
| dense T=512 B=64 H=256 | inference | 46.8475 / 57.9348 | 88.1715 / 103.0792 | — | 1.88x (>= 1.78) | 1.78x (>= 1.73) | `HERO` |
| dense T=512 B=64 H=256 | training | 110.9287 / 136.6963 | 4610.1976 / 4725.0507 | — | 41.56x (>= 39.84) | 34.57x (>= 33.16) | `HERO` |
| packed T=16 B=8 H=64 | inference | 0.1999 / 0.2097 | 0.5156 / 0.5251 | — | 2.58x (>= 2.54) | 2.50x (>= 0.70) | `DELEGATE` |
| packed T=16 B=8 H=64 | training | 0.6296 / 0.6610 | 2.3042 / 2.5945 | — | 3.66x (>= 3.33) | 3.92x (>= 3.87) | `HERO` |
| packed T=16 B=8 H=256 | inference | 0.3199 / 0.3510 | 0.5529 / 0.7063 | — | 1.73x (>= 1.64) | 2.01x (>= 1.94) | `HERO` |
| packed T=16 B=8 H=256 | training | 0.8432 / 0.9767 | 2.4771 / 3.2489 | — | 2.94x (>= 2.90) | 3.33x (>= 3.19) | `HERO` |
| packed T=16 B=64 H=64 | inference | 0.2862 / 0.3388 | 0.5836 / 0.7541 | — | 2.04x (>= 1.79) | 2.23x (>= 2.17) | `HERO` |
| packed T=16 B=64 H=64 | training | 0.8781 / 1.0405 | 2.9101 / 3.7908 | — | 3.31x (>= 2.78) | 3.64x (>= 3.27) | `HERO` |
| packed T=16 B=64 H=256 | inference | 0.9522 / 1.0119 | 1.3174 / 1.5121 | — | 1.38x (>= 1.35) | 1.49x (>= 1.44) | `HERO` |
| packed T=16 B=64 H=256 | training | 2.3079 / 2.3857 | 4.9848 / 5.7744 | — | 2.16x (>= 2.05) | 2.42x (>= 2.34) | `HERO` |
| packed T=128 B=8 H=64 | inference | 0.3385 / 0.3518 | 2.3681 / 3.3558 | — | 7.00x (>= 6.93) | 9.54x (>= 9.21) | `HERO` |
| packed T=128 B=8 H=64 | training | 0.8540 / 1.0103 | 16.0680 / 21.3136 | — | 18.81x (>= 18.15) | 21.10x (>= 19.09) | `HERO` |
| packed T=128 B=8 H=256 | inference | 1.0164 / 1.1027 | 3.2202 / 3.9361 | — | 3.17x (>= 3.14) | 3.57x (>= 3.14) | `HERO` |
| packed T=128 B=8 H=256 | training | 2.3742 / 2.5074 | 19.9518 / 24.7138 | — | 8.40x (>= 8.14) | 9.86x (>= 9.47) | `HERO` |
| packed T=128 B=64 H=64 | inference | 0.7510 / 0.8032 | 3.1339 / 4.1468 | — | 4.17x (>= 4.10) | 5.16x (>= 4.89) | `HERO` |
| packed T=128 B=64 H=64 | training | 1.9617 / 2.0689 | 22.9373 / 27.5596 | — | 11.69x (>= 11.43) | 13.32x (>= 12.19) | `HERO` |
| packed T=128 B=64 H=256 | inference | 6.7972 / 8.4686 | 14.7537 / 17.2634 | — | 2.17x (>= 2.12) | 2.04x (>= 1.89) | `HERO` |
| packed T=128 B=64 H=256 | training | 17.9752 / 19.2134 | 70.4461 / 74.3648 | — | 3.92x (>= 3.86) | 3.87x (>= 3.77) | `HERO` |
| packed T=512 B=8 H=64 | inference | 0.5569 / 0.5946 | 9.2307 / 12.3252 | — | 16.58x (>= 15.38) | 20.73x (>= 20.29) | `HERO` |
| packed T=512 B=8 H=64 | training | 1.4735 / 1.5492 | 70.8695 / 81.9326 | — | 48.10x (>= 47.04) | 52.89x (>= 50.83) | `HERO` |
| packed T=512 B=8 H=256 | inference | 3.5222 / 3.6690 | 13.5702 / 16.8006 | — | 3.85x (>= 3.79) | 4.58x (>= 4.27) | `HERO` |
| packed T=512 B=8 H=256 | training | 8.1571 / 8.8287 | 110.6786 / 119.4792 | — | 13.57x (>= 13.29) | 13.53x (>= 12.72) | `HERO` |
| packed T=512 B=64 H=64 | inference | 2.4757 / 2.6531 | 15.9314 / 19.5302 | — | 6.43x (>= 6.31) | 7.36x (>= 7.07) | `HERO` |
| packed T=512 B=64 H=64 | training | 8.4365 / 9.1564 | 145.9645 / 154.3185 | — | 17.30x (>= 17.01) | 16.85x (>= 15.38) | `HERO` |
| packed T=512 B=64 H=256 | inference | 30.7921 / 41.4527 | 67.4039 / 77.9663 | — | 2.19x (>= 2.08) | 1.88x (>= 1.66) | `HERO` |
| packed T=512 B=64 H=256 | training | 68.7490 / 81.4714 | 2054.2439 / 2756.8772 | — | 29.88x (>= 29.39) | 33.84x (>= 30.10) | `HERO` |

#### QRNN

| Shape | Mode | `alrust` p50 / p95 (ms) | PyTorch loop p50 / p95 (ms) | `torch.compile` p50 / p95 (ms) | p50 speedup (95 % bound) | p95 speedup (95 % bound) | Tier |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| dense T=16 B=1 H=64 | inference | 0.1886 / 0.2311 | 0.4832 / 0.5214 | — | 2.56x (>= 2.39) | 2.26x (>= 2.17) | `HERO` |
| dense T=16 B=1 H=64 | training | 0.5638 / 0.7381 | 1.6042 / 2.2199 | — | 2.85x (>= 2.75) | 3.01x (>= 2.55) | `HERO` |
| dense T=16 B=1 H=256 | inference | 0.2563 / 0.2872 | 0.5126 / 0.6081 | — | 2.00x (>= 1.85) | 2.12x (>= 2.07) | `HERO` |
| dense T=16 B=1 H=256 | training | 0.7576 / 0.8092 | 1.8278 / 2.4056 | — | 2.41x (>= 2.39) | 2.97x (>= 2.84) | `HERO` |
| dense T=16 B=8 H=64 | inference | 0.2219 / 0.2665 | 0.4501 / 0.5832 | — | 2.03x (>= 1.86) | 2.19x (>= 2.11) | `HERO` |
| dense T=16 B=8 H=64 | training | 0.6165 / 0.7290 | 1.7755 / 2.3416 | — | 2.88x (>= 2.57) | 3.21x (>= 3.06) | `HERO` |
| dense T=16 B=8 H=256 | inference | 0.5965 / 0.6577 | 1.0197 / 1.0659 | — | 1.71x (>= 1.49) | 1.62x (>= 1.59) | `HERO` |
| dense T=16 B=8 H=256 | training | 1.4961 / 1.5813 | 2.9211 / 3.5667 | — | 1.95x (>= 1.91) | 2.26x (>= 2.16) | `HERO` |
| dense T=16 B=64 H=64 | inference | 0.5435 / 0.5915 | 0.8078 / 0.9769 | — | 1.49x (>= 1.45) | 1.65x (>= 1.51) | `HERO` |
| dense T=16 B=64 H=64 | training | 1.2650 / 1.3141 | 2.9115 / 3.5893 | — | 2.30x (>= 2.26) | 2.73x (>= 2.67) | `HERO` |
| dense T=16 B=64 H=256 | inference | 2.5912 / 2.7525 | 3.1743 / 3.3058 | — | 1.23x (>= 1.21) | 1.20x (>= 1.18) | `ADOPT` |
| dense T=16 B=64 H=256 | training | 5.3698 / 5.6229 | 7.8491 / 8.6590 | — | 1.46x (>= 1.45) | 1.54x (>= 1.50) | `HERO` |
| dense T=128 B=1 H=64 | inference | 0.2178 / 0.2614 | 1.5800 / 2.2080 | — | 7.26x (>= 7.00) | 8.45x (>= 8.18) | `HERO` |
| dense T=128 B=1 H=64 | training | 0.5982 / 0.7359 | 9.8564 / 13.2436 | — | 16.48x (>= 15.41) | 18.00x (>= 16.74) | `HERO` |
| dense T=128 B=1 H=256 | inference | 0.6046 / 0.6617 | 2.0374 / 2.7454 | — | 3.37x (>= 3.26) | 4.15x (>= 4.07) | `HERO` |
| dense T=128 B=1 H=256 | training | 1.4895 / 1.6188 | 13.5814 / 16.3692 | — | 9.12x (>= 8.94) | 10.11x (>= 9.52) | `HERO` |
| dense T=128 B=8 H=64 | inference | 0.5618 / 0.6091 | 2.0266 / 2.6813 | — | 3.61x (>= 3.55) | 4.40x (>= 4.26) | `HERO` |
| dense T=128 B=8 H=64 | training | 1.2934 / 1.3654 | 14.7509 / 17.8799 | — | 11.40x (>= 10.89) | 13.09x (>= 12.52) | `HERO` |
| dense T=128 B=8 H=256 | inference | 2.6068 / 2.7736 | 4.7133 / 5.1553 | — | 1.81x (>= 1.69) | 1.86x (>= 1.80) | `HERO` |
| dense T=128 B=8 H=256 | training | 5.3653 / 5.7570 | 21.7361 / 24.9930 | — | 4.05x (>= 3.90) | 4.34x (>= 4.25) | `HERO` |
| dense T=128 B=64 H=64 | inference | 1.9871 / 2.1373 | 4.4422 / 5.0540 | — | 2.24x (>= 2.16) | 2.36x (>= 2.28) | `HERO` |
| dense T=128 B=64 H=64 | training | 4.4471 / 4.8180 | 25.7258 / 28.3698 | — | 5.78x (>= 5.40) | 5.89x (>= 5.73) | `HERO` |
| dense T=128 B=64 H=256 | inference | 23.5519 / 26.1264 | 31.7700 / 37.1749 | — | 1.35x (>= 1.32) | 1.42x (>= 1.33) | `HERO` |
| dense T=128 B=64 H=256 | training | 48.4288 / 55.0732 | 112.4191 / 122.7241 | — | 2.32x (>= 2.26) | 2.23x (>= 2.12) | `HERO` |
| dense T=512 B=1 H=64 | inference | 0.3811 / 0.4507 | 5.7861 / 8.2093 | — | 15.18x (>= 14.86) | 18.22x (>= 7.39) | `HERO` |
| dense T=512 B=1 H=64 | training | 0.9174 / 1.0787 | 49.7963 / 55.1954 | — | 54.28x (>= 52.70) | 51.17x (>= 50.26) | `HERO` |
| dense T=512 B=1 H=256 | inference | 1.5479 / 1.6342 | 7.4789 / 9.5402 | — | 4.83x (>= 4.62) | 5.84x (>= 5.69) | `HERO` |
| dense T=512 B=1 H=256 | training | 3.2967 / 3.4846 | 61.1682 / 69.7255 | — | 18.55x (>= 17.89) | 20.01x (>= 19.11) | `HERO` |
| dense T=512 B=8 H=64 | inference | 1.1657 / 1.2376 | 7.6575 / 9.5514 | — | 6.57x (>= 6.17) | 7.72x (>= 7.58) | `HERO` |
| dense T=512 B=8 H=64 | training | 2.5715 / 2.6881 | 65.6723 / 74.6186 | — | 25.54x (>= 25.30) | 27.76x (>= 25.25) | `HERO` |
| dense T=512 B=8 H=256 | inference | 10.8155 / 12.0554 | 20.8624 / 23.7145 | — | 1.93x (>= 1.86) | 1.97x (>= 1.88) | `HERO` |
| dense T=512 B=8 H=256 | training | 22.4769 / 24.7980 | 121.7176 / 132.8363 | — | 5.42x (>= 5.33) | 5.36x (>= 4.90) | `HERO` |
| dense T=512 B=64 H=64 | inference | 12.6180 / 14.5690 | 27.1368 / 29.0532 | — | 2.15x (>= 2.10) | 1.99x (>= 1.91) | `HERO` |
| dense T=512 B=64 H=64 | training | 25.2725 / 26.9430 | 197.7648 / 209.3482 | — | 7.83x (>= 7.72) | 7.77x (>= 7.38) | `HERO` |
| dense T=512 B=64 H=256 | inference | 95.7103 / 114.9718 | 148.0276 / 158.2627 | — | 1.55x (>= 1.49) | 1.38x (>= 1.31) | `HERO` |
| dense T=512 B=64 H=256 | training | 189.2125 / 207.5384 | 4678.0686 / 5521.7394 | — | 24.72x (>= 24.17) | 26.61x (>= 25.76) | `HERO` |
| packed T=16 B=8 H=64 | inference | 0.3518 / 0.3983 | 0.5746 / 0.7448 | — | 1.63x (>= 1.53) | 1.87x (>= 1.85) | `HERO` |
| packed T=16 B=8 H=64 | training | 0.8475 / 0.8772 | 2.1551 / 2.7943 | — | 2.54x (>= 2.47) | 3.19x (>= 3.05) | `HERO` |
| packed T=16 B=8 H=256 | inference | 0.5997 / 0.6914 | 0.8647 / 1.0146 | — | 1.44x (>= 1.29) | 1.47x (>= 1.28) | `HERO` |
| packed T=16 B=8 H=256 | training | 1.2887 / 1.4314 | 2.8686 / 3.7141 | — | 2.23x (>= 2.14) | 2.59x (>= 2.55) | `HERO` |
| packed T=16 B=64 H=64 | inference | 0.5702 / 0.6610 | 0.9315 / 1.1302 | — | 1.63x (>= 1.55) | 1.71x (>= 1.64) | `HERO` |
| packed T=16 B=64 H=64 | training | 1.2195 / 1.4190 | 3.1526 / 3.9311 | — | 2.59x (>= 2.48) | 2.77x (>= 2.67) | `HERO` |
| packed T=16 B=64 H=256 | inference | 1.8912 / 1.9758 | 2.3592 / 2.6310 | — | 1.25x (>= 1.24) | 1.33x (>= 1.25) | `ADOPT` |
| packed T=16 B=64 H=256 | training | 3.8278 / 4.0227 | 6.2488 / 7.2809 | — | 1.63x (>= 1.61) | 1.81x (>= 1.76) | `HERO` |
| packed T=128 B=8 H=64 | inference | 0.5828 / 0.6802 | 2.7107 / 3.7678 | — | 4.65x (>= 4.16) | 5.54x (>= 5.39) | `HERO` |
| packed T=128 B=8 H=64 | training | 1.2564 / 1.4810 | 17.6541 / 21.1107 | — | 14.05x (>= 12.72) | 14.25x (>= 13.80) | `HERO` |
| packed T=128 B=8 H=256 | inference | 1.9428 / 2.0557 | 4.2473 / 5.2860 | — | 2.19x (>= 2.16) | 2.57x (>= 2.47) | `HERO` |
| packed T=128 B=8 H=256 | training | 3.9584 / 4.1687 | 22.4563 / 25.9181 | — | 5.67x (>= 5.35) | 6.22x (>= 6.03) | `HERO` |
| packed T=128 B=64 H=64 | inference | 1.5402 / 1.6157 | 4.1026 / 5.1269 | — | 2.66x (>= 2.62) | 3.17x (>= 3.09) | `HERO` |
| packed T=128 B=64 H=64 | training | 3.1481 / 3.3205 | 22.2979 / 27.1403 | — | 7.08x (>= 6.86) | 8.17x (>= 7.65) | `HERO` |
| packed T=128 B=64 H=256 | inference | 15.6418 / 17.5209 | 23.8740 / 26.5275 | — | 1.53x (>= 1.48) | 1.51x (>= 1.43) | `HERO` |
| packed T=128 B=64 H=256 | training | 34.2794 / 36.6755 | 87.0140 / 93.3985 | — | 2.54x (>= 2.49) | 2.55x (>= 2.48) | `HERO` |
| packed T=512 B=8 H=64 | inference | 1.0987 / 1.1713 | 9.2353 / 12.4530 | — | 8.41x (>= 8.30) | 10.63x (>= 9.73) | `HERO` |
| packed T=512 B=8 H=64 | training | 2.2420 / 2.3974 | 72.5245 / 81.4003 | — | 32.35x (>= 31.37) | 33.95x (>= 31.89) | `HERO` |
| packed T=512 B=8 H=256 | inference | 7.2853 / 7.7809 | 17.8661 / 21.3576 | — | 2.45x (>= 2.40) | 2.74x (>= 2.68) | `HERO` |
| packed T=512 B=8 H=256 | training | 15.4741 / 16.0011 | 119.3787 / 131.2491 | — | 7.71x (>= 7.63) | 8.20x (>= 7.65) | `HERO` |
| packed T=512 B=64 H=64 | inference | 6.8046 / 7.3428 | 20.3769 / 23.7094 | — | 2.99x (>= 2.94) | 3.23x (>= 2.95) | `HERO` |
| packed T=512 B=64 H=64 | training | 14.2492 / 14.9407 | 148.1630 / 156.5473 | — | 10.40x (>= 10.31) | 10.48x (>= 9.93) | `HERO` |
| packed T=512 B=64 H=256 | inference | 57.8861 / 63.7018 | 90.0213 / 108.3067 | — | 1.56x (>= 1.52) | 1.70x (>= 1.61) | `HERO` |
| packed T=512 B=64 H=256 | training | 126.5818 / 132.8109 | 1915.4163 / 1979.6104 | — | 15.13x (>= 15.00) | 14.91x (>= 14.48) | `HERO` |

#### RGLRU

| Shape | Mode | `alrust` p50 / p95 (ms) | PyTorch loop p50 / p95 (ms) | `torch.compile` p50 / p95 (ms) | p50 speedup (95 % bound) | p95 speedup (95 % bound) | Tier |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| dense T=16 B=1 H=64 | inference | 0.0981 / 0.1197 | 0.3418 / 0.4488 | — | 3.48x (>= 3.40) | 3.75x (>= 3.63) | `HERO` |
| dense T=16 B=1 H=64 | training | 0.4279 / 0.5317 | 1.6425 / 2.2087 | — | 3.84x (>= 3.72) | 4.15x (>= 4.03) | `HERO` |
| dense T=16 B=1 H=256 | inference | 0.1341 / 0.1654 | 0.3666 / 0.4945 | — | 2.73x (>= 2.28) | 2.99x (>= 2.92) | `HERO` |
| dense T=16 B=1 H=256 | training | 0.5193 / 0.6325 | 1.7917 / 2.3699 | — | 3.45x (>= 3.38) | 3.75x (>= 3.52) | `HERO` |
| dense T=16 B=8 H=64 | inference | 0.1349 / 0.1635 | 0.3751 / 0.5020 | — | 2.78x (>= 2.76) | 3.07x (>= 2.87) | `HERO` |
| dense T=16 B=8 H=64 | training | 0.5482 / 0.6354 | 1.8044 / 2.4330 | — | 3.29x (>= 3.13) | 3.83x (>= 3.72) | `HERO` |
| dense T=16 B=8 H=256 | inference | 0.3274 / 0.3629 | 0.5932 / 0.7574 | — | 1.81x (>= 1.80) | 2.09x (>= 2.01) | `HERO` |
| dense T=16 B=8 H=256 | training | 1.0845 / 1.1726 | 2.6535 / 3.3415 | — | 2.45x (>= 2.32) | 2.85x (>= 2.73) | `HERO` |
| dense T=16 B=64 H=64 | inference | 0.3563 / 0.4288 | 0.7314 / 0.8167 | — | 2.05x (>= 1.90) | 1.90x (>= 1.85) | `HERO` |
| dense T=16 B=64 H=64 | training | 1.1005 / 1.2680 | 2.8415 / 3.6982 | — | 2.58x (>= 2.51) | 2.92x (>= 2.74) | `HERO` |
| dense T=16 B=64 H=256 | inference | 1.0843 / 1.1192 | 1.6527 / 1.7610 | — | 1.52x (>= 1.50) | 1.57x (>= 1.55) | `HERO` |
| dense T=16 B=64 H=256 | training | 2.6384 / 2.8510 | 5.5583 / 6.3063 | — | 2.11x (>= 2.06) | 2.21x (>= 2.18) | `HERO` |
| dense T=128 B=1 H=64 | inference | 0.1425 / 0.1655 | 1.5087 / 2.1553 | — | 10.59x (>= 10.28) | 13.02x (>= 12.85) | `HERO` |
| dense T=128 B=1 H=64 | training | 0.5400 / 0.6596 | 9.9713 / 13.3323 | — | 18.47x (>= 16.33) | 20.21x (>= 19.00) | `HERO` |
| dense T=128 B=1 H=256 | inference | 0.3654 / 0.3759 | 1.7252 / 2.4124 | — | 4.72x (>= 4.69) | 6.42x (>= 6.06) | `HERO` |
| dense T=128 B=1 H=256 | training | 1.0232 / 1.1983 | 13.1599 / 16.3094 | — | 12.86x (>= 11.93) | 13.61x (>= 12.85) | `HERO` |
| dense T=128 B=8 H=64 | inference | 0.3680 / 0.4288 | 1.9044 / 2.4981 | — | 5.17x (>= 4.98) | 5.83x (>= 5.65) | `HERO` |
| dense T=128 B=8 H=64 | training | 1.1163 / 1.2884 | 13.8695 / 18.1411 | — | 12.43x (>= 11.91) | 14.08x (>= 13.40) | `HERO` |
| dense T=128 B=8 H=256 | inference | 1.0725 / 1.1216 | 2.8381 / 3.4961 | — | 2.65x (>= 2.61) | 3.12x (>= 2.99) | `HERO` |
| dense T=128 B=8 H=256 | training | 2.6610 / 2.8228 | 17.3369 / 22.0377 | — | 6.52x (>= 6.43) | 7.81x (>= 7.52) | `HERO` |
| dense T=128 B=64 H=64 | inference | 1.0145 / 1.0597 | 3.2021 / 4.0732 | — | 3.16x (>= 3.09) | 3.84x (>= 3.58) | `HERO` |
| dense T=128 B=64 H=64 | training | 2.7612 / 2.9597 | 24.3363 / 27.3305 | — | 8.81x (>= 8.55) | 9.23x (>= 8.86) | `HERO` |
| dense T=128 B=64 H=256 | inference | 7.4468 / 7.9595 | 18.7788 / 21.9200 | — | 2.52x (>= 2.48) | 2.75x (>= 2.40) | `HERO` |
| dense T=128 B=64 H=256 | training | 20.5140 / 22.0997 | 96.8922 / 100.8392 | — | 4.72x (>= 4.61) | 4.56x (>= 4.03) | `HERO` |
| dense T=512 B=1 H=64 | inference | 0.2940 / 0.3096 | 5.5860 / 8.0264 | — | 19.00x (>= 18.36) | 25.93x (>= 24.26) | `HERO` |
| dense T=512 B=1 H=64 | training | 0.8683 / 1.0258 | 49.9037 / 57.0329 | — | 57.47x (>= 50.71) | 55.60x (>= 52.79) | `HERO` |
| dense T=512 B=1 H=256 | inference | 0.7704 / 0.8000 | 6.7865 / 8.9293 | — | 8.81x (>= 8.30) | 11.16x (>= 11.05) | `HERO` |
| dense T=512 B=1 H=256 | training | 1.9697 / 2.1152 | 58.5241 / 66.2929 | — | 29.71x (>= 29.04) | 31.34x (>= 30.28) | `HERO` |
| dense T=512 B=8 H=64 | inference | 0.6302 / 0.6738 | 6.6241 / 9.0136 | — | 10.51x (>= 10.31) | 13.38x (>= 13.29) | `HERO` |
| dense T=512 B=8 H=64 | training | 1.7474 / 1.8447 | 60.2658 / 72.0650 | — | 34.49x (>= 33.96) | 39.07x (>= 35.82) | `HERO` |
| dense T=512 B=8 H=256 | inference | 3.8052 / 3.9040 | 13.6287 / 15.9238 | — | 3.58x (>= 3.51) | 4.08x (>= 3.98) | `HERO` |
| dense T=512 B=8 H=256 | training | 9.3198 / 11.1253 | 115.0580 / 121.9676 | — | 12.35x (>= 12.23) | 10.96x (>= 10.65) | `HERO` |
| dense T=512 B=64 H=64 | inference | 3.7438 / 5.0694 | 19.9333 / 22.8827 | — | 5.32x (>= 5.25) | 4.51x (>= 4.18) | `HERO` |
| dense T=512 B=64 H=64 | training | 12.5141 / 13.6104 | 188.6821 / 197.1442 | — | 15.08x (>= 14.91) | 14.48x (>= 14.06) | `HERO` |
| dense T=512 B=64 H=256 | inference | 37.2088 / 41.8194 | 100.7475 / 113.5025 | — | 2.71x (>= 2.60) | 2.71x (>= 2.63) | `HERO` |
| dense T=512 B=64 H=256 | training | 88.4661 / 106.7248 | 4302.2071 / 4434.4731 | — | 48.63x (>= 47.31) | 41.55x (>= 40.41) | `HERO` |
| packed T=16 B=8 H=64 | inference | 0.1839 / 0.2148 | 0.5040 / 0.6067 | — | 2.74x (>= 2.46) | 2.83x (>= 2.66) | `HERO` |
| packed T=16 B=8 H=64 | training | 0.5859 / 0.7150 | 2.1384 / 2.8115 | — | 3.65x (>= 3.51) | 3.93x (>= 3.79) | `HERO` |
| packed T=16 B=8 H=256 | inference | 0.3271 / 0.3654 | 0.6056 / 0.7875 | — | 1.85x (>= 1.68) | 2.15x (>= 2.09) | `HERO` |
| packed T=16 B=8 H=256 | training | 0.9213 / 1.0660 | 2.6396 / 3.4694 | — | 2.86x (>= 2.80) | 3.25x (>= 3.09) | `HERO` |
| packed T=16 B=64 H=64 | inference | 0.4230 / 0.4314 | 0.7603 / 0.8595 | — | 1.80x (>= 1.58) | 1.99x (>= 1.97) | `HERO` |
| packed T=16 B=64 H=64 | training | 1.0900 / 1.2832 | 3.2692 / 3.9686 | — | 3.00x (>= 2.71) | 3.09x (>= 2.91) | `HERO` |
| packed T=16 B=64 H=256 | inference | 0.9431 / 0.9899 | 1.3453 / 1.5512 | — | 1.43x (>= 1.40) | 1.57x (>= 1.54) | `HERO` |
| packed T=16 B=64 H=256 | training | 2.2877 / 2.4414 | 4.7834 / 5.8375 | — | 2.09x (>= 2.03) | 2.39x (>= 2.35) | `HERO` |
| packed T=128 B=8 H=64 | inference | 0.4111 / 0.4365 | 2.6659 / 3.4860 | — | 6.49x (>= 5.89) | 7.99x (>= 7.58) | `HERO` |
| packed T=128 B=8 H=64 | training | 1.2638 / 1.3714 | 16.1264 / 20.1842 | — | 12.76x (>= 12.34) | 14.72x (>= 13.79) | `HERO` |
| packed T=128 B=8 H=256 | inference | 0.9380 / 0.9998 | 3.2407 / 4.2163 | — | 3.46x (>= 3.39) | 4.22x (>= 3.59) | `HERO` |
| packed T=128 B=8 H=256 | training | 2.3860 / 2.4768 | 22.5816 / 27.0579 | — | 9.46x (>= 9.15) | 10.92x (>= 10.56) | `HERO` |
| packed T=128 B=64 H=64 | inference | 0.8322 / 0.8698 | 3.8085 / 4.5175 | — | 4.58x (>= 4.16) | 5.19x (>= 5.04) | `HERO` |
| packed T=128 B=64 H=64 | training | 2.1836 / 2.2841 | 24.4869 / 27.1610 | — | 11.21x (>= 10.97) | 11.89x (>= 11.57) | `HERO` |
| packed T=128 B=64 H=256 | inference | 5.5533 / 6.5996 | 14.7742 / 18.3855 | — | 2.66x (>= 2.64) | 2.79x (>= 2.55) | `HERO` |
| packed T=128 B=64 H=256 | training | 13.8321 / 14.9308 | 62.4960 / 66.4894 | — | 4.52x (>= 4.46) | 4.45x (>= 4.42) | `HERO` |
| packed T=512 B=8 H=64 | inference | 0.6919 / 0.7320 | 9.0807 / 12.5951 | — | 13.12x (>= 12.81) | 17.21x (>= 16.15) | `HERO` |
| packed T=512 B=8 H=64 | training | 1.8683 / 1.9811 | 71.6596 / 80.3648 | — | 38.35x (>= 37.26) | 40.57x (>= 39.67) | `HERO` |
| packed T=512 B=8 H=256 | inference | 2.9578 / 3.0495 | 13.9256 / 17.1226 | — | 4.71x (>= 4.51) | 5.61x (>= 5.53) | `HERO` |
| packed T=512 B=8 H=256 | training | 6.8221 / 7.1622 | 107.7826 / 118.7138 | — | 15.80x (>= 15.52) | 16.58x (>= 16.07) | `HERO` |
| packed T=512 B=64 H=64 | inference | 2.6703 / 2.8004 | 16.8362 / 20.1559 | — | 6.30x (>= 6.21) | 7.20x (>= 6.95) | `HERO` |
| packed T=512 B=64 H=64 | training | 7.6333 / 8.2015 | 144.0418 / 155.3990 | — | 18.87x (>= 18.48) | 18.95x (>= 17.21) | `HERO` |
| packed T=512 B=64 H=256 | inference | 22.9102 / 26.0142 | 62.0447 / 69.2832 | — | 2.71x (>= 2.61) | 2.66x (>= 2.54) | `HERO` |
| packed T=512 B=64 H=256 | training | 53.0299 / 55.9011 | 1832.9206 / 1930.0358 | — | 34.56x (>= 34.04) | 34.53x (>= 32.38) | `HERO` |

#### LRU

| Shape | Mode | `alrust` p50 / p95 (ms) | PyTorch loop p50 / p95 (ms) | `torch.compile` p50 / p95 (ms) | p50 speedup (95 % bound) | p95 speedup (95 % bound) | Tier |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| dense T=16 B=1 H=64 | inference | 0.2132 / 0.2760 | 0.9258 / 1.1808 | — | 4.34x (>= 4.12) | 4.28x (>= 4.18) | `HERO` |
| dense T=16 B=1 H=64 | training | 0.8634 / 1.1195 | 4.0458 / 5.5159 | — | 4.69x (>= 4.64) | 4.93x (>= 4.79) | `HERO` |
| dense T=16 B=1 H=256 | inference | 0.3551 / 0.4453 | 1.0814 / 1.3810 | — | 3.05x (>= 2.86) | 3.10x (>= 3.07) | `HERO` |
| dense T=16 B=1 H=256 | training | 1.2066 / 1.5255 | 4.5262 / 6.0688 | — | 3.75x (>= 3.66) | 3.98x (>= 3.85) | `HERO` |
| dense T=16 B=8 H=64 | inference | 0.2471 / 0.3422 | 0.9764 / 1.3097 | — | 3.95x (>= 3.91) | 3.83x (>= 3.66) | `HERO` |
| dense T=16 B=8 H=64 | training | 1.0412 / 1.2864 | 4.4366 / 5.8701 | — | 4.26x (>= 3.45) | 4.56x (>= 4.40) | `HERO` |
| dense T=16 B=8 H=256 | inference | 0.6615 / 0.7697 | 1.4728 / 1.9000 | — | 2.23x (>= 1.99) | 2.47x (>= 2.41) | `HERO` |
| dense T=16 B=8 H=256 | training | 2.2924 / 2.4398 | 5.6889 / 7.4564 | — | 2.48x (>= 2.35) | 3.06x (>= 2.75) | `HERO` |
| dense T=16 B=64 H=64 | inference | 0.6072 / 0.6688 | 1.8354 / 2.2065 | — | 3.02x (>= 2.73) | 3.30x (>= 3.22) | `HERO` |
| dense T=16 B=64 H=64 | training | 1.9189 / 2.1135 | 6.1303 / 7.8502 | — | 3.19x (>= 3.10) | 3.71x (>= 3.47) | `HERO` |
| dense T=16 B=64 H=256 | inference | 2.0460 / 2.1407 | 3.5385 / 4.1264 | — | 1.73x (>= 1.72) | 1.93x (>= 1.85) | `HERO` |
| dense T=16 B=64 H=256 | training | 5.6669 / 5.8704 | 12.6904 / 14.6001 | — | 2.24x (>= 2.15) | 2.49x (>= 2.42) | `HERO` |
| dense T=128 B=1 H=64 | inference | 0.2475 / 0.3314 | 7.0653 / 7.7187 | — | 28.55x (>= 25.77) | 23.29x (>= 23.08) | `HERO` |
| dense T=128 B=1 H=64 | training | 0.9803 / 1.2978 | 30.5358 / 35.7623 | — | 31.15x (>= 25.04) | 27.56x (>= 26.93) | `HERO` |
| dense T=128 B=1 H=256 | inference | 0.6012 / 0.7537 | 6.1902 / 7.9603 | — | 10.30x (>= 10.15) | 10.56x (>= 8.88) | `HERO` |
| dense T=128 B=1 H=256 | training | 2.2330 / 2.4862 | 34.2249 / 41.6460 | — | 15.33x (>= 14.14) | 16.75x (>= 15.83) | `HERO` |
| dense T=128 B=8 H=64 | inference | 0.5715 / 0.6374 | 6.4101 / 8.5926 | — | 11.22x (>= 11.02) | 13.48x (>= 12.54) | `HERO` |
| dense T=128 B=8 H=64 | training | 1.9021 / 2.0959 | 33.6555 / 41.4911 | — | 17.69x (>= 16.69) | 19.80x (>= 18.17) | `HERO` |
| dense T=128 B=8 H=256 | inference | 2.0670 / 2.1795 | 9.6433 / 12.4543 | — | 4.67x (>= 4.57) | 5.71x (>= 5.50) | `HERO` |
| dense T=128 B=8 H=256 | training | 5.5781 / 5.9579 | 44.8853 / 49.5349 | — | 8.05x (>= 7.79) | 8.31x (>= 8.18) | `HERO` |
| dense T=128 B=64 H=64 | inference | 1.6210 / 1.7484 | 11.3379 / 15.1646 | — | 6.99x (>= 6.81) | 8.67x (>= 8.37) | `HERO` |
| dense T=128 B=64 H=64 | training | 4.8850 / 5.1855 | 52.4390 / 57.5949 | — | 10.73x (>= 10.54) | 11.11x (>= 10.91) | `HERO` |
| dense T=128 B=64 H=256 | inference | 16.0725 / 16.8775 | 30.9866 / 35.9583 | — | 1.93x (>= 1.90) | 2.13x (>= 2.02) | `HERO` |
| dense T=128 B=64 H=256 | training | 41.8007 / 47.7896 | 185.0984 / 192.1335 | — | 4.43x (>= 4.37) | 4.02x (>= 3.90) | `HERO` |
| dense T=512 B=1 H=64 | inference | 0.3872 / 0.5310 | 23.2328 / 29.0871 | — | 60.00x (>= 57.01) | 54.78x (>= 52.76) | `HERO` |
| dense T=512 B=1 H=64 | training | 1.4011 / 1.8640 | 133.7224 / 151.0452 | — | 95.44x (>= 93.35) | 81.03x (>= 78.24) | `HERO` |
| dense T=512 B=1 H=256 | inference | 1.3702 / 1.4308 | 26.2449 / 31.2624 | — | 19.15x (>= 18.29) | 21.85x (>= 20.29) | `HERO` |
| dense T=512 B=1 H=256 | training | 3.9339 / 4.1349 | 137.0801 / 148.5057 | — | 34.85x (>= 34.06) | 35.92x (>= 35.42) | `HERO` |
| dense T=512 B=8 H=64 | inference | 1.0187 / 1.0604 | 27.4724 / 32.5335 | — | 26.97x (>= 26.39) | 30.68x (>= 28.57) | `HERO` |
| dense T=512 B=8 H=64 | training | 3.0532 / 3.2760 | 152.2991 / 174.1994 | — | 49.88x (>= 48.78) | 53.17x (>= 49.37) | `HERO` |
| dense T=512 B=8 H=256 | inference | 7.6016 / 8.6796 | 43.3624 / 48.7547 | — | 5.70x (>= 5.44) | 5.62x (>= 5.38) | `HERO` |
| dense T=512 B=8 H=256 | training | 20.0217 / 22.4983 | 223.6071 / 240.5415 | — | 11.17x (>= 10.98) | 10.69x (>= 10.18) | `HERO` |
| dense T=512 B=64 H=64 | inference | 7.7911 / 8.4000 | 55.1411 / 63.0416 | — | 7.08x (>= 6.83) | 7.50x (>= 7.14) | `HERO` |
| dense T=512 B=64 H=64 | training | 22.5051 / 26.3426 | 475.4029 / 497.9061 | — | 21.12x (>= 20.17) | 18.90x (>= 17.04) | `HERO` |
| dense T=512 B=64 H=256 | inference | 71.8043 / 81.3627 | 142.8191 / 167.4005 | — | 1.99x (>= 1.96) | 2.06x (>= 1.90) | `HERO` |
| dense T=512 B=64 H=256 | training | 183.0024 / 195.4953 | 6115.3395 / 6276.4837 | — | 33.42x (>= 33.02) | 32.11x (>= 31.66) | `HERO` |
| packed T=16 B=8 H=64 | inference | 0.3775 / 0.3905 | 1.2213 / 1.3933 | — | 3.24x (>= 2.80) | 3.57x (>= 3.53) | `HERO` |
| packed T=16 B=8 H=64 | training | 1.2603 / 1.3577 | 5.2866 / 6.6828 | — | 4.19x (>= 3.69) | 4.92x (>= 4.61) | `HERO` |
| packed T=16 B=8 H=256 | inference | 0.5616 / 0.7185 | 1.4508 / 1.9217 | — | 2.58x (>= 2.56) | 2.67x (>= 2.57) | `HERO` |
| packed T=16 B=8 H=256 | training | 1.7775 / 2.2109 | 5.7624 / 7.5720 | — | 3.24x (>= 2.92) | 3.42x (>= 3.24) | `HERO` |
| packed T=16 B=64 H=64 | inference | 0.6879 / 0.7003 | 1.8980 / 2.0516 | — | 2.76x (>= 2.23) | 2.93x (>= 2.87) | `HERO` |
| packed T=16 B=64 H=64 | training | 1.6575 / 2.1778 | 5.9078 / 7.8018 | — | 3.56x (>= 3.40) | 3.58x (>= 3.38) | `HERO` |
| packed T=16 B=64 H=256 | inference | 1.6233 / 1.7170 | 3.1831 / 4.0575 | — | 1.96x (>= 1.95) | 2.36x (>= 2.22) | `HERO` |
| packed T=16 B=64 H=256 | training | 4.5319 / 4.7849 | 10.7240 / 12.9781 | — | 2.37x (>= 2.30) | 2.71x (>= 2.65) | `HERO` |
| packed T=128 B=8 H=64 | inference | 0.5058 / 0.6042 | 7.4644 / 9.3148 | — | 14.76x (>= 13.70) | 15.42x (>= 14.11) | `HERO` |
| packed T=128 B=8 H=64 | training | 1.9454 / 2.1799 | 37.0681 / 42.3590 | — | 19.05x (>= 16.84) | 19.43x (>= 18.55) | `HERO` |
| packed T=128 B=8 H=256 | inference | 1.6373 / 1.7636 | 9.8633 / 11.9628 | — | 6.02x (>= 5.65) | 6.78x (>= 6.60) | `HERO` |
| packed T=128 B=8 H=256 | training | 4.5776 / 4.8638 | 44.9447 / 50.7186 | — | 9.82x (>= 9.38) | 10.43x (>= 9.95) | `HERO` |
| packed T=128 B=64 H=64 | inference | 1.2520 / 1.3227 | 11.8056 / 13.5662 | — | 9.43x (>= 8.34) | 10.26x (>= 10.11) | `HERO` |
| packed T=128 B=64 H=64 | training | 3.6413 / 3.7617 | 45.5909 / 53.9831 | — | 12.52x (>= 12.34) | 14.35x (>= 13.36) | `HERO` |
| packed T=128 B=64 H=256 | inference | 11.3127 / 12.6643 | 28.6435 / 33.3724 | — | 2.53x (>= 2.47) | 2.64x (>= 2.36) | `HERO` |
| packed T=128 B=64 H=256 | training | 28.8447 / 30.7652 | 117.2503 / 123.8914 | — | 4.06x (>= 3.96) | 4.03x (>= 3.95) | `HERO` |
| packed T=512 B=8 H=64 | inference | 0.9967 / 1.0719 | 29.7110 / 33.9183 | — | 29.81x (>= 28.14) | 31.64x (>= 29.15) | `HERO` |
| packed T=512 B=8 H=64 | training | 2.9515 / 3.1136 | 157.9007 / 169.9604 | — | 53.50x (>= 52.61) | 54.59x (>= 52.52) | `HERO` |
| packed T=512 B=8 H=256 | inference | 5.2936 / 5.6034 | 38.9532 / 45.0494 | — | 7.36x (>= 7.22) | 8.04x (>= 7.81) | `HERO` |
| packed T=512 B=8 H=256 | training | 14.6766 / 15.6474 | 215.7108 / 229.0622 | — | 14.70x (>= 14.58) | 14.64x (>= 14.00) | `HERO` |
| packed T=512 B=64 H=64 | inference | 4.4144 / 6.5175 | 45.6420 / 54.2590 | — | 10.34x (>= 10.08) | 8.33x (>= 7.99) | `HERO` |
| packed T=512 B=64 H=64 | training | 13.3619 / 14.9330 | 262.0779 / 275.3893 | — | 19.61x (>= 19.40) | 18.44x (>= 17.18) | `HERO` |
| packed T=512 B=64 H=256 | inference | 42.8420 / 48.1654 | 115.5114 / 135.7288 | — | 2.70x (>= 2.63) | 2.82x (>= 2.54) | `HERO` |
| packed T=512 B=64 H=256 | training | 108.9680 / 123.3341 | 3317.4903 / 5040.6389 | — | 30.44x (>= 29.32) | 40.87x (>= 30.35) | `HERO` |

#### IndRNN

| Shape | Mode | `alrust` p50 / p95 (ms) | PyTorch loop p50 / p95 (ms) | `torch.compile` p50 / p95 (ms) | p50 speedup (95 % bound) | p95 speedup (95 % bound) | Tier |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| dense T=16 B=1 H=64 | inference | 0.0958 / 0.1177 | 0.2848 / 0.3549 | — | 2.97x (>= 2.65) | 3.01x (>= 2.72) | `HERO` |
| dense T=16 B=1 H=64 | training | 0.4559 / 0.5137 | 1.5112 / 2.0139 | — | 3.31x (>= 3.11) | 3.92x (>= 3.78) | `HERO` |
| dense T=16 B=1 H=256 | inference | 0.1153 / 0.1291 | 0.3420 / 0.3722 | — | 2.97x (>= 2.41) | 2.88x (>= 2.72) | `HERO` |
| dense T=16 B=1 H=256 | training | 0.5232 / 0.5713 | 1.5697 / 2.1854 | — | 3.00x (>= 2.95) | 3.83x (>= 3.59) | `HERO` |
| dense T=16 B=8 H=64 | inference | 0.1184 / 0.1365 | 0.3075 / 0.3689 | — | 2.60x (>= 2.35) | 2.70x (>= 2.62) | `HERO` |
| dense T=16 B=8 H=64 | training | 0.4488 / 0.5189 | 1.6277 / 2.1032 | — | 3.63x (>= 3.20) | 4.05x (>= 3.91) | `HERO` |
| dense T=16 B=8 H=256 | inference | 0.1571 / 0.1779 | 0.3396 / 0.4333 | — | 2.16x (>= 1.93) | 2.44x (>= 2.19) | `HERO` |
| dense T=16 B=8 H=256 | training | 0.5846 / 0.7159 | 1.9348 / 2.5483 | — | 3.31x (>= 3.19) | 3.56x (>= 3.24) | `HERO` |
| dense T=16 B=64 H=64 | inference | 0.1446 / 0.1797 | 0.3455 / 0.4608 | — | 2.39x (>= 2.17) | 2.56x (>= 2.45) | `HERO` |
| dense T=16 B=64 H=64 | training | 0.6116 / 0.7373 | 2.0845 / 2.6353 | — | 3.41x (>= 3.23) | 3.57x (>= 3.44) | `HERO` |
| dense T=16 B=64 H=256 | inference | 0.5566 / 0.5825 | 0.8225 / 0.9155 | — | 1.48x (>= 1.41) | 1.57x (>= 1.51) | `HERO` |
| dense T=16 B=64 H=256 | training | 1.4991 / 1.5857 | 3.4002 / 4.1759 | — | 2.27x (>= 2.14) | 2.63x (>= 2.46) | `HERO` |
| dense T=128 B=1 H=64 | inference | 0.0999 / 0.1190 | 1.5397 / 2.1115 | — | 15.41x (>= 14.10) | 17.74x (>= 16.62) | `HERO` |
| dense T=128 B=1 H=64 | training | 0.4508 / 0.5378 | 11.4119 / 14.0937 | — | 25.31x (>= 23.44) | 26.21x (>= 24.69) | `HERO` |
| dense T=128 B=1 H=256 | inference | 0.1472 / 0.1740 | 1.5814 / 1.9441 | — | 10.74x (>= 10.62) | 11.17x (>= 9.80) | `HERO` |
| dense T=128 B=1 H=256 | training | 0.6120 / 0.6824 | 12.1548 / 15.5745 | — | 19.86x (>= 18.58) | 22.82x (>= 22.00) | `HERO` |
| dense T=128 B=8 H=64 | inference | 0.1565 / 0.1792 | 1.7520 / 2.2583 | — | 11.19x (>= 10.65) | 12.60x (>= 11.65) | `HERO` |
| dense T=128 B=8 H=64 | training | 0.6385 / 0.7648 | 15.4277 / 17.4678 | — | 24.16x (>= 21.70) | 22.84x (>= 21.38) | `HERO` |
| dense T=128 B=8 H=256 | inference | 0.5747 / 0.6220 | 2.1399 / 3.2897 | — | 3.72x (>= 3.65) | 5.29x (>= 4.68) | `HERO` |
| dense T=128 B=8 H=256 | training | 1.5246 / 2.3392 | 17.7106 / 19.8780 | — | 11.62x (>= 10.82) | 8.50x (>= 4.96) | `HERO` |
| dense T=128 B=64 H=64 | inference | 0.4532 / 0.5034 | 2.2080 / 2.9156 | — | 4.87x (>= 4.59) | 5.79x (>= 5.59) | `HERO` |
| dense T=128 B=64 H=64 | training | 1.3761 / 1.5756 | 19.2157 / 22.1799 | — | 13.96x (>= 13.38) | 14.08x (>= 13.77) | `HERO` |
| dense T=128 B=64 H=256 | inference | 3.3817 / 4.5604 | 6.7914 / 7.8391 | — | 2.01x (>= 1.92) | 1.72x (>= 1.64) | `HERO` |
| dense T=128 B=64 H=256 | training | 9.7385 / 10.3026 | 40.9759 / 43.5899 | — | 4.21x (>= 4.13) | 4.23x (>= 4.10) | `HERO` |
| dense T=512 B=1 H=64 | inference | 0.1501 / 0.1710 | 6.2154 / 8.4059 | — | 41.42x (>= 39.36) | 49.15x (>= 46.65) | `HERO` |
| dense T=512 B=1 H=64 | training | 0.6144 / 0.6682 | 55.2213 / 62.2237 | — | 89.88x (>= 86.78) | 93.12x (>= 88.48) | `HERO` |
| dense T=512 B=1 H=256 | inference | 0.3732 / 0.4073 | 6.1525 / 8.4829 | — | 16.48x (>= 16.20) | 20.83x (>= 20.18) | `HERO` |
| dense T=512 B=1 H=256 | training | 1.0834 / 1.2074 | 61.9274 / 73.7922 | — | 57.16x (>= 55.24) | 61.12x (>= 57.04) | `HERO` |
| dense T=512 B=8 H=64 | inference | 0.3264 / 0.3568 | 6.7645 / 9.7520 | — | 20.73x (>= 19.69) | 27.33x (>= 24.34) | `HERO` |
| dense T=512 B=8 H=64 | training | 1.0343 / 1.0901 | 56.6206 / 63.2431 | — | 54.74x (>= 53.61) | 58.02x (>= 55.16) | `HERO` |
| dense T=512 B=8 H=256 | inference | 1.7159 / 1.7721 | 8.6432 / 10.5620 | — | 5.04x (>= 4.92) | 5.96x (>= 5.86) | `HERO` |
| dense T=512 B=8 H=256 | training | 4.1377 / 4.3091 | 81.8382 / 86.8902 | — | 19.78x (>= 19.39) | 20.16x (>= 19.71) | `HERO` |
| dense T=512 B=64 H=64 | inference | 1.2747 / 2.2240 | 9.0789 / 11.6843 | — | 7.12x (>= 6.87) | 5.25x (>= 5.03) | `HERO` |
| dense T=512 B=64 H=64 | training | 5.3685 / 6.0524 | 109.9009 / 116.6031 | — | 20.47x (>= 20.12) | 19.27x (>= 14.08) | `HERO` |
| dense T=512 B=64 H=256 | inference | 18.8452 / 21.5647 | 32.1098 / 35.2397 | — | 1.70x (>= 1.65) | 1.63x (>= 1.54) | `HERO` |
| dense T=512 B=64 H=256 | training | 44.1541 / 52.4060 | 2346.8912 / 2821.6972 | — | 53.15x (>= 51.09) | 53.84x (>= 50.58) | `HERO` |
| packed T=16 B=8 H=64 | inference | 0.1562 / 0.1913 | 0.3509 / 0.4654 | — | 2.25x (>= 2.13) | 2.43x (>= 2.29) | `HERO` |
| packed T=16 B=8 H=64 | training | 0.5183 / 0.6334 | 1.8880 / 2.5503 | — | 3.64x (>= 3.59) | 4.03x (>= 3.77) | `HERO` |
| packed T=16 B=8 H=256 | inference | 0.1920 / 0.2480 | 0.4522 / 0.5428 | — | 2.35x (>= 2.08) | 2.19x (>= 1.95) | `HERO` |
| packed T=16 B=8 H=256 | training | 0.7260 / 0.7711 | 2.2558 / 2.9309 | — | 3.11x (>= 2.97) | 3.80x (>= 3.56) | `HERO` |
| packed T=16 B=64 H=64 | inference | 0.1947 / 0.2346 | 0.4403 / 0.5865 | — | 2.26x (>= 2.02) | 2.50x (>= 2.44) | `HERO` |
| packed T=16 B=64 H=64 | training | 0.6543 / 0.7953 | 2.3303 / 3.1178 | — | 3.56x (>= 3.39) | 3.92x (>= 3.87) | `HERO` |
| packed T=16 B=64 H=256 | inference | 0.4937 / 0.5141 | 0.7323 / 0.8712 | — | 1.48x (>= 1.47) | 1.69x (>= 1.60) | `HERO` |
| packed T=16 B=64 H=256 | training | 1.2547 / 1.3520 | 3.1531 / 3.9535 | — | 2.51x (>= 2.46) | 2.92x (>= 2.82) | `HERO` |
| packed T=128 B=8 H=64 | inference | 0.1942 / 0.2389 | 2.3311 / 3.2756 | — | 12.01x (>= 10.86) | 13.71x (>= 13.27) | `HERO` |
| packed T=128 B=8 H=64 | training | 0.7662 / 0.7924 | 15.9163 / 20.4325 | — | 20.77x (>= 20.00) | 25.78x (>= 24.50) | `HERO` |
| packed T=128 B=8 H=256 | inference | 0.4860 / 0.5135 | 2.6610 / 3.4991 | — | 5.48x (>= 5.44) | 6.81x (>= 5.53) | `HERO` |
| packed T=128 B=8 H=256 | training | 1.2295 / 1.3179 | 17.6815 / 22.4646 | — | 14.38x (>= 13.91) | 17.05x (>= 15.87) | `HERO` |
| packed T=128 B=64 H=64 | inference | 0.4061 / 0.4402 | 2.6889 / 3.3751 | — | 6.62x (>= 6.51) | 7.67x (>= 6.91) | `HERO` |
| packed T=128 B=64 H=64 | training | 1.0986 / 1.2494 | 18.7549 / 23.6606 | — | 17.07x (>= 16.19) | 18.94x (>= 18.57) | `HERO` |
| packed T=128 B=64 H=256 | inference | 2.3092 / 2.4476 | 5.4437 / 6.5277 | — | 2.36x (>= 2.33) | 2.67x (>= 2.58) | `HERO` |
| packed T=128 B=64 H=256 | training | 6.0028 / 7.2285 | 35.5635 / 39.7127 | — | 5.92x (>= 5.68) | 5.49x (>= 4.82) | `HERO` |
| packed T=512 B=8 H=64 | inference | 0.3403 / 0.3865 | 10.0346 / 12.2529 | — | 29.49x (>= 27.17) | 31.70x (>= 30.53) | `HERO` |
| packed T=512 B=8 H=64 | training | 0.9985 / 1.0810 | 68.3704 / 76.2707 | — | 68.47x (>= 66.85) | 70.55x (>= 68.39) | `HERO` |
| packed T=512 B=8 H=256 | inference | 1.3365 / 1.3762 | 10.3009 / 13.6811 | — | 7.71x (>= 7.57) | 9.94x (>= 9.41) | `HERO` |
| packed T=512 B=8 H=256 | training | 3.2003 / 3.3720 | 87.0534 / 96.3230 | — | 27.20x (>= 26.93) | 28.57x (>= 27.69) | `HERO` |
| packed T=512 B=64 H=64 | inference | 0.9056 / 0.9664 | 10.9053 / 14.7239 | — | 12.04x (>= 11.87) | 15.24x (>= 14.88) | `HERO` |
| packed T=512 B=64 H=64 | training | 2.7507 / 3.9024 | 108.3215 / 116.0684 | — | 39.38x (>= 38.48) | 29.74x (>= 27.76) | `HERO` |
| packed T=512 B=64 H=256 | inference | 10.7882 / 12.1981 | 25.6545 / 29.9740 | — | 2.38x (>= 2.33) | 2.46x (>= 2.34) | `HERO` |
| packed T=512 B=64 H=256 | training | 25.9246 / 27.9275 | 780.5519 / 859.4295 | — | 30.11x (>= 29.44) | 30.77x (>= 26.98) | `HERO` |

#### SRU

| Shape | Mode | `alrust` p50 / p95 (ms) | PyTorch loop p50 / p95 (ms) | `torch.compile` p50 / p95 (ms) | p50 speedup (95 % bound) | p95 speedup (95 % bound) | Tier |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| dense T=16 B=1 H=64 | inference | 0.1237 / 0.1408 | 0.5672 / 0.7816 | — | 4.58x (>= 4.15) | 5.55x (>= 5.31) | `HERO` |
| dense T=16 B=1 H=64 | training | 0.5699 / 0.5869 | 3.4770 / 4.6523 | — | 6.10x (>= 6.03) | 7.93x (>= 7.62) | `HERO` |
| dense T=16 B=1 H=256 | inference | 0.1750 / 0.1779 | 0.6154 / 0.8315 | — | 3.52x (>= 3.48) | 4.67x (>= 4.52) | `HERO` |
| dense T=16 B=1 H=256 | training | 0.5617 / 0.6820 | 3.5899 / 4.8521 | — | 6.39x (>= 6.35) | 7.12x (>= 6.76) | `HERO` |
| dense T=16 B=8 H=64 | inference | 0.1701 / 0.1749 | 0.6453 / 0.8617 | — | 3.79x (>= 3.71) | 4.93x (>= 4.73) | `HERO` |
| dense T=16 B=8 H=64 | training | 0.5487 / 0.6795 | 3.7241 / 4.9409 | — | 6.79x (>= 6.71) | 7.27x (>= 7.00) | `HERO` |
| dense T=16 B=8 H=256 | inference | 0.3622 / 0.3896 | 0.8549 / 1.1246 | — | 2.36x (>= 2.35) | 2.89x (>= 2.72) | `HERO` |
| dense T=16 B=8 H=256 | training | 1.0048 / 1.1952 | 4.6145 / 6.0050 | — | 4.59x (>= 4.42) | 5.02x (>= 4.75) | `HERO` |
| dense T=16 B=64 H=64 | inference | 0.3327 / 0.3511 | 0.9235 / 1.2938 | — | 2.78x (>= 2.73) | 3.69x (>= 3.32) | `HERO` |
| dense T=16 B=64 H=64 | training | 1.0787 / 1.1744 | 5.3513 / 6.9215 | — | 4.96x (>= 4.70) | 5.89x (>= 5.69) | `HERO` |
| dense T=16 B=64 H=256 | inference | 1.2821 / 1.3546 | 2.5050 / 3.1419 | — | 1.95x (>= 1.91) | 2.32x (>= 2.28) | `HERO` |
| dense T=16 B=64 H=256 | training | 3.2071 / 3.3360 | 9.0716 / 10.8360 | — | 2.83x (>= 2.78) | 3.25x (>= 3.21) | `HERO` |
| dense T=128 B=1 H=64 | inference | 0.1380 / 0.1742 | 3.8745 / 5.4133 | — | 28.09x (>= 27.70) | 31.07x (>= 30.40) | `HERO` |
| dense T=128 B=1 H=64 | training | 0.5449 / 0.6812 | 29.3929 / 34.9769 | — | 53.94x (>= 50.82) | 51.34x (>= 46.44) | `HERO` |
| dense T=128 B=1 H=256 | inference | 0.3326 / 0.3927 | 4.4447 / 5.8157 | — | 13.36x (>= 12.49) | 14.81x (>= 14.29) | `HERO` |
| dense T=128 B=1 H=256 | training | 1.1528 / 1.2695 | 35.4870 / 42.7861 | — | 30.78x (>= 29.69) | 33.70x (>= 30.01) | `HERO` |
| dense T=128 B=8 H=64 | inference | 0.3344 / 0.3670 | 4.5695 / 6.0579 | — | 13.66x (>= 12.87) | 16.51x (>= 15.91) | `HERO` |
| dense T=128 B=8 H=64 | training | 1.1425 / 1.2117 | 36.7018 / 42.3105 | — | 32.12x (>= 31.43) | 34.92x (>= 33.06) | `HERO` |
| dense T=128 B=8 H=256 | inference | 1.3256 / 1.3568 | 5.9783 / 7.9373 | — | 4.51x (>= 4.46) | 5.85x (>= 5.76) | `HERO` |
| dense T=128 B=8 H=256 | training | 3.2090 / 3.3555 | 43.2085 / 50.7807 | — | 13.46x (>= 13.16) | 15.13x (>= 14.24) | `HERO` |
| dense T=128 B=64 H=64 | inference | 0.9922 / 1.0307 | 8.2131 / 9.1813 | — | 8.28x (>= 6.86) | 8.91x (>= 8.77) | `HERO` |
| dense T=128 B=64 H=64 | training | 2.9993 / 3.2210 | 52.1503 / 60.2704 | — | 17.39x (>= 16.98) | 18.71x (>= 18.09) | `HERO` |
| dense T=128 B=64 H=256 | inference | 11.3015 / 13.1917 | 26.1936 / 31.0951 | — | 2.32x (>= 2.21) | 2.36x (>= 2.17) | `HERO` |
| dense T=128 B=64 H=256 | training | 29.0080 / 33.5978 | 207.7620 / 245.1343 | — | 7.16x (>= 7.03) | 7.30x (>= 6.85) | `HERO` |
| dense T=512 B=1 H=64 | inference | 0.2511 / 0.3064 | 17.0191 / 21.4425 | — | 67.77x (>= 63.14) | 69.99x (>= 61.59) | `HERO` |
| dense T=512 B=1 H=64 | training | 0.8560 / 1.0245 | 136.5400 / 152.3115 | — | 159.51x (>= 143.38) | 148.67x (>= 143.09) | `HERO` |
| dense T=512 B=1 H=256 | inference | 0.8403 / 0.8662 | 16.9792 / 22.4493 | — | 20.20x (>= 19.54) | 25.92x (>= 24.04) | `HERO` |
| dense T=512 B=1 H=256 | training | 2.2484 / 2.3854 | 152.7394 / 164.0867 | — | 67.93x (>= 67.19) | 68.79x (>= 66.98) | `HERO` |
| dense T=512 B=8 H=64 | inference | 0.6373 / 0.6848 | 19.2750 / 22.9390 | — | 30.24x (>= 27.95) | 33.50x (>= 32.28) | `HERO` |
| dense T=512 B=8 H=64 | training | 1.8544 / 1.9104 | 162.9539 / 175.9576 | — | 87.87x (>= 86.91) | 92.10x (>= 87.72) | `HERO` |
| dense T=512 B=8 H=256 | inference | 4.7611 / 5.0322 | 26.6327 / 32.0116 | — | 5.59x (>= 5.25) | 6.36x (>= 6.05) | `HERO` |
| dense T=512 B=8 H=256 | training | 13.1163 / 14.1950 | 241.5203 / 253.9382 | — | 18.41x (>= 18.10) | 17.89x (>= 17.54) | `HERO` |
| dense T=512 B=64 H=64 | inference | 5.6275 / 7.1387 | 32.3180 / 39.7251 | — | 5.74x (>= 5.49) | 5.56x (>= 5.08) | `HERO` |
| dense T=512 B=64 H=64 | training | 20.9196 / 29.2723 | 855.7117 / 1159.2544 | — | 40.90x (>= 34.91) | 39.60x (>= 16.51) | `HERO` |
| dense T=512 B=64 H=256 | inference | 51.0172 / 56.4938 | 114.3214 / 129.7502 | — | 2.24x (>= 2.17) | 2.30x (>= 2.19) | `HERO` |
| dense T=512 B=64 H=256 | training | 114.8734 / 124.2486 | 7357.2327 / 8541.3329 | — | 64.05x (>= 62.72) | 68.74x (>= 65.08) | `HERO` |
| packed T=16 B=8 H=64 | inference | 0.2329 / 0.2843 | 0.9421 / 1.2198 | — | 4.05x (>= 3.75) | 4.29x (>= 3.68) | `HERO` |
| packed T=16 B=8 H=64 | training | 0.6300 / 0.7691 | 4.3187 / 5.4672 | — | 6.85x (>= 6.30) | 7.11x (>= 6.84) | `HERO` |
| packed T=16 B=8 H=256 | inference | 0.3717 / 0.5020 | 1.1451 / 1.5351 | — | 3.08x (>= 3.01) | 3.06x (>= 2.57) | `HERO` |
| packed T=16 B=8 H=256 | training | 1.0500 / 1.1493 | 4.6757 / 6.1383 | — | 4.45x (>= 4.26) | 5.34x (>= 4.92) | `HERO` |
| packed T=16 B=64 H=64 | inference | 0.3696 / 0.3879 | 1.0349 / 1.2766 | — | 2.80x (>= 2.52) | 3.29x (>= 3.20) | `HERO` |
| packed T=16 B=64 H=64 | training | 1.1781 / 1.3180 | 6.3905 / 9.7776 | — | 5.42x (>= 4.44) | 7.42x (>= 6.08) | `HERO` |
| packed T=16 B=64 H=256 | inference | 1.0056 / 1.0664 | 1.9735 / 2.5038 | — | 1.96x (>= 1.92) | 2.35x (>= 2.24) | `HERO` |
| packed T=16 B=64 H=256 | training | 2.5200 / 2.8671 | 10.8669 / 13.8718 | — | 4.31x (>= 4.14) | 4.84x (>= 4.23) | `HERO` |
| packed T=128 B=8 H=64 | inference | 0.3787 / 0.4253 | 6.8830 / 8.1732 | — | 18.18x (>= 16.71) | 19.22x (>= 17.84) | `HERO` |
| packed T=128 B=8 H=64 | training | 1.2562 / 1.5915 | 48.8659 / 56.2039 | — | 38.90x (>= 36.92) | 35.31x (>= 32.91) | `HERO` |
| packed T=128 B=8 H=256 | inference | 1.0903 / 1.3389 | 8.2593 / 10.2554 | — | 7.58x (>= 7.07) | 7.66x (>= 6.65) | `HERO` |
| packed T=128 B=8 H=256 | training | 2.5302 / 2.7709 | 47.3997 / 54.4650 | — | 18.73x (>= 18.13) | 19.66x (>= 18.78) | `HERO` |
| packed T=128 B=64 H=64 | inference | 0.7833 / 0.8491 | 6.7991 / 10.1505 | — | 8.68x (>= 8.26) | 11.95x (>= 11.10) | `HERO` |
| packed T=128 B=64 H=64 | training | 2.2813 / 2.5268 | 49.7372 / 55.8273 | — | 21.80x (>= 21.35) | 22.09x (>= 21.50) | `HERO` |
| packed T=128 B=64 H=256 | inference | 7.0306 / 9.0374 | 19.2524 / 22.2269 | — | 2.74x (>= 2.64) | 2.46x (>= 2.27) | `HERO` |
| packed T=128 B=64 H=256 | training | 19.4388 / 20.8523 | 116.1011 / 128.5073 | — | 5.97x (>= 5.86) | 6.16x (>= 5.58) | `HERO` |
| packed T=512 B=8 H=64 | inference | 0.5923 / 0.6293 | 23.0281 / 27.3892 | — | 38.88x (>= 36.32) | 43.52x (>= 40.34) | `HERO` |
| packed T=512 B=8 H=64 | training | 1.6748 / 1.7908 | 173.0447 / 198.2034 | — | 103.33x (>= 100.91) | 110.68x (>= 103.34) | `HERO` |
| packed T=512 B=8 H=256 | inference | 3.5882 / 4.3765 | 30.1828 / 38.4248 | — | 8.41x (>= 8.15) | 8.78x (>= 7.59) | `HERO` |
| packed T=512 B=8 H=256 | training | 9.5537 / 10.8697 | 242.0112 / 255.8464 | — | 25.33x (>= 24.67) | 23.54x (>= 21.18) | `HERO` |
| packed T=512 B=64 H=64 | inference | 2.8798 / 4.5760 | 33.2232 / 41.7454 | — | 11.54x (>= 11.07) | 9.12x (>= 8.07) | `HERO` |
| packed T=512 B=64 H=64 | training | 10.8337 / 11.7737 | 304.3438 / 363.3156 | — | 28.09x (>= 27.67) | 30.86x (>= 28.04) | `HERO` |
| packed T=512 B=64 H=256 | inference | 32.3561 / 35.5456 | 80.0166 / 87.4551 | — | 2.47x (>= 2.37) | 2.46x (>= 2.38) | `HERO` |
| packed T=512 B=64 H=256 | training | 76.3786 / 108.4074 | 3419.4172 / 4090.8378 | — | 44.77x (>= 42.78) | 37.74x (>= 32.22) | `HERO` |
<!-- b1-scan:end -->

### Information only (development server)

This trial ran before the tiered gate existed: one median per row from 9 timing blocks, no p95, no significance test, and no
`torch.compile`. Its "Result" column applies the original rule only.

<!-- b1-scan-trial:begin -->
**Information only, not the gate**. **VERIFIED (local)** 2026-12-22 03:26, `python python/benchmarks/bench_b1_scan.py --no-compile`. Linux-6.18.44-fc-v3140-x86_64-with-glibc2.39, x86_64, Python 3.13.18, PyTorch 2.16.0+cu132, 2 threads, CPU capability AVX512, 35 minutes.

| Layer | Rows passed | Speedup | Median | Result |
| :--- | :--- | :--- | :--- | :--- |
| MinGRU | 56 of 60 | 0.84x to 50.24x | 3.53x | `NOT ADOPTED` |
| MinLSTM | 56 of 60 | 1.09x to 30.89x | 3.30x | `NOT ADOPTED` |
| QRNN | 51 of 60 | 1.02x to 19.45x | 2.10x | `NOT ADOPTED` |
| RGLRU | 56 of 60 | 1.05x to 29.65x | 2.73x | `NOT ADOPTED` |
| LRU | 59 of 60 | 1.23x to 41.38x | 3.54x | `NOT ADOPTED` |
| IndRNN | 58 of 60 | 1.12x to 41.05x | 3.83x | `NOT ADOPTED` |
| SRU | 59 of 60 | 1.22x to 71.78x | 5.00x | `NOT ADOPTED` |

#### MinGRU

| Shape | Mode | `alrust` (ms) | PyTorch loop (ms) | `torch.compile` (ms) | Speedup | Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| dense T=16 B=1 H=64 | inference | 0.0528 | 0.1643 | — | 3.11x | `PASS` |
| dense T=16 B=1 H=64 | training | 0.3158 | 1.1868 | — | 3.76x | `PASS` |
| dense T=16 B=1 H=256 | inference | 0.1164 | 0.2513 | — | 2.16x | `PASS` |
| dense T=16 B=1 H=256 | training | 0.6299 | 1.3903 | — | 2.21x | `PASS` |
| dense T=16 B=8 H=64 | inference | 0.0836 | 0.2948 | — | 3.53x | `PASS` |
| dense T=16 B=8 H=64 | training | 0.8138 | 2.0043 | — | 2.46x | `PASS` |
| dense T=16 B=8 H=256 | inference | 0.5074 | 0.8033 | — | 1.58x | `PASS` |
| dense T=16 B=8 H=256 | training | 1.4242 | 2.4978 | — | 1.75x | `PASS` |
| dense T=16 B=64 H=64 | inference | 0.3868 | 0.5940 | — | 1.54x | `PASS` |
| dense T=16 B=64 H=64 | training | 1.2971 | 2.8059 | — | 2.16x | `PASS` |
| dense T=16 B=64 H=256 | inference | 2.6389 | 2.2143 | — | 0.84x | `BELOW GATE` |
| dense T=16 B=64 H=256 | training | 4.9536 | 8.7318 | — | 1.76x | `PASS` |
| dense T=128 B=1 H=64 | inference | 0.0901 | 0.9629 | — | 10.69x | `PASS` |
| dense T=128 B=1 H=64 | training | 0.5449 | 6.7914 | — | 12.46x | `PASS` |
| dense T=128 B=1 H=256 | inference | 0.3869 | 1.5027 | — | 3.88x | `PASS` |
| dense T=128 B=1 H=256 | training | 1.1904 | 8.7786 | — | 7.37x | `PASS` |
| dense T=128 B=8 H=64 | inference | 0.3659 | 1.5187 | — | 4.15x | `PASS` |
| dense T=128 B=8 H=64 | training | 1.4681 | 12.9127 | — | 8.80x | `PASS` |
| dense T=128 B=8 H=256 | inference | 2.2118 | 3.8757 | — | 1.75x | `PASS` |
| dense T=128 B=8 H=256 | training | 5.9157 | 33.4046 | — | 5.65x | `PASS` |
| dense T=128 B=64 H=64 | inference | 2.0911 | 3.7233 | — | 1.78x | `PASS` |
| dense T=128 B=64 H=64 | training | 6.3985 | 68.1201 | — | 10.65x | `PASS` |
| dense T=128 B=64 H=256 | inference | 17.0234 | 19.5709 | — | 1.15x | `BELOW GATE` |
| dense T=128 B=64 H=256 | training | 41.8052 | 277.1208 | — | 6.63x | `PASS` |
| dense T=512 B=1 H=64 | inference | 0.1934 | 4.0578 | — | 20.98x | `PASS` |
| dense T=512 B=1 H=64 | training | 0.8877 | 39.0808 | — | 44.03x | `PASS` |
| dense T=512 B=1 H=256 | inference | 1.1308 | 5.3692 | — | 4.75x | `PASS` |
| dense T=512 B=1 H=256 | training | 3.1891 | 81.7967 | — | 25.65x | `PASS` |
| dense T=512 B=8 H=64 | inference | 1.3663 | 8.3912 | — | 6.14x | `PASS` |
| dense T=512 B=8 H=64 | training | 3.3532 | 99.9354 | — | 29.80x | `PASS` |
| dense T=512 B=8 H=256 | inference | 7.7371 | 18.5364 | — | 2.40x | `PASS` |
| dense T=512 B=8 H=256 | training | 23.0873 | 535.7335 | — | 23.20x | `PASS` |
| dense T=512 B=64 H=64 | inference | 7.8236 | 17.6076 | — | 2.25x | `PASS` |
| dense T=512 B=64 H=64 | training | 21.7602 | 823.0410 | — | 37.82x | `PASS` |
| dense T=512 B=64 H=256 | inference | 70.9856 | 95.8852 | — | 1.35x | `PASS` |
| dense T=512 B=64 H=256 | training | 163.5311 | 4348.7856 | — | 26.59x | `PASS` |
| packed T=16 B=8 H=64 | inference | 0.1244 | 0.3289 | — | 2.64x | `PASS` |
| packed T=16 B=8 H=64 | training | 0.7078 | 1.7041 | — | 2.41x | `PASS` |
| packed T=16 B=8 H=256 | inference | 0.3940 | 0.6601 | — | 1.68x | `PASS` |
| packed T=16 B=8 H=256 | training | 1.3461 | 2.7622 | — | 2.05x | `PASS` |
| packed T=16 B=64 H=64 | inference | 0.2614 | 0.5160 | — | 1.97x | `PASS` |
| packed T=16 B=64 H=64 | training | 1.2438 | 3.0803 | — | 2.48x | `PASS` |
| packed T=16 B=64 H=256 | inference | 1.4094 | 1.7672 | — | 1.25x | `BELOW GATE` |
| packed T=16 B=64 H=256 | training | 3.8078 | 6.8213 | — | 1.79x | `PASS` |
| packed T=128 B=8 H=64 | inference | 0.2711 | 1.6459 | — | 6.07x | `PASS` |
| packed T=128 B=8 H=64 | training | 1.0847 | 12.9804 | — | 11.97x | `PASS` |
| packed T=128 B=8 H=256 | inference | 1.5821 | 2.7262 | — | 1.72x | `PASS` |
| packed T=128 B=8 H=256 | training | 3.2204 | 17.1773 | — | 5.33x | `PASS` |
| packed T=128 B=64 H=64 | inference | 1.4731 | 3.7647 | — | 2.56x | `PASS` |
| packed T=128 B=64 H=64 | training | 3.8303 | 39.5433 | — | 10.32x | `PASS` |
| packed T=128 B=64 H=256 | inference | 15.2044 | 19.6428 | — | 1.29x | `BELOW GATE` |
| packed T=128 B=64 H=256 | training | 24.8755 | 201.5203 | — | 8.10x | `PASS` |
| packed T=512 B=8 H=64 | inference | 1.0940 | 8.6939 | — | 7.95x | `PASS` |
| packed T=512 B=8 H=64 | training | 3.2297 | 90.7369 | — | 28.09x | `PASS` |
| packed T=512 B=8 H=256 | inference | 5.9170 | 12.2957 | — | 2.08x | `PASS` |
| packed T=512 B=8 H=256 | training | 14.4136 | 358.6921 | — | 24.89x | `PASS` |
| packed T=512 B=64 H=64 | inference | 4.9294 | 16.7054 | — | 3.39x | `PASS` |
| packed T=512 B=64 H=64 | training | 11.7582 | 590.7772 | — | 50.24x | `PASS` |
| packed T=512 B=64 H=256 | inference | 40.3670 | 61.8793 | — | 1.53x | `PASS` |
| packed T=512 B=64 H=256 | training | 109.9254 | 2649.4485 | — | 24.10x | `PASS` |

#### MinLSTM

| Shape | Mode | `alrust` (ms) | PyTorch loop (ms) | `torch.compile` (ms) | Speedup | Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| dense T=16 B=1 H=64 | inference | 0.0684 | 0.2594 | — | 3.79x | `PASS` |
| dense T=16 B=1 H=64 | training | 0.4803 | 1.6534 | — | 3.44x | `PASS` |
| dense T=16 B=1 H=256 | inference | 0.1839 | 0.4848 | — | 2.64x | `PASS` |
| dense T=16 B=1 H=256 | training | 0.8201 | 1.8019 | — | 2.20x | `PASS` |
| dense T=16 B=8 H=64 | inference | 0.1263 | 0.4210 | — | 3.33x | `PASS` |
| dense T=16 B=8 H=64 | training | 0.6408 | 1.7483 | — | 2.73x | `PASS` |
| dense T=16 B=8 H=256 | inference | 0.6423 | 0.9122 | — | 1.42x | `PASS` |
| dense T=16 B=8 H=256 | training | 1.7155 | 3.0708 | — | 1.79x | `PASS` |
| dense T=16 B=64 H=64 | inference | 0.5190 | 0.7311 | — | 1.41x | `PASS` |
| dense T=16 B=64 H=64 | training | 1.7934 | 3.3300 | — | 1.86x | `PASS` |
| dense T=16 B=64 H=256 | inference | 2.7735 | 3.1588 | — | 1.14x | `BELOW GATE` |
| dense T=16 B=64 H=256 | training | 6.5310 | 11.8473 | — | 1.81x | `PASS` |
| dense T=128 B=1 H=64 | inference | 0.1069 | 0.9225 | — | 8.63x | `PASS` |
| dense T=128 B=1 H=64 | training | 0.4068 | 5.4865 | — | 13.49x | `PASS` |
| dense T=128 B=1 H=256 | inference | 0.4884 | 1.5101 | — | 3.09x | `PASS` |
| dense T=128 B=1 H=256 | training | 1.7578 | 11.3422 | — | 6.45x | `PASS` |
| dense T=128 B=8 H=64 | inference | 0.5960 | 1.9641 | — | 3.30x | `PASS` |
| dense T=128 B=8 H=64 | training | 1.9703 | 9.8509 | — | 5.00x | `PASS` |
| dense T=128 B=8 H=256 | inference | 2.9890 | 4.0505 | — | 1.36x | `PASS` |
| dense T=128 B=8 H=256 | training | 6.9710 | 32.4052 | — | 4.65x | `PASS` |
| dense T=128 B=64 H=64 | inference | 2.8548 | 4.7976 | — | 1.68x | `PASS` |
| dense T=128 B=64 H=64 | training | 8.6976 | 67.7202 | — | 7.79x | `PASS` |
| dense T=128 B=64 H=256 | inference | 28.1517 | 35.3784 | — | 1.26x | `BELOW GATE` |
| dense T=128 B=64 H=256 | training | 58.8995 | 254.4183 | — | 4.32x | `PASS` |
| dense T=512 B=1 H=64 | inference | 0.2309 | 3.4679 | — | 15.02x | `PASS` |
| dense T=512 B=1 H=64 | training | 1.2132 | 32.8094 | — | 27.04x | `PASS` |
| dense T=512 B=1 H=256 | inference | 2.1935 | 6.6141 | — | 3.02x | `PASS` |
| dense T=512 B=1 H=256 | training | 4.5617 | 70.3322 | — | 15.42x | `PASS` |
| dense T=512 B=8 H=64 | inference | 2.0502 | 8.0237 | — | 3.91x | `PASS` |
| dense T=512 B=8 H=64 | training | 4.2092 | 81.4530 | — | 19.35x | `PASS` |
| dense T=512 B=8 H=256 | inference | 12.9443 | 16.4809 | — | 1.27x | `BELOW GATE` |
| dense T=512 B=8 H=256 | training | 35.0358 | 446.4206 | — | 12.74x | `PASS` |
| dense T=512 B=64 H=64 | inference | 12.0284 | 23.0596 | — | 1.92x | `PASS` |
| dense T=512 B=64 H=64 | training | 34.3821 | 879.4357 | — | 25.58x | `PASS` |
| dense T=512 B=64 H=256 | inference | 85.6234 | 173.0388 | — | 2.02x | `PASS` |
| dense T=512 B=64 H=256 | training | 197.9968 | 3949.4391 | — | 19.95x | `PASS` |
| packed T=16 B=8 H=64 | inference | 0.1190 | 0.2955 | — | 2.48x | `PASS` |
| packed T=16 B=8 H=64 | training | 0.4014 | 1.3538 | — | 3.37x | `PASS` |
| packed T=16 B=8 H=256 | inference | 0.6014 | 0.9620 | — | 1.60x | `PASS` |
| packed T=16 B=8 H=256 | training | 1.3710 | 3.1580 | — | 2.30x | `PASS` |
| packed T=16 B=64 H=64 | inference | 0.3921 | 0.6541 | — | 1.67x | `PASS` |
| packed T=16 B=64 H=64 | training | 1.5311 | 3.1438 | — | 2.05x | `PASS` |
| packed T=16 B=64 H=256 | inference | 2.2486 | 2.4550 | — | 1.09x | `BELOW GATE` |
| packed T=16 B=64 H=256 | training | 4.7603 | 8.0984 | — | 1.70x | `PASS` |
| packed T=128 B=8 H=64 | inference | 0.3981 | 2.1880 | — | 5.50x | `PASS` |
| packed T=128 B=8 H=64 | training | 1.3269 | 11.2917 | — | 8.51x | `PASS` |
| packed T=128 B=8 H=256 | inference | 2.2471 | 3.5663 | — | 1.59x | `PASS` |
| packed T=128 B=8 H=256 | training | 5.9188 | 23.7102 | — | 4.01x | `PASS` |
| packed T=128 B=64 H=64 | inference | 1.6663 | 3.6544 | — | 2.19x | `PASS` |
| packed T=128 B=64 H=64 | training | 5.5275 | 44.4405 | — | 8.04x | `PASS` |
| packed T=128 B=64 H=256 | inference | 16.0033 | 21.3437 | — | 1.33x | `PASS` |
| packed T=128 B=64 H=256 | training | 35.2885 | 202.2254 | — | 5.73x | `PASS` |
| packed T=512 B=8 H=64 | inference | 1.3650 | 6.4354 | — | 4.71x | `PASS` |
| packed T=512 B=8 H=64 | training | 3.9104 | 73.7329 | — | 18.86x | `PASS` |
| packed T=512 B=8 H=256 | inference | 9.6954 | 15.2388 | — | 1.57x | `PASS` |
| packed T=512 B=8 H=256 | training | 20.2568 | 353.7173 | — | 17.46x | `PASS` |
| packed T=512 B=64 H=64 | inference | 7.8806 | 20.0633 | — | 2.55x | `PASS` |
| packed T=512 B=64 H=64 | training | 18.2944 | 565.0542 | — | 30.89x | `PASS` |
| packed T=512 B=64 H=256 | inference | 57.1887 | 89.9138 | — | 1.57x | `PASS` |
| packed T=512 B=64 H=256 | training | 123.2268 | 2067.6817 | — | 16.78x | `PASS` |

#### QRNN

| Shape | Mode | `alrust` (ms) | PyTorch loop (ms) | `torch.compile` (ms) | Speedup | Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| dense T=16 B=1 H=64 | inference | 0.0960 | 0.2240 | — | 2.33x | `PASS` |
| dense T=16 B=1 H=64 | training | 0.4101 | 1.1490 | — | 2.80x | `PASS` |
| dense T=16 B=1 H=256 | inference | 0.4461 | 0.6414 | — | 1.44x | `PASS` |
| dense T=16 B=1 H=256 | training | 1.2599 | 1.7894 | — | 1.42x | `PASS` |
| dense T=16 B=8 H=64 | inference | 0.2486 | 0.3924 | — | 1.58x | `PASS` |
| dense T=16 B=8 H=64 | training | 0.6673 | 1.6078 | — | 2.41x | `PASS` |
| dense T=16 B=8 H=256 | inference | 1.3009 | 1.4452 | — | 1.11x | `BELOW GATE` |
| dense T=16 B=8 H=256 | training | 2.4518 | 3.3834 | — | 1.38x | `PASS` |
| dense T=16 B=64 H=64 | inference | 0.8969 | 0.9182 | — | 1.02x | `BELOW GATE` |
| dense T=16 B=64 H=64 | training | 2.0989 | 3.0730 | — | 1.46x | `PASS` |
| dense T=16 B=64 H=256 | inference | 5.0757 | 5.6975 | — | 1.12x | `BELOW GATE` |
| dense T=16 B=64 H=256 | training | 10.4813 | 14.4600 | — | 1.38x | `PASS` |
| dense T=128 B=1 H=64 | inference | 0.1907 | 1.1732 | — | 6.15x | `PASS` |
| dense T=128 B=1 H=64 | training | 0.7007 | 5.8353 | — | 8.33x | `PASS` |
| dense T=128 B=1 H=256 | inference | 0.9611 | 1.8450 | — | 1.92x | `PASS` |
| dense T=128 B=1 H=256 | training | 2.0061 | 8.8273 | — | 4.40x | `PASS` |
| dense T=128 B=8 H=64 | inference | 1.0404 | 2.0944 | — | 2.01x | `PASS` |
| dense T=128 B=8 H=64 | training | 2.1337 | 10.8296 | — | 5.08x | `PASS` |
| dense T=128 B=8 H=256 | inference | 5.2492 | 6.4089 | — | 1.22x | `BELOW GATE` |
| dense T=128 B=8 H=256 | training | 11.9379 | 38.0145 | — | 3.18x | `PASS` |
| dense T=128 B=64 H=64 | inference | 4.5074 | 6.5975 | — | 1.46x | `PASS` |
| dense T=128 B=64 H=64 | training | 10.6375 | 49.7369 | — | 4.68x | `PASS` |
| dense T=128 B=64 H=256 | inference | 39.7975 | 50.5162 | — | 1.27x | `BELOW GATE` |
| dense T=128 B=64 H=256 | training | 91.1801 | 297.9616 | — | 3.27x | `PASS` |
| dense T=512 B=1 H=64 | inference | 0.5549 | 4.1126 | — | 7.41x | `PASS` |
| dense T=512 B=1 H=64 | training | 1.4705 | 27.6823 | — | 18.83x | `PASS` |
| dense T=512 B=1 H=256 | inference | 2.8188 | 6.1271 | — | 2.17x | `PASS` |
| dense T=512 B=1 H=256 | training | 6.0860 | 52.6831 | — | 8.66x | `PASS` |
| dense T=512 B=8 H=64 | inference | 2.7630 | 6.4331 | — | 2.33x | `PASS` |
| dense T=512 B=8 H=64 | training | 7.4218 | 101.4799 | — | 13.67x | `PASS` |
| dense T=512 B=8 H=256 | inference | 27.5182 | 31.7968 | — | 1.16x | `BELOW GATE` |
| dense T=512 B=8 H=256 | training | 59.2599 | 488.8536 | — | 8.25x | `PASS` |
| dense T=512 B=64 H=64 | inference | 22.1792 | 33.2622 | — | 1.50x | `PASS` |
| dense T=512 B=64 H=64 | training | 55.0329 | 828.8904 | — | 15.06x | `PASS` |
| dense T=512 B=64 H=256 | inference | 183.0594 | 260.9084 | — | 1.43x | `PASS` |
| dense T=512 B=64 H=256 | training | 360.6382 | 4681.6132 | — | 12.98x | `PASS` |
| packed T=16 B=8 H=64 | inference | 0.3133 | 0.5369 | — | 1.71x | `PASS` |
| packed T=16 B=8 H=64 | training | 1.0348 | 1.8581 | — | 1.80x | `PASS` |
| packed T=16 B=8 H=256 | inference | 0.9946 | 1.1527 | — | 1.16x | `BELOW GATE` |
| packed T=16 B=8 H=256 | training | 1.8686 | 2.7642 | — | 1.48x | `PASS` |
| packed T=16 B=64 H=64 | inference | 0.7563 | 0.9658 | — | 1.28x | `BELOW GATE` |
| packed T=16 B=64 H=64 | training | 1.6962 | 3.0337 | — | 1.79x | `PASS` |
| packed T=16 B=64 H=256 | inference | 3.5582 | 4.5357 | — | 1.27x | `BELOW GATE` |
| packed T=16 B=64 H=256 | training | 7.3194 | 9.5757 | — | 1.31x | `PASS` |
| packed T=128 B=8 H=64 | inference | 0.7241 | 1.9525 | — | 2.70x | `PASS` |
| packed T=128 B=8 H=64 | training | 1.7877 | 11.9112 | — | 6.66x | `PASS` |
| packed T=128 B=8 H=256 | inference | 3.4615 | 4.9187 | — | 1.42x | `PASS` |
| packed T=128 B=8 H=256 | training | 8.0054 | 23.5214 | — | 2.94x | `PASS` |
| packed T=128 B=64 H=64 | inference | 3.3330 | 5.1347 | — | 1.54x | `PASS` |
| packed T=128 B=64 H=64 | training | 6.9570 | 34.7423 | — | 4.99x | `PASS` |
| packed T=128 B=64 H=256 | inference | 28.6868 | 37.6495 | — | 1.31x | `PASS` |
| packed T=128 B=64 H=256 | training | 59.4673 | 213.9125 | — | 3.60x | `PASS` |
| packed T=512 B=8 H=64 | inference | 2.0619 | 6.7359 | — | 3.27x | `PASS` |
| packed T=512 B=8 H=64 | training | 5.3593 | 67.6729 | — | 12.63x | `PASS` |
| packed T=512 B=8 H=256 | inference | 14.6138 | 22.0439 | — | 1.51x | `PASS` |
| packed T=512 B=8 H=256 | training | 29.3349 | 301.6942 | — | 10.28x | `PASS` |
| packed T=512 B=64 H=64 | inference | 11.8362 | 21.9731 | — | 1.86x | `PASS` |
| packed T=512 B=64 H=64 | training | 27.6961 | 538.6557 | — | 19.45x | `PASS` |
| packed T=512 B=64 H=256 | inference | 94.4647 | 198.5901 | — | 2.10x | `PASS` |
| packed T=512 B=64 H=256 | training | 197.8387 | 2023.8751 | — | 10.23x | `PASS` |

#### RGLRU

| Shape | Mode | `alrust` (ms) | PyTorch loop (ms) | `torch.compile` (ms) | Speedup | Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| dense T=16 B=1 H=64 | inference | 0.0471 | 0.1842 | — | 3.91x | `PASS` |
| dense T=16 B=1 H=64 | training | 0.2772 | 1.0786 | — | 3.89x | `PASS` |
| dense T=16 B=1 H=256 | inference | 0.1267 | 0.2760 | — | 2.18x | `PASS` |
| dense T=16 B=1 H=256 | training | 0.5576 | 1.2336 | — | 2.21x | `PASS` |
| dense T=16 B=8 H=64 | inference | 0.1085 | 0.2636 | — | 2.43x | `PASS` |
| dense T=16 B=8 H=64 | training | 0.4266 | 1.2915 | — | 3.03x | `PASS` |
| dense T=16 B=8 H=256 | inference | 0.4287 | 0.7967 | — | 1.86x | `PASS` |
| dense T=16 B=8 H=256 | training | 1.5511 | 2.6595 | — | 1.71x | `PASS` |
| dense T=16 B=64 H=64 | inference | 0.6106 | 0.7330 | — | 1.20x | `BELOW GATE` |
| dense T=16 B=64 H=64 | training | 1.9450 | 3.1105 | — | 1.60x | `PASS` |
| dense T=16 B=64 H=256 | inference | 2.7338 | 2.8794 | — | 1.05x | `BELOW GATE` |
| dense T=16 B=64 H=256 | training | 6.5684 | 9.1928 | — | 1.40x | `PASS` |
| dense T=128 B=1 H=64 | inference | 0.1212 | 0.9228 | — | 7.61x | `PASS` |
| dense T=128 B=1 H=64 | training | 0.4784 | 5.6849 | — | 11.88x | `PASS` |
| dense T=128 B=1 H=256 | inference | 0.4328 | 1.5404 | — | 3.56x | `PASS` |
| dense T=128 B=1 H=256 | training | 1.3266 | 8.4017 | — | 6.33x | `PASS` |
| dense T=128 B=8 H=64 | inference | 0.5962 | 1.3939 | — | 2.34x | `PASS` |
| dense T=128 B=8 H=64 | training | 1.7714 | 9.8768 | — | 5.58x | `PASS` |
| dense T=128 B=8 H=256 | inference | 2.6963 | 3.6840 | — | 1.37x | `PASS` |
| dense T=128 B=8 H=256 | training | 6.0914 | 23.6275 | — | 3.88x | `PASS` |
| dense T=128 B=64 H=64 | inference | 3.5449 | 5.0936 | — | 1.44x | `PASS` |
| dense T=128 B=64 H=64 | training | 8.9564 | 53.5049 | — | 5.97x | `PASS` |
| dense T=128 B=64 H=256 | inference | 21.2860 | 26.3762 | — | 1.24x | `BELOW GATE` |
| dense T=128 B=64 H=256 | training | 46.3703 | 254.4972 | — | 5.49x | `PASS` |
| dense T=512 B=1 H=64 | inference | 0.2898 | 3.4194 | — | 11.80x | `PASS` |
| dense T=512 B=1 H=64 | training | 1.0021 | 26.9557 | — | 26.90x | `PASS` |
| dense T=512 B=1 H=256 | inference | 1.6324 | 4.4584 | — | 2.73x | `PASS` |
| dense T=512 B=1 H=256 | training | 3.7733 | 43.9611 | — | 11.65x | `PASS` |
| dense T=512 B=8 H=64 | inference | 2.0353 | 5.4419 | — | 2.67x | `PASS` |
| dense T=512 B=8 H=64 | training | 5.9501 | 70.4808 | — | 11.85x | `PASS` |
| dense T=512 B=8 H=256 | inference | 9.8978 | 16.1797 | — | 1.63x | `PASS` |
| dense T=512 B=8 H=256 | training | 25.0655 | 455.4657 | — | 18.17x | `PASS` |
| dense T=512 B=64 H=64 | inference | 13.3390 | 22.8169 | — | 1.71x | `PASS` |
| dense T=512 B=64 H=64 | training | 33.8695 | 813.8695 | — | 24.03x | `PASS` |
| dense T=512 B=64 H=256 | inference | 75.6456 | 192.6328 | — | 2.55x | `PASS` |
| dense T=512 B=64 H=256 | training | 167.7870 | 4040.8650 | — | 24.08x | `PASS` |
| packed T=16 B=8 H=64 | inference | 0.1336 | 0.3211 | — | 2.40x | `PASS` |
| packed T=16 B=8 H=64 | training | 0.4407 | 1.3979 | — | 3.17x | `PASS` |
| packed T=16 B=8 H=256 | inference | 0.3574 | 0.6131 | — | 1.72x | `PASS` |
| packed T=16 B=8 H=256 | training | 1.0679 | 2.1696 | — | 2.03x | `PASS` |
| packed T=16 B=64 H=64 | inference | 0.3815 | 0.5762 | — | 1.51x | `PASS` |
| packed T=16 B=64 H=64 | training | 1.3466 | 2.8074 | — | 2.08x | `PASS` |
| packed T=16 B=64 H=256 | inference | 1.6936 | 1.9326 | — | 1.14x | `BELOW GATE` |
| packed T=16 B=64 H=256 | training | 4.2737 | 6.6644 | — | 1.56x | `PASS` |
| packed T=128 B=8 H=64 | inference | 0.4255 | 1.7086 | — | 4.02x | `PASS` |
| packed T=128 B=8 H=64 | training | 1.3929 | 10.3343 | — | 7.42x | `PASS` |
| packed T=128 B=8 H=256 | inference | 1.8413 | 3.0291 | — | 1.65x | `PASS` |
| packed T=128 B=8 H=256 | training | 4.4356 | 19.0031 | — | 4.28x | `PASS` |
| packed T=128 B=64 H=64 | inference | 2.2032 | 3.6951 | — | 1.68x | `PASS` |
| packed T=128 B=64 H=64 | training | 5.9594 | 32.8932 | — | 5.52x | `PASS` |
| packed T=128 B=64 H=256 | inference | 12.2688 | 18.5674 | — | 1.51x | `PASS` |
| packed T=128 B=64 H=256 | training | 31.7778 | 189.3839 | — | 5.96x | `PASS` |
| packed T=512 B=8 H=64 | inference | 1.5120 | 5.9193 | — | 3.91x | `PASS` |
| packed T=512 B=8 H=64 | training | 4.2317 | 67.8120 | — | 16.02x | `PASS` |
| packed T=512 B=8 H=256 | inference | 6.6252 | 12.6716 | — | 1.91x | `PASS` |
| packed T=512 B=8 H=256 | training | 16.1181 | 265.7236 | — | 16.49x | `PASS` |
| packed T=512 B=64 H=64 | inference | 8.2562 | 17.4485 | — | 2.11x | `PASS` |
| packed T=512 B=64 H=64 | training | 18.2713 | 541.7272 | — | 29.65x | `PASS` |
| packed T=512 B=64 H=256 | inference | 45.5564 | 71.1315 | — | 1.56x | `PASS` |
| packed T=512 B=64 H=256 | training | 98.4369 | 1902.3784 | — | 19.33x | `PASS` |

#### LRU

| Shape | Mode | `alrust` (ms) | PyTorch loop (ms) | `torch.compile` (ms) | Speedup | Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| dense T=16 B=1 H=64 | inference | 0.1254 | 0.4435 | — | 3.54x | `PASS` |
| dense T=16 B=1 H=64 | training | 0.7531 | 2.5714 | — | 3.41x | `PASS` |
| dense T=16 B=1 H=256 | inference | 0.4907 | 0.8393 | — | 1.71x | `PASS` |
| dense T=16 B=1 H=256 | training | 1.6871 | 3.2015 | — | 1.90x | `PASS` |
| dense T=16 B=8 H=64 | inference | 0.2289 | 0.6187 | — | 2.70x | `PASS` |
| dense T=16 B=8 H=64 | training | 1.0066 | 2.8462 | — | 2.83x | `PASS` |
| dense T=16 B=8 H=256 | inference | 0.8604 | 1.3987 | — | 1.63x | `PASS` |
| dense T=16 B=8 H=256 | training | 2.6668 | 5.0437 | — | 1.89x | `PASS` |
| dense T=16 B=64 H=64 | inference | 0.9251 | 1.5895 | — | 1.72x | `PASS` |
| dense T=16 B=64 H=64 | training | 2.4787 | 5.1884 | — | 2.09x | `PASS` |
| dense T=16 B=64 H=256 | inference | 3.9850 | 4.9099 | — | 1.23x | `BELOW GATE` |
| dense T=16 B=64 H=256 | training | 11.4142 | 18.1030 | — | 1.59x | `PASS` |
| dense T=128 B=1 H=64 | inference | 0.2085 | 2.7512 | — | 13.19x | `PASS` |
| dense T=128 B=1 H=64 | training | 1.0041 | 14.5391 | — | 14.48x | `PASS` |
| dense T=128 B=1 H=256 | inference | 0.9210 | 3.7869 | — | 4.11x | `PASS` |
| dense T=128 B=1 H=256 | training | 2.8689 | 19.0162 | — | 6.63x | `PASS` |
| dense T=128 B=8 H=64 | inference | 0.8209 | 3.9784 | — | 4.85x | `PASS` |
| dense T=128 B=8 H=64 | training | 2.4995 | 20.5206 | — | 8.21x | `PASS` |
| dense T=128 B=8 H=256 | inference | 3.9450 | 8.5869 | — | 2.18x | `PASS` |
| dense T=128 B=8 H=256 | training | 10.5277 | 50.2277 | — | 4.77x | `PASS` |
| dense T=128 B=64 H=64 | inference | 3.5915 | 10.3521 | — | 2.88x | `PASS` |
| dense T=128 B=64 H=64 | training | 11.6090 | 87.7889 | — | 7.56x | `PASS` |
| dense T=128 B=64 H=256 | inference | 28.6901 | 38.3470 | — | 1.34x | `PASS` |
| dense T=128 B=64 H=256 | training | 75.2078 | 292.8849 | — | 3.89x | `PASS` |
| dense T=512 B=1 H=64 | inference | 0.4433 | 11.1341 | — | 25.12x | `PASS` |
| dense T=512 B=1 H=64 | training | 1.8886 | 78.1566 | — | 41.38x | `PASS` |
| dense T=512 B=1 H=256 | inference | 3.1213 | 17.0130 | — | 5.45x | `PASS` |
| dense T=512 B=1 H=256 | training | 8.0744 | 107.2037 | — | 13.28x | `PASS` |
| dense T=512 B=8 H=64 | inference | 2.1226 | 16.0405 | — | 7.56x | `PASS` |
| dense T=512 B=8 H=64 | training | 5.7608 | 149.9918 | — | 26.04x | `PASS` |
| dense T=512 B=8 H=256 | inference | 14.6942 | 33.5790 | — | 2.29x | `PASS` |
| dense T=512 B=8 H=256 | training | 38.8590 | 489.0526 | — | 12.59x | `PASS` |
| dense T=512 B=64 H=64 | inference | 15.7592 | 43.2082 | — | 2.74x | `PASS` |
| dense T=512 B=64 H=64 | training | 44.0037 | 853.4338 | — | 19.39x | `PASS` |
| dense T=512 B=64 H=256 | inference | 117.3867 | 174.2031 | — | 1.48x | `PASS` |
| dense T=512 B=64 H=256 | training | 320.5843 | 13086.2942 | — | 40.82x | `PASS` |
| packed T=16 B=8 H=64 | inference | 0.3583 | 0.8862 | — | 2.47x | `PASS` |
| packed T=16 B=8 H=64 | training | 1.7247 | 4.5226 | — | 2.62x | `PASS` |
| packed T=16 B=8 H=256 | inference | 0.9638 | 1.5316 | — | 1.59x | `PASS` |
| packed T=16 B=8 H=256 | training | 2.4575 | 4.7557 | — | 1.94x | `PASS` |
| packed T=16 B=64 H=64 | inference | 0.7649 | 1.4951 | — | 1.95x | `PASS` |
| packed T=16 B=64 H=64 | training | 2.1837 | 5.6776 | — | 2.60x | `PASS` |
| packed T=16 B=64 H=256 | inference | 2.8345 | 4.0272 | — | 1.42x | `PASS` |
| packed T=16 B=64 H=256 | training | 8.1356 | 14.5130 | — | 1.78x | `PASS` |
| packed T=128 B=8 H=64 | inference | 0.6928 | 4.4719 | — | 6.46x | `PASS` |
| packed T=128 B=8 H=64 | training | 2.2323 | 24.3883 | — | 10.93x | `PASS` |
| packed T=128 B=8 H=256 | inference | 3.2193 | 7.9161 | — | 2.46x | `PASS` |
| packed T=128 B=8 H=256 | training | 10.9601 | 51.2181 | — | 4.67x | `PASS` |
| packed T=128 B=64 H=64 | inference | 2.9324 | 11.0458 | — | 3.77x | `PASS` |
| packed T=128 B=64 H=64 | training | 8.2484 | 70.9195 | — | 8.60x | `PASS` |
| packed T=128 B=64 H=256 | inference | 23.9489 | 35.1962 | — | 1.47x | `PASS` |
| packed T=128 B=64 H=256 | training | 61.3225 | 238.5100 | — | 3.89x | `PASS` |
| packed T=512 B=8 H=64 | inference | 1.9600 | 15.9953 | — | 8.16x | `PASS` |
| packed T=512 B=8 H=64 | training | 5.7256 | 163.9014 | — | 28.63x | `PASS` |
| packed T=512 B=8 H=256 | inference | 12.4109 | 32.3444 | — | 2.61x | `PASS` |
| packed T=512 B=8 H=256 | training | 33.1625 | 436.0774 | — | 13.15x | `PASS` |
| packed T=512 B=64 H=64 | inference | 13.2222 | 38.6900 | — | 2.93x | `PASS` |
| packed T=512 B=64 H=64 | training | 32.9712 | 645.6987 | — | 19.58x | `PASS` |
| packed T=512 B=64 H=256 | inference | 70.0166 | 128.4715 | — | 1.83x | `PASS` |
| packed T=512 B=64 H=256 | training | 173.1028 | 2452.3334 | — | 14.17x | `PASS` |

#### IndRNN

| Shape | Mode | `alrust` (ms) | PyTorch loop (ms) | `torch.compile` (ms) | Speedup | Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| dense T=16 B=1 H=64 | inference | 0.1189 | 0.4389 | — | 3.69x | `PASS` |
| dense T=16 B=1 H=64 | training | 0.2564 | 1.0383 | — | 4.05x | `PASS` |
| dense T=16 B=1 H=256 | inference | 0.0781 | 0.1754 | — | 2.24x | `PASS` |
| dense T=16 B=1 H=256 | training | 0.5373 | 1.2995 | — | 2.42x | `PASS` |
| dense T=16 B=8 H=64 | inference | 0.0621 | 0.1701 | — | 2.74x | `PASS` |
| dense T=16 B=8 H=64 | training | 0.4603 | 1.4950 | — | 3.25x | `PASS` |
| dense T=16 B=8 H=256 | inference | 0.2453 | 0.4109 | — | 1.68x | `PASS` |
| dense T=16 B=8 H=256 | training | 0.8605 | 1.6270 | — | 1.89x | `PASS` |
| dense T=16 B=64 H=64 | inference | 0.2300 | 0.3774 | — | 1.64x | `PASS` |
| dense T=16 B=64 H=64 | training | 0.8509 | 1.7316 | — | 2.03x | `PASS` |
| dense T=16 B=64 H=256 | inference | 1.1455 | 1.2873 | — | 1.12x | `BELOW GATE` |
| dense T=16 B=64 H=256 | training | 2.9992 | 4.5140 | — | 1.51x | `PASS` |
| dense T=128 B=1 H=64 | inference | 0.0669 | 0.8860 | — | 13.25x | `PASS` |
| dense T=128 B=1 H=64 | training | 0.3977 | 4.9998 | — | 12.57x | `PASS` |
| dense T=128 B=1 H=256 | inference | 0.1893 | 1.0673 | — | 5.64x | `PASS` |
| dense T=128 B=1 H=256 | training | 0.9296 | 7.0073 | — | 7.54x | `PASS` |
| dense T=128 B=8 H=64 | inference | 0.1781 | 1.0218 | — | 5.74x | `PASS` |
| dense T=128 B=8 H=64 | training | 0.9732 | 10.0025 | — | 10.28x | `PASS` |
| dense T=128 B=8 H=256 | inference | 1.1006 | 2.1008 | — | 1.91x | `PASS` |
| dense T=128 B=8 H=256 | training | 3.4369 | 25.7372 | — | 7.49x | `PASS` |
| dense T=128 B=64 H=64 | inference | 1.3003 | 2.7988 | — | 2.15x | `PASS` |
| dense T=128 B=64 H=64 | training | 3.7697 | 30.0309 | — | 7.97x | `PASS` |
| dense T=128 B=64 H=256 | inference | 8.7896 | 12.2533 | — | 1.39x | `PASS` |
| dense T=128 B=64 H=256 | training | 22.9860 | 152.2898 | — | 6.63x | `PASS` |
| dense T=512 B=1 H=64 | inference | 0.1341 | 3.3987 | — | 25.34x | `PASS` |
| dense T=512 B=1 H=64 | training | 0.7176 | 26.1679 | — | 36.46x | `PASS` |
| dense T=512 B=1 H=256 | inference | 0.6735 | 4.0580 | — | 6.02x | `PASS` |
| dense T=512 B=1 H=256 | training | 2.0219 | 40.0302 | — | 19.80x | `PASS` |
| dense T=512 B=8 H=64 | inference | 0.7418 | 4.6221 | — | 6.23x | `PASS` |
| dense T=512 B=8 H=64 | training | 2.1940 | 46.7737 | — | 21.32x | `PASS` |
| dense T=512 B=8 H=256 | inference | 3.4450 | 8.8406 | — | 2.57x | `PASS` |
| dense T=512 B=8 H=256 | training | 9.5832 | 232.9602 | — | 24.31x | `PASS` |
| dense T=512 B=64 H=64 | inference | 4.6692 | 11.4079 | — | 2.44x | `PASS` |
| dense T=512 B=64 H=64 | training | 11.3857 | 418.2198 | — | 36.73x | `PASS` |
| dense T=512 B=64 H=256 | inference | 34.0792 | 47.9008 | — | 1.41x | `PASS` |
| dense T=512 B=64 H=256 | training | 86.0426 | 1800.0285 | — | 20.92x | `PASS` |
| packed T=16 B=8 H=64 | inference | 0.1412 | 0.2532 | — | 1.79x | `PASS` |
| packed T=16 B=8 H=64 | training | 0.4161 | 1.4290 | — | 3.43x | `PASS` |
| packed T=16 B=8 H=256 | inference | 0.3061 | 0.4691 | — | 1.53x | `PASS` |
| packed T=16 B=8 H=256 | training | 0.9343 | 2.1829 | — | 2.34x | `PASS` |
| packed T=16 B=64 H=64 | inference | 0.2439 | 0.5127 | — | 2.10x | `PASS` |
| packed T=16 B=64 H=64 | training | 1.0005 | 2.0817 | — | 2.08x | `PASS` |
| packed T=16 B=64 H=256 | inference | 0.9196 | 1.1170 | — | 1.21x | `BELOW GATE` |
| packed T=16 B=64 H=256 | training | 2.4652 | 4.5890 | — | 1.86x | `PASS` |
| packed T=128 B=8 H=64 | inference | 0.1810 | 1.5680 | — | 8.66x | `PASS` |
| packed T=128 B=8 H=64 | training | 0.9399 | 7.9329 | — | 8.44x | `PASS` |
| packed T=128 B=8 H=256 | inference | 0.9551 | 2.0144 | — | 2.11x | `PASS` |
| packed T=128 B=8 H=256 | training | 2.3540 | 14.5975 | — | 6.20x | `PASS` |
| packed T=128 B=64 H=64 | inference | 0.8091 | 2.1124 | — | 2.61x | `PASS` |
| packed T=128 B=64 H=64 | training | 2.4623 | 20.1487 | — | 8.18x | `PASS` |
| packed T=128 B=64 H=256 | inference | 5.3898 | 7.0983 | — | 1.32x | `PASS` |
| packed T=128 B=64 H=256 | training | 14.6414 | 100.0645 | — | 6.83x | `PASS` |
| packed T=512 B=8 H=64 | inference | 0.6781 | 5.5623 | — | 8.20x | `PASS` |
| packed T=512 B=8 H=64 | training | 1.9646 | 50.6017 | — | 25.76x | `PASS` |
| packed T=512 B=8 H=256 | inference | 3.2279 | 9.6159 | — | 2.98x | `PASS` |
| packed T=512 B=8 H=256 | training | 8.3872 | 184.4746 | — | 21.99x | `PASS` |
| packed T=512 B=64 H=64 | inference | 2.4999 | 9.5771 | — | 3.83x | `PASS` |
| packed T=512 B=64 H=64 | training | 7.4161 | 304.4575 | — | 41.05x | `PASS` |
| packed T=512 B=64 H=256 | inference | 23.5516 | 35.7210 | — | 1.52x | `PASS` |
| packed T=512 B=64 H=256 | training | 54.0460 | 1027.2694 | — | 19.01x | `PASS` |

#### SRU

| Shape | Mode | `alrust` (ms) | PyTorch loop (ms) | `torch.compile` (ms) | Speedup | Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| dense T=16 B=1 H=64 | inference | 0.0711 | 0.4040 | — | 5.68x | `PASS` |
| dense T=16 B=1 H=64 | training | 0.3930 | 2.1320 | — | 5.42x | `PASS` |
| dense T=16 B=1 H=256 | inference | 0.1789 | 0.4519 | — | 2.53x | `PASS` |
| dense T=16 B=1 H=256 | training | 0.6673 | 2.6671 | — | 4.00x | `PASS` |
| dense T=16 B=8 H=64 | inference | 0.1207 | 0.5415 | — | 4.49x | `PASS` |
| dense T=16 B=8 H=64 | training | 0.6679 | 2.5798 | — | 3.86x | `PASS` |
| dense T=16 B=8 H=256 | inference | 0.6317 | 0.9931 | — | 1.57x | `PASS` |
| dense T=16 B=8 H=256 | training | 1.7454 | 4.1718 | — | 2.39x | `PASS` |
| dense T=16 B=64 H=64 | inference | 0.5238 | 0.8370 | — | 1.60x | `PASS` |
| dense T=16 B=64 H=64 | training | 1.6576 | 4.5166 | — | 2.72x | `PASS` |
| dense T=16 B=64 H=256 | inference | 2.8125 | 3.4244 | — | 1.22x | `BELOW GATE` |
| dense T=16 B=64 H=256 | training | 6.5170 | 13.3120 | — | 2.04x | `PASS` |
| dense T=128 B=1 H=64 | inference | 0.1057 | 1.9671 | — | 18.62x | `PASS` |
| dense T=128 B=1 H=64 | training | 0.6198 | 16.4094 | — | 26.48x | `PASS` |
| dense T=128 B=1 H=256 | inference | 0.5239 | 2.9824 | — | 5.69x | `PASS` |
| dense T=128 B=1 H=256 | training | 1.5394 | 20.5967 | — | 13.38x | `PASS` |
| dense T=128 B=8 H=64 | inference | 0.6184 | 3.0895 | — | 5.00x | `PASS` |
| dense T=128 B=8 H=64 | training | 2.2703 | 32.5578 | — | 14.34x | `PASS` |
| dense T=128 B=8 H=256 | inference | 2.9505 | 5.9654 | — | 2.02x | `PASS` |
| dense T=128 B=8 H=256 | training | 7.4234 | 51.3023 | — | 6.91x | `PASS` |
| dense T=128 B=64 H=64 | inference | 2.7591 | 6.4845 | — | 2.35x | `PASS` |
| dense T=128 B=64 H=64 | training | 8.3661 | 92.6651 | — | 11.08x | `PASS` |
| dense T=128 B=64 H=256 | inference | 24.4266 | 33.1778 | — | 1.36x | `PASS` |
| dense T=128 B=64 H=256 | training | 57.0749 | 383.1671 | — | 6.71x | `PASS` |
| dense T=512 B=1 H=64 | inference | 0.2570 | 9.0031 | — | 35.03x | `PASS` |
| dense T=512 B=1 H=64 | training | 1.1106 | 79.7219 | — | 71.78x | `PASS` |
| dense T=512 B=1 H=256 | inference | 1.5853 | 10.8535 | — | 6.85x | `PASS` |
| dense T=512 B=1 H=256 | training | 4.0556 | 116.5717 | — | 28.74x | `PASS` |
| dense T=512 B=8 H=64 | inference | 1.7530 | 11.5904 | — | 6.61x | `PASS` |
| dense T=512 B=8 H=64 | training | 5.2444 | 166.6000 | — | 31.77x | `PASS` |
| dense T=512 B=8 H=256 | inference | 12.9361 | 24.2798 | — | 1.88x | `PASS` |
| dense T=512 B=8 H=256 | training | 31.5423 | 820.3428 | — | 26.01x | `PASS` |
| dense T=512 B=64 H=64 | inference | 15.9318 | 38.0418 | — | 2.39x | `PASS` |
| dense T=512 B=64 H=64 | training | 38.8290 | 1269.8893 | — | 32.70x | `PASS` |
| dense T=512 B=64 H=256 | inference | 79.4095 | 109.8168 | — | 1.38x | `PASS` |
| dense T=512 B=64 H=256 | training | 192.0425 | 6133.3303 | — | 31.94x | `PASS` |
| packed T=16 B=8 H=64 | inference | 0.1745 | 0.7080 | — | 4.06x | `PASS` |
| packed T=16 B=8 H=64 | training | 0.6682 | 2.9110 | — | 4.36x | `PASS` |
| packed T=16 B=8 H=256 | inference | 0.5147 | 0.8790 | — | 1.71x | `PASS` |
| packed T=16 B=8 H=256 | training | 1.6779 | 4.5799 | — | 2.73x | `PASS` |
| packed T=16 B=64 H=64 | inference | 0.4636 | 0.9480 | — | 2.04x | `PASS` |
| packed T=16 B=64 H=64 | training | 1.5730 | 5.1752 | — | 3.29x | `PASS` |
| packed T=16 B=64 H=256 | inference | 2.1428 | 2.7951 | — | 1.30x | `PASS` |
| packed T=16 B=64 H=256 | training | 5.5796 | 13.6020 | — | 2.44x | `PASS` |
| packed T=128 B=8 H=64 | inference | 0.3721 | 5.2672 | — | 14.16x | `PASS` |
| packed T=128 B=8 H=64 | training | 1.5464 | 28.4708 | — | 18.41x | `PASS` |
| packed T=128 B=8 H=256 | inference | 2.3168 | 5.6878 | — | 2.46x | `PASS` |
| packed T=128 B=8 H=256 | training | 5.4589 | 41.2908 | — | 7.56x | `PASS` |
| packed T=128 B=64 H=64 | inference | 2.0323 | 6.5639 | — | 3.23x | `PASS` |
| packed T=128 B=64 H=64 | training | 7.6333 | 62.3854 | — | 8.17x | `PASS` |
| packed T=128 B=64 H=256 | inference | 20.3059 | 29.4690 | — | 1.45x | `PASS` |
| packed T=128 B=64 H=256 | training | 62.8705 | 325.5619 | — | 5.18x | `PASS` |
| packed T=512 B=8 H=64 | inference | 1.6134 | 13.1830 | — | 8.17x | `PASS` |
| packed T=512 B=8 H=64 | training | 4.1482 | 179.0090 | — | 43.15x | `PASS` |
| packed T=512 B=8 H=256 | inference | 8.8137 | 30.0035 | — | 3.40x | `PASS` |
| packed T=512 B=8 H=256 | training | 25.4508 | 628.4863 | — | 24.69x | `PASS` |
| packed T=512 B=64 H=64 | inference | 8.0122 | 25.1492 | — | 3.14x | `PASS` |
| packed T=512 B=64 H=64 | training | 26.8802 | 940.6779 | — | 35.00x | `PASS` |
| packed T=512 B=64 H=256 | inference | 57.5720 | 88.0048 | — | 1.53x | `PASS` |
| packed T=512 B=64 H=256 | training | 124.2782 | 4197.5857 | — | 33.78x | `PASS` |
<!-- b1-scan-trial:end -->

---

## B2 — gated linear units, sparsemax and RMSNorm

`alrust.nn.glu`, `swiglu`, `geglu`, `reglu`, `sparsemax` and `rms_norm`, with their modules. Rule, fixed before the first
timing: [DECISIONS.md, Batch B2](DECISIONS.md#batch-b2-activations-norms-and-losses-section-213). 144 rows against the
faster of PyTorch eager and `torch.compile`, tiered as for B1; a row whose `torch.compile` failed is `INCOMPLETE`.

**Status: gate run on the reference machine, `VERIFIED (local)` 2026-12-23** (table below): 57 `HERO`, 8 `ADOPT`, 5
`CANDIDATE_LOW_MARGIN`, 74 `DELEGATE`, 0 `INCOMPLETE`. Routing from these rows: [DECISIONS.md, Batch B2,
routing](DECISIONS.md#batch-b2-routing). On AVX2 in `float32`, the 65 `HERO` and `ADOPT` points run Rust and
everything else runs PyTorch.

### Gate (reference machine)

<!-- b2-gate:begin -->
Gate run. **VERIFIED (local)** 2026-12-23 05:43, `python python/benchmarks/bench_b2.py --update-benchmarks`. Windows-10-10.0.19045-SP0, AMD64 Family 25 Model 33 Stepping 0, AuthenticAMD, Python 3.12.10, PyTorch 2.14.1+cu126, 8 threads, CPU capability AVX2, 13 minutes.

s = min(p50 speedup, p95 speedup) over the faster of PyTorch eager and `torch.compile`, 50 runs each. Tiers as in DECISIONS.md; `INCOMPLETE`: the `torch.compile` baseline did not run.

| Operation | Checks | HERO | ADOPT | CANDIDATE_LOW_MARGIN | DELEGATE | INCOMPLETE | s |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| GLU | gradcheck ok, parity 1.0e-07 ok | 0 | 2 | 0 | 22 | 0 | 0.59x to 1.18x |
| SwiGLU | gradcheck ok, parity 1.2e-07 ok | 5 | 2 | 1 | 16 | 0 | 0.87x to 1.58x |
| GeGLU | gradcheck ok, parity 1.0e-07 ok | 9 | 3 | 1 | 11 | 0 | 0.83x to 3.11x |
| ReGLU | gradcheck ok, parity 0.0e+00 ok | 2 | 0 | 2 | 20 | 0 | 0.55x to 1.47x |
| Sparsemax | gradcheck ok, parity 2.4e-07 ok | 23 | 0 | 0 | 1 | 0 | 2.75x to 17.32x |
| RMSNorm | gradcheck ok, parity 3.7e-07 ok | 18 | 1 | 1 | 4 | 0 | 0.50x to 2.05x |

#### GLU

| Rows x width | Mode | `alrust` p50 / p95 (ms) | PyTorch p50 / p95 (ms) | `torch.compile` p50 / p95 (ms) | p50 speedup (95 % bound) | p95 speedup (95 % bound) | Tier |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 x 256 | inference | 0.0111 / 0.0126 | 0.0065 / 0.0079 | 0.0315 / 0.0376 | 0.59x (>= 0.58) | 0.63x (>= 0.56) | `DELEGATE` |
| 1 x 256 | training | 0.1084 / 0.1447 | 0.0705 / 0.0864 | 0.1793 / 0.2227 | 0.65x (>= 0.63) | 0.60x (>= 0.44) | `DELEGATE` |
| 1 x 1024 | inference | 0.0118 / 0.0172 | 0.0075 / 0.0117 | 0.0321 / 0.0395 | 0.64x (>= 0.62) | 0.68x (>= 0.55) | `DELEGATE` |
| 1 x 1024 | training | 0.1175 / 0.1387 | 0.0739 / 0.0888 | 0.1835 / 0.2035 | 0.63x (>= 0.61) | 0.64x (>= 0.56) | `DELEGATE` |
| 1 x 4096 | inference | 0.0147 / 0.0178 | 0.0110 / 0.0133 | 0.0437 / 0.0542 | 0.75x (>= 0.74) | 0.75x (>= 0.68) | `DELEGATE` |
| 1 x 4096 | training | 0.1165 / 0.1404 | 0.0821 / 0.1005 | 0.2246 / 0.2645 | 0.70x (>= 0.70) | 0.72x (>= 0.64) | `DELEGATE` |
| 16 x 256 | inference | 0.0143 / 0.0155 | 0.0113 / 0.0126 | 0.0370 / 0.0486 | 0.79x (>= 0.77) | 0.81x (>= 0.75) | `DELEGATE` |
| 16 x 256 | training | 0.1153 / 0.1310 | 0.0849 / 0.0902 | 0.2246 / 0.2549 | 0.74x (>= 0.72) | 0.69x (>= 0.66) | `DELEGATE` |
| 16 x 1024 | inference | 0.0249 / 0.0270 | 0.0254 / 0.0276 | 0.0463 / 0.0551 | 1.02x (>= 1.01) | 1.02x (>= 0.96) | `DELEGATE` |
| 16 x 1024 | training | 0.1415 / 0.1533 | 0.1195 / 0.1268 | 0.2069 / 0.2587 | 0.84x (>= 0.83) | 0.83x (>= 0.79) | `DELEGATE` |
| 16 x 4096 | inference | 0.0647 / 0.0705 | 0.0754 / 0.0866 | 0.0636 / 0.0784 | 0.98x (>= 0.95) | 1.11x (>= 1.02) | `DELEGATE` |
| 16 x 4096 | training | 0.2715 / 0.3052 | 0.2419 / 0.2731 | 0.3007 / 0.3414 | 0.89x (>= 0.85) | 0.89x (>= 0.86) | `DELEGATE` |
| 256 x 256 | inference | 0.0662 / 0.0850 | 0.0744 / 0.0852 | 0.0650 / 0.0829 | 0.98x (>= 0.95) | 0.97x (>= 0.91) | `DELEGATE` |
| 256 x 256 | training | 0.2799 / 0.3381 | 0.2513 / 0.2763 | 0.2948 / 0.3773 | 0.90x (>= 0.88) | 0.82x (>= 0.76) | `DELEGATE` |
| 256 x 1024 | inference | 0.0996 / 0.1214 | 0.0768 / 0.0934 | 0.1160 / 0.1467 | 0.77x (>= 0.75) | 0.77x (>= 0.71) | `DELEGATE` |
| 256 x 1024 | training | 0.4140 / 0.4652 | 0.2637 / 0.3062 | 0.3943 / 0.4659 | 0.64x (>= 0.62) | 0.66x (>= 0.62) | `DELEGATE` |
| 256 x 4096 | inference | 0.1881 / 0.2622 | 0.2706 / 0.3033 | 0.3028 / 0.3566 | 1.44x (>= 1.37) | 1.16x (>= 1.05) | `ADOPT` |
| 256 x 4096 | training | 0.7395 / 1.0099 | 0.8070 / 1.0251 | 0.8916 / 1.1274 | 1.09x (>= 1.05) | 1.02x (>= 0.93) | `DELEGATE` |
| 4096 x 256 | inference | 0.2441 / 0.2942 | 0.2876 / 0.3211 | 0.3255 / 0.4479 | 1.18x (>= 1.15) | 1.09x (>= 0.95) | `DELEGATE` |
| 4096 x 256 | training | 0.7918 / 1.5689 | 0.9533 / 1.2390 | 0.9237 / 1.1170 | 1.17x (>= 1.09) | 0.71x (>= 0.59) | `DELEGATE` |
| 4096 x 1024 | inference | 2.0038 / 3.0143 | 1.6688 / 2.3088 | 1.6631 / 2.6001 | 0.83x (>= 0.77) | 0.77x (>= 0.63) | `DELEGATE` |
| 4096 x 1024 | training | 8.4255 / 10.3336 | 12.9750 / 21.9786 | 9.9096 / 12.8272 | 1.18x (>= 1.10) | 1.24x (>= 1.10) | `ADOPT` |
| 4096 x 4096 | inference | 12.1049 / 15.7536 | 12.4987 / 18.1624 | 12.5478 / 19.0842 | 1.03x (>= 0.99) | 1.15x (>= 1.03) | `DELEGATE` |
| 4096 x 4096 | training | 38.0609 / 43.1249 | 51.4112 / 60.6141 | 39.9440 / 44.1386 | 1.05x (>= 1.02) | 1.02x (>= 0.98) | `DELEGATE` |

#### SwiGLU

| Rows x width | Mode | `alrust` p50 / p95 (ms) | PyTorch p50 / p95 (ms) | `torch.compile` p50 / p95 (ms) | p50 speedup (95 % bound) | p95 speedup (95 % bound) | Tier |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 x 256 | inference | 0.0109 / 0.0128 | 0.0116 / 0.0125 | 0.0309 / 0.0335 | 1.06x (>= 1.05) | 0.98x (>= 0.87) | `DELEGATE` |
| 1 x 256 | training | 0.1087 / 0.1273 | 0.0999 / 0.1146 | 0.1826 / 0.2119 | 0.92x (>= 0.90) | 0.90x (>= 0.85) | `DELEGATE` |
| 1 x 1024 | inference | 0.0115 / 0.0133 | 0.0123 / 0.0132 | 0.0318 / 0.0430 | 1.07x (>= 1.05) | 0.99x (>= 0.91) | `DELEGATE` |
| 1 x 1024 | training | 0.1099 / 0.1176 | 0.1001 / 0.1068 | 0.1837 / 0.2024 | 0.91x (>= 0.90) | 0.91x (>= 0.88) | `DELEGATE` |
| 1 x 4096 | inference | 0.0137 / 0.0214 | 0.0164 / 0.0233 | 0.0440 / 0.0611 | 1.20x (>= 1.12) | 1.09x (>= 0.90) | `DELEGATE` |
| 1 x 4096 | training | 0.1242 / 0.1656 | 0.1435 / 0.1675 | 0.2336 / 0.2955 | 1.16x (>= 0.91) | 1.01x (>= 0.96) | `DELEGATE` |
| 16 x 256 | inference | 0.0132 / 0.0229 | 0.0170 / 0.0280 | 0.0441 / 0.0618 | 1.30x (>= 1.15) | 1.22x (>= 0.81) | `DELEGATE` |
| 16 x 256 | training | 0.1186 / 0.1408 | 0.1137 / 0.1228 | 0.2202 / 0.2869 | 0.96x (>= 0.94) | 0.87x (>= 0.77) | `DELEGATE` |
| 16 x 1024 | inference | 0.0200 / 0.0223 | 0.0321 / 0.0351 | 0.0460 / 0.0600 | 1.61x (>= 1.60) | 1.58x (>= 1.50) | `HERO` |
| 16 x 1024 | training | 0.1412 / 0.1549 | 0.1641 / 0.1801 | 0.2325 / 0.2666 | 1.16x (>= 1.15) | 1.16x (>= 1.09) | `ADOPT` |
| 16 x 4096 | inference | 0.0466 / 0.0503 | 0.0767 / 0.0901 | 0.0622 / 0.0684 | 1.33x (>= 1.28) | 1.36x (>= 1.26) | `HERO` |
| 16 x 4096 | training | 0.2803 / 0.3515 | 0.3221 / 0.3868 | 0.3179 / 0.3765 | 1.13x (>= 1.09) | 1.07x (>= 1.01) | `CANDIDATE_LOW_MARGIN` |
| 256 x 256 | inference | 0.0486 / 0.0529 | 0.0862 / 0.0981 | 0.0648 / 0.0808 | 1.33x (>= 1.28) | 1.53x (>= 1.28) | `HERO` |
| 256 x 256 | training | 0.2932 / 0.3113 | 0.3291 / 0.3613 | 0.2948 / 0.3544 | 1.01x (>= 1.00) | 1.14x (>= 1.03) | `DELEGATE` |
| 256 x 1024 | inference | 0.0912 / 0.1203 | 0.1055 / 0.2259 | 0.1277 / 0.1734 | 1.16x (>= 1.11) | 1.44x (>= 1.13) | `ADOPT` |
| 256 x 1024 | training | 0.4175 / 0.5131 | 0.3890 / 0.4457 | 0.5110 / 0.6829 | 0.93x (>= 0.91) | 0.87x (>= 0.82) | `DELEGATE` |
| 256 x 4096 | inference | 0.1825 / 0.2462 | 0.3360 / 0.3663 | 0.3188 / 0.3732 | 1.75x (>= 1.71) | 1.49x (>= 1.37) | `HERO` |
| 256 x 4096 | training | 0.7821 / 1.2430 | 2.1746 / 2.8933 | 1.2948 / 1.8171 | 1.66x (>= 1.58) | 1.46x (>= 1.20) | `HERO` |
| 4096 x 256 | inference | 0.1961 / 0.3280 | 0.3479 / 0.4024 | 0.3222 / 0.4492 | 1.64x (>= 1.61) | 1.23x (>= 0.93) | `DELEGATE` |
| 4096 x 256 | training | 0.8040 / 1.5243 | 2.3665 / 4.0333 | 1.3178 / 1.8424 | 1.64x (>= 1.48) | 1.21x (>= 0.97) | `DELEGATE` |
| 4096 x 1024 | inference | 1.8143 / 2.4795 | 3.8608 / 4.6226 | 1.9214 / 2.5547 | 1.06x (>= 0.93) | 1.03x (>= 0.94) | `DELEGATE` |
| 4096 x 1024 | training | 8.0124 / 13.0078 | 20.3772 / 26.2510 | 8.8777 / 13.1073 | 1.11x (>= 0.99) | 1.01x (>= 0.84) | `DELEGATE` |
| 4096 x 4096 | inference | 11.3577 / 14.0520 | 20.5760 / 28.5781 | 11.3239 / 19.5479 | 1.00x (>= 0.97) | 1.39x (>= 0.93) | `DELEGATE` |
| 4096 x 4096 | training | 37.9876 / 42.2630 | 82.5167 / 104.8427 | 40.0284 / 59.7267 | 1.05x (>= 1.00) | 1.41x (>= 1.17) | `DELEGATE` |

#### GeGLU

| Rows x width | Mode | `alrust` p50 / p95 (ms) | PyTorch p50 / p95 (ms) | `torch.compile` p50 / p95 (ms) | p50 speedup (95 % bound) | p95 speedup (95 % bound) | Tier |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 x 256 | inference | 0.0116 / 0.0267 | 0.0458 / 0.0880 | 0.0412 / 0.0524 | 3.56x (>= 3.38) | 1.96x (>= 1.79) | `HERO` |
| 1 x 256 | training | 0.1082 / 0.1247 | 0.1941 / 0.2363 | 0.2139 / 0.2491 | 1.79x (>= 1.66) | 1.89x (>= 0.23) | `DELEGATE` |
| 1 x 1024 | inference | 0.0117 / 0.0139 | 0.0387 / 0.0469 | 0.0412 / 0.0432 | 3.30x (>= 3.04) | 3.11x (>= 2.61) | `HERO` |
| 1 x 1024 | training | 0.1107 / 0.1233 | 0.1994 / 0.2309 | 0.2162 / 0.2466 | 1.80x (>= 1.66) | 1.87x (>= 1.65) | `HERO` |
| 1 x 4096 | inference | 0.0144 / 0.0151 | 0.0423 / 0.0468 | 0.0446 / 0.0507 | 2.93x (>= 2.71) | 3.09x (>= 2.88) | `HERO` |
| 1 x 4096 | training | 0.1197 / 0.1466 | 0.2210 / 0.2457 | 0.2334 / 0.2642 | 1.85x (>= 1.75) | 1.68x (>= 1.41) | `HERO` |
| 16 x 256 | inference | 0.0142 / 0.0151 | 0.0207 / 0.0210 | 0.0386 / 0.0472 | 1.45x (>= 1.45) | 1.39x (>= 1.37) | `HERO` |
| 16 x 256 | training | 0.1194 / 0.1409 | 0.1222 / 0.2087 | 0.2288 / 0.3534 | 1.02x (>= 1.00) | 1.48x (>= 1.05) | `DELEGATE` |
| 16 x 1024 | inference | 0.0245 / 0.0366 | 0.0489 / 0.0787 | 0.0475 / 0.0555 | 1.94x (>= 1.92) | 1.51x (>= 1.43) | `HERO` |
| 16 x 1024 | training | 0.1540 / 0.1738 | 0.1964 / 0.2090 | 0.2245 / 0.2714 | 1.28x (>= 1.27) | 1.20x (>= 1.10) | `ADOPT` |
| 16 x 4096 | inference | 0.0656 / 0.0686 | 0.0546 / 0.0649 | 0.0670 / 0.0777 | 0.83x (>= 0.81) | 0.94x (>= 0.90) | `DELEGATE` |
| 16 x 4096 | training | 0.3060 / 0.3618 | 0.3088 / 0.3568 | 0.2978 / 0.3269 | 0.97x (>= 0.89) | 0.90x (>= 0.85) | `DELEGATE` |
| 256 x 256 | inference | 0.0672 / 0.0724 | 0.0572 / 0.0656 | 0.0684 / 0.0827 | 0.85x (>= 0.84) | 0.91x (>= 0.89) | `DELEGATE` |
| 256 x 256 | training | 0.2920 / 0.3512 | 0.3174 / 0.3873 | 0.3020 / 0.3311 | 1.03x (>= 0.97) | 0.94x (>= 0.90) | `DELEGATE` |
| 256 x 1024 | inference | 0.1013 / 0.1216 | 0.1601 / 0.1900 | 0.1320 / 0.1570 | 1.30x (>= 1.27) | 1.29x (>= 1.17) | `ADOPT` |
| 256 x 1024 | training | 0.5110 / 0.5817 | 0.5299 / 0.6139 | 0.4906 / 0.5925 | 0.96x (>= 0.95) | 1.02x (>= 0.95) | `DELEGATE` |
| 256 x 4096 | inference | 0.1660 / 0.2479 | 0.5962 / 0.6892 | 0.3737 / 0.4645 | 2.25x (>= 2.01) | 1.87x (>= 1.71) | `HERO` |
| 256 x 4096 | training | 0.8683 / 1.2310 | 2.4885 / 3.8913 | 1.2729 / 1.7256 | 1.47x (>= 1.43) | 1.40x (>= 1.10) | `HERO` |
| 4096 x 256 | inference | 0.1766 / 0.3679 | 0.6077 / 0.6867 | 0.3710 / 0.4360 | 2.10x (>= 1.94) | 1.19x (>= 0.96) | `DELEGATE` |
| 4096 x 256 | training | 0.8895 / 1.2772 | 2.4613 / 3.6256 | 1.2850 / 1.5848 | 1.44x (>= 1.38) | 1.24x (>= 1.11) | `ADOPT` |
| 4096 x 1024 | inference | 1.8353 / 2.5580 | 4.0975 / 4.7582 | 1.6636 / 2.2235 | 0.91x (>= 0.87) | 0.87x (>= 0.82) | `DELEGATE` |
| 4096 x 1024 | training | 8.0262 / 9.6876 | 17.8446 / 23.3594 | 7.9717 / 12.3050 | 0.99x (>= 0.96) | 1.27x (>= 0.92) | `DELEGATE` |
| 4096 x 4096 | inference | 10.0774 / 11.0487 | 18.8729 / 24.0755 | 10.2114 / 22.1947 | 1.01x (>= 0.99) | 2.01x (>= 1.09) | `DELEGATE` |
| 4096 x 4096 | training | 34.6878 / 40.4341 | 76.1890 / 99.4949 | 37.9475 / 60.3218 | 1.09x (>= 1.05) | 1.49x (>= 1.26) | `CANDIDATE_LOW_MARGIN` |

#### ReGLU

| Rows x width | Mode | `alrust` p50 / p95 (ms) | PyTorch p50 / p95 (ms) | `torch.compile` p50 / p95 (ms) | p50 speedup (95 % bound) | p95 speedup (95 % bound) | Tier |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 x 256 | inference | 0.0108 / 0.0137 | 0.0114 / 0.0120 | 0.0302 / 0.0328 | 1.06x (>= 1.05) | 0.88x (>= 0.82) | `DELEGATE` |
| 1 x 256 | training | 0.1092 / 0.1342 | 0.0987 / 0.1122 | 0.1774 / 0.1940 | 0.90x (>= 0.89) | 0.84x (>= 0.80) | `DELEGATE` |
| 1 x 1024 | inference | 0.0110 / 0.0118 | 0.0116 / 0.0129 | 0.0312 / 0.0343 | 1.05x (>= 1.04) | 1.10x (>= 0.87) | `DELEGATE` |
| 1 x 1024 | training | 0.1090 / 0.1452 | 0.1018 / 0.1340 | 0.1808 / 0.2306 | 0.93x (>= 0.93) | 0.92x (>= 0.87) | `DELEGATE` |
| 1 x 4096 | inference | 0.0116 / 0.0123 | 0.0126 / 0.0145 | 0.0338 / 0.0429 | 1.09x (>= 1.08) | 1.18x (>= 1.05) | `CANDIDATE_LOW_MARGIN` |
| 1 x 4096 | training | 0.1109 / 0.1539 | 0.1041 / 0.1235 | 0.2050 / 0.2989 | 0.94x (>= 0.93) | 0.80x (>= 0.72) | `DELEGATE` |
| 16 x 256 | inference | 0.0117 / 0.0150 | 0.0135 / 0.0198 | 0.0426 / 0.0640 | 1.15x (>= 1.12) | 1.32x (>= 0.87) | `DELEGATE` |
| 16 x 256 | training | 0.1119 / 0.1373 | 0.1069 / 0.1298 | 0.2109 / 0.2402 | 0.96x (>= 0.93) | 0.94x (>= 0.85) | `DELEGATE` |
| 16 x 1024 | inference | 0.0142 / 0.0182 | 0.0175 / 0.0237 | 0.0353 / 0.0552 | 1.24x (>= 1.23) | 1.30x (>= 0.91) | `DELEGATE` |
| 16 x 1024 | training | 0.1215 / 0.1417 | 0.1292 / 0.1389 | 0.2026 / 0.2527 | 1.06x (>= 1.05) | 0.98x (>= 0.91) | `DELEGATE` |
| 16 x 4096 | inference | 0.0244 / 0.0265 | 0.0359 / 0.0397 | 0.0492 / 0.0621 | 1.47x (>= 1.25) | 1.50x (>= 1.41) | `HERO` |
| 16 x 4096 | training | 0.1782 / 0.1941 | 0.1952 / 0.2391 | 0.2538 / 0.2831 | 1.10x (>= 0.99) | 1.23x (>= 1.19) | `DELEGATE` |
| 256 x 256 | inference | 0.0237 / 0.0258 | 0.0345 / 0.0420 | 0.0484 / 0.0537 | 1.46x (>= 1.36) | 1.63x (>= 1.58) | `HERO` |
| 256 x 256 | training | 0.1614 / 0.1889 | 0.1799 / 0.2261 | 0.2513 / 0.2957 | 1.11x (>= 1.03) | 1.20x (>= 1.09) | `CANDIDATE_LOW_MARGIN` |
| 256 x 1024 | inference | 0.0580 / 0.0745 | 0.0354 / 0.0412 | 0.0602 / 0.0663 | 0.61x (>= 0.51) | 0.55x (>= 0.50) | `DELEGATE` |
| 256 x 1024 | training | 0.2612 / 0.3535 | 0.2151 / 0.2672 | 0.2899 / 0.3446 | 0.82x (>= 0.80) | 0.76x (>= 0.71) | `DELEGATE` |
| 256 x 4096 | inference | 0.0831 / 0.1649 | 0.0944 / 0.1216 | 0.0916 / 0.1369 | 1.10x (>= 0.98) | 0.74x (>= 0.63) | `DELEGATE` |
| 256 x 4096 | training | 0.3775 / 0.6484 | 1.5433 / 2.5447 | 0.4379 / 0.6909 | 1.16x (>= 1.10) | 1.07x (>= 0.90) | `DELEGATE` |
| 4096 x 256 | inference | 0.0744 / 0.1378 | 0.0945 / 0.1081 | 0.0890 / 0.1078 | 1.20x (>= 1.07) | 0.78x (>= 0.64) | `DELEGATE` |
| 4096 x 256 | training | 0.3695 / 0.6781 | 1.5429 / 2.3247 | 0.4288 / 0.6764 | 1.16x (>= 1.12) | 1.00x (>= 0.81) | `DELEGATE` |
| 4096 x 1024 | inference | 1.6870 / 2.5137 | 3.1815 / 4.1482 | 1.6010 / 2.2502 | 0.95x (>= 0.87) | 0.90x (>= 0.81) | `DELEGATE` |
| 4096 x 1024 | training | 8.2307 / 14.5113 | 19.5178 / 24.1261 | 8.6464 / 12.7096 | 1.05x (>= 0.97) | 0.88x (>= 0.33) | `DELEGATE` |
| 4096 x 4096 | inference | 11.4511 / 12.7176 | 20.2257 / 27.7654 | 10.6451 / 18.0656 | 0.93x (>= 0.91) | 1.42x (>= 0.89) | `DELEGATE` |
| 4096 x 4096 | training | 36.8005 / 45.5111 | 76.8941 / 98.1429 | 36.2397 / 55.9735 | 0.98x (>= 0.94) | 1.23x (>= 0.90) | `DELEGATE` |

#### Sparsemax

| Rows x width | Mode | `alrust` p50 / p95 (ms) | PyTorch p50 / p95 (ms) | `torch.compile` p50 / p95 (ms) | p50 speedup (95 % bound) | p95 speedup (95 % bound) | Tier |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 x 16 | inference | 0.0088 / 0.0101 | 0.0891 / 0.0997 | 0.0797 / 0.0875 | 9.05x (>= 8.90) | 8.69x (>= 8.31) | `HERO` |
| 1 x 16 | training | 0.0971 / 0.1132 | 0.2808 / 0.3410 | 0.2901 / 0.3442 | 2.89x (>= 2.77) | 3.01x (>= 2.73) | `HERO` |
| 1 x 128 | inference | 0.0099 / 0.0111 | 0.0950 / 0.1090 | 0.0862 / 0.0972 | 8.70x (>= 8.56) | 8.74x (>= 8.36) | `HERO` |
| 1 x 128 | training | 0.0991 / 0.1163 | 0.2910 / 0.3196 | 0.2961 / 0.3238 | 2.94x (>= 2.91) | 2.75x (>= 2.55) | `HERO` |
| 1 x 1024 | inference | 0.0196 / 0.0215 | 0.1551 / 0.1789 | 0.1458 / 0.1553 | 7.43x (>= 7.40) | 7.21x (>= 0.81) | `DELEGATE` |
| 1 x 1024 | training | 0.1108 / 0.1199 | 0.3562 / 0.3840 | 0.3683 / 0.3881 | 3.22x (>= 3.19) | 3.20x (>= 3.00) | `HERO` |
| 64 x 16 | inference | 0.0134 / 0.0144 | 0.1099 / 0.1170 | 0.0998 / 0.1045 | 7.44x (>= 7.39) | 7.28x (>= 7.10) | `HERO` |
| 64 x 16 | training | 0.1034 / 0.1143 | 0.3100 / 0.3326 | 0.3184 / 0.3387 | 3.00x (>= 2.99) | 2.91x (>= 2.38) | `HERO` |
| 64 x 128 | inference | 0.0738 / 0.0838 | 0.5301 / 0.5587 | 0.5049 / 0.6512 | 6.84x (>= 6.80) | 6.67x (>= 4.42) | `HERO` |
| 64 x 128 | training | 0.1764 / 0.1882 | 0.7725 / 0.8027 | 0.7604 / 0.9549 | 4.31x (>= 4.29) | 4.26x (>= 4.22) | `HERO` |
| 64 x 1024 | inference | 0.1442 / 0.2205 | 3.7298 / 3.8182 | 3.8671 / 3.9805 | 25.86x (>= 25.41) | 17.32x (>= 17.02) | `HERO` |
| 64 x 1024 | training | 0.3840 / 0.4199 | 4.2585 / 4.3711 | 4.2853 / 4.4881 | 11.09x (>= 10.72) | 10.41x (>= 10.27) | `HERO` |
| 1024 x 16 | inference | 0.0671 / 0.0957 | 0.5322 / 0.5903 | 0.4629 / 0.5522 | 6.89x (>= 6.52) | 5.77x (>= 5.09) | `HERO` |
| 1024 x 16 | training | 0.2097 / 0.2630 | 0.8693 / 0.9013 | 0.8882 / 0.9171 | 4.15x (>= 3.92) | 3.43x (>= 3.35) | `HERO` |
| 1024 x 128 | inference | 0.2277 / 0.3128 | 2.4259 / 2.7136 | 2.5059 / 2.5638 | 10.65x (>= 8.02) | 8.20x (>= 7.95) | `HERO` |
| 1024 x 128 | training | 0.5078 / 0.5451 | 2.9845 / 3.3302 | 3.1385 / 3.3053 | 5.88x (>= 5.76) | 6.06x (>= 5.88) | `HERO` |
| 1024 x 1024 | inference | 1.7690 / 2.7786 | 16.7835 / 18.5076 | 18.0607 / 18.6212 | 9.49x (>= 9.40) | 6.66x (>= 6.25) | `HERO` |
| 1024 x 1024 | training | 3.2874 / 3.4087 | 20.1583 / 23.3775 | 18.8708 / 20.6729 | 5.74x (>= 5.69) | 6.06x (>= 5.87) | `HERO` |
| 8192 x 16 | inference | 0.2615 / 0.3046 | 1.1594 / 1.4149 | 1.0893 / 1.1773 | 4.16x (>= 4.06) | 3.87x (>= 3.75) | `HERO` |
| 8192 x 16 | training | 0.5236 / 0.5910 | 1.9446 / 2.1758 | 1.8677 / 1.9420 | 3.57x (>= 3.51) | 3.29x (>= 3.06) | `HERO` |
| 8192 x 128 | inference | 1.4571 / 1.7170 | 10.8931 / 12.4560 | 9.9847 / 10.2360 | 6.85x (>= 6.81) | 5.96x (>= 5.69) | `HERO` |
| 8192 x 128 | training | 2.6540 / 2.7484 | 14.5409 / 17.2947 | 13.1662 / 14.9536 | 4.96x (>= 4.93) | 5.44x (>= 5.10) | `HERO` |
| 8192 x 1024 | inference | 18.0778 / 21.9130 | 156.7740 / 164.5213 | 148.5691 / 151.5866 | 8.22x (>= 7.58) | 6.92x (>= 6.62) | `HERO` |
| 8192 x 1024 | training | 28.7257 / 31.0699 | 205.7462 / 213.1825 | 183.7417 / 186.2040 | 6.40x (>= 6.33) | 5.99x (>= 5.77) | `HERO` |

#### RMSNorm

| Rows x width | Mode | `alrust` p50 / p95 (ms) | PyTorch p50 / p95 (ms) | `torch.compile` p50 / p95 (ms) | p50 speedup (95 % bound) | p95 speedup (95 % bound) | Tier |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 x 256 | inference | 0.0155 / 0.0163 | 0.0307 / 0.0435 | 0.0342 / 0.0361 | 1.98x (>= 1.97) | 2.22x (>= 1.92) | `HERO` |
| 1 x 256 | training | 0.1281 / 0.1988 | 0.1970 / 0.2058 | 0.1922 / 0.2080 | 1.50x (>= 1.49) | 1.04x (>= 0.98) | `DELEGATE` |
| 1 x 1024 | inference | 0.0158 / 0.0168 | 0.0314 / 0.0328 | 0.0345 / 0.0364 | 1.98x (>= 1.98) | 1.95x (>= 1.67) | `HERO` |
| 1 x 1024 | training | 0.1292 / 0.1380 | 0.2003 / 0.2070 | 0.1948 / 0.2057 | 1.51x (>= 1.50) | 1.49x (>= 1.46) | `HERO` |
| 1 x 4096 | inference | 0.0166 / 0.0175 | 0.0334 / 0.0355 | 0.0385 / 0.0446 | 2.01x (>= 2.00) | 2.03x (>= 1.96) | `HERO` |
| 1 x 4096 | training | 0.1330 / 0.1426 | 0.2142 / 0.2186 | 0.2148 / 0.2659 | 1.61x (>= 1.59) | 1.53x (>= 1.46) | `HERO` |
| 16 x 256 | inference | 0.0166 / 0.0173 | 0.0347 / 0.0355 | 0.0371 / 0.0478 | 2.09x (>= 2.08) | 2.05x (>= 1.96) | `HERO` |
| 16 x 256 | training | 0.1312 / 0.1399 | 0.2125 / 0.2177 | 0.2105 / 0.2497 | 1.60x (>= 1.58) | 1.56x (>= 1.51) | `HERO` |
| 16 x 1024 | inference | 0.0195 / 0.0219 | 0.0410 / 0.0428 | 0.0394 / 0.0511 | 2.02x (>= 1.98) | 1.96x (>= 1.84) | `HERO` |
| 16 x 1024 | training | 0.1389 / 0.1484 | 0.2492 / 0.2696 | 0.2113 / 0.2556 | 1.52x (>= 1.51) | 1.72x (>= 1.60) | `HERO` |
| 16 x 4096 | inference | 0.0326 / 0.0359 | 0.0595 / 0.0732 | 0.0577 / 0.0626 | 1.77x (>= 1.76) | 1.74x (>= 1.62) | `HERO` |
| 16 x 4096 | training | 0.1842 / 0.2163 | 0.3420 / 0.4918 | 0.2894 / 0.3059 | 1.57x (>= 1.56) | 1.41x (>= 1.20) | `HERO` |
| 256 x 256 | inference | 0.0332 / 0.0375 | 0.0790 / 0.0864 | 0.0627 / 0.0885 | 1.89x (>= 1.81) | 2.30x (>= 2.03) | `HERO` |
| 256 x 256 | training | 0.1743 / 0.1998 | 0.3474 / 0.4301 | 0.2882 / 0.3134 | 1.65x (>= 1.64) | 1.57x (>= 1.47) | `HERO` |
| 256 x 1024 | inference | 0.0681 / 0.0747 | 0.0617 / 0.0754 | 0.0807 / 0.0889 | 0.91x (>= 0.90) | 1.01x (>= 0.91) | `DELEGATE` |
| 256 x 1024 | training | 0.3003 / 0.3415 | 0.5303 / 0.5712 | 0.3594 / 0.3904 | 1.20x (>= 1.18) | 1.14x (>= 1.07) | `CANDIDATE_LOW_MARGIN` |
| 256 x 4096 | inference | 0.0847 / 0.1217 | 0.1598 / 0.1755 | 0.1517 / 0.1679 | 1.79x (>= 1.78) | 1.38x (>= 1.14) | `HERO` |
| 256 x 4096 | training | 0.4386 / 0.5298 | 1.7114 / 2.7870 | 0.6319 / 0.7402 | 1.44x (>= 1.41) | 1.40x (>= 1.28) | `HERO` |
| 4096 x 256 | inference | 0.0863 / 0.1157 | 0.2097 / 0.2444 | 0.1812 / 0.1997 | 2.10x (>= 2.09) | 1.73x (>= 1.53) | `HERO` |
| 4096 x 256 | training | 0.3601 / 0.5005 | 1.8003 / 2.6016 | 0.5665 / 0.6489 | 1.57x (>= 1.55) | 1.30x (>= 1.07) | `ADOPT` |
| 4096 x 1024 | inference | 0.4360 / 1.3172 | 2.1006 / 2.5926 | 0.5237 / 0.6568 | 1.20x (>= 1.15) | 0.50x (>= 0.47) | `DELEGATE` |
| 4096 x 1024 | training | 3.8851 / 5.6832 | 22.3043 / 27.4716 | 5.7370 / 7.5254 | 1.48x (>= 1.44) | 1.32x (>= 1.19) | `HERO` |
| 4096 x 4096 | inference | 6.6771 / 7.9735 | 21.6085 / 35.1526 | 6.3395 / 7.0491 | 0.95x (>= 0.93) | 0.88x (>= 0.83) | `DELEGATE` |
| 4096 x 4096 | training | 22.6707 / 26.9844 | 116.6830 / 132.6083 | 35.9176 / 58.4054 | 1.58x (>= 1.54) | 2.16x (>= 1.55) | `HERO` |
<!-- b2-gate:end -->

### Information only (development server)

<!-- b2-trial:begin -->
**Information only, not the gate**. **VERIFIED (local)** 2026-12-22 14:25, `python python/benchmarks/bench_b2.py --no-compile`. Linux-6.18.44-fc-v4990-x86_64-with-glibc2.39, x86_64, Python 3.13.18, PyTorch 2.16.0+cu132, 2 threads, CPU capability AVX512, 6 minutes.

s = min(p50 speedup, p95 speedup) over the faster of PyTorch eager and `torch.compile`, 50 runs each. Tiers as in DECISIONS.md; `INCOMPLETE`: the `torch.compile` baseline did not run.

| Operation | Checks | HERO | ADOPT | CANDIDATE_LOW_MARGIN | DELEGATE | INCOMPLETE | s |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| GLU | gradcheck ok, parity 1.0e-07 ok | 0 | 0 | 0 | 24 | 0 | 0.26x to 0.98x |
| SwiGLU | gradcheck ok, parity 1.2e-07 ok | 2 | 1 | 1 | 20 | 0 | 0.54x to 1.59x |
| GeGLU | gradcheck ok, parity 1.0e-07 ok | 6 | 2 | 1 | 15 | 0 | 0.61x to 2.06x |
| ReGLU | gradcheck ok, parity 0.0e+00 ok | 4 | 1 | 0 | 19 | 0 | 0.56x to 1.88x |
| Sparsemax | gradcheck ok, parity 2.4e-07 ok | 21 | 2 | 0 | 1 | 0 | 0.90x to 5.80x |
| RMSNorm | gradcheck ok, parity 2.5e-07 ok | 8 | 4 | 2 | 10 | 0 | 0.62x to 3.58x |

#### GLU

| Rows x width | Mode | `alrust` p50 / p95 (ms) | PyTorch p50 / p95 (ms) | `torch.compile` p50 / p95 (ms) | p50 speedup (95 % bound) | p95 speedup (95 % bound) | Tier |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 x 256 | inference | 0.0085 / 0.0132 | 0.0041 / 0.0071 | — | 0.48x (>= 0.42) | 0.54x (>= 0.43) | `DELEGATE` |
| 1 x 256 | training | 0.0551 / 0.0960 | 0.0304 / 0.0417 | — | 0.55x (>= 0.48) | 0.43x (>= 0.35) | `DELEGATE` |
| 1 x 1024 | inference | 0.0097 / 0.0132 | 0.0049 / 0.0070 | — | 0.50x (>= 0.46) | 0.53x (>= 0.48) | `DELEGATE` |
| 1 x 1024 | training | 0.0852 / 0.1209 | 0.0354 / 0.0512 | — | 0.42x (>= 0.39) | 0.42x (>= 0.39) | `DELEGATE` |
| 1 x 4096 | inference | 0.0171 / 0.0196 | 0.0087 / 0.0110 | — | 0.51x (>= 0.44) | 0.56x (>= 0.50) | `DELEGATE` |
| 1 x 4096 | training | 0.0737 / 0.1205 | 0.0389 / 0.0597 | — | 0.53x (>= 0.49) | 0.50x (>= 0.35) | `DELEGATE` |
| 16 x 256 | inference | 0.0117 / 0.0185 | 0.0067 / 0.0120 | — | 0.57x (>= 0.53) | 0.65x (>= 0.55) | `DELEGATE` |
| 16 x 256 | training | 0.0633 / 0.0969 | 0.0376 / 0.0533 | — | 0.59x (>= 0.57) | 0.55x (>= 0.46) | `DELEGATE` |
| 16 x 1024 | inference | 0.0230 / 0.0382 | 0.0144 / 0.0236 | — | 0.62x (>= 0.51) | 0.62x (>= 0.59) | `DELEGATE` |
| 16 x 1024 | training | 0.1101 / 0.2209 | 0.0600 / 0.1650 | — | 0.55x (>= 0.50) | 0.75x (>= 0.55) | `DELEGATE` |
| 16 x 4096 | inference | 0.0760 / 0.1063 | 0.0363 / 0.0425 | — | 0.48x (>= 0.40) | 0.40x (>= 0.37) | `DELEGATE` |
| 16 x 4096 | training | 0.4094 / 0.5237 | 0.1533 / 0.2045 | — | 0.37x (>= 0.36) | 0.39x (>= 0.35) | `DELEGATE` |
| 256 x 256 | inference | 0.0768 / 0.1095 | 0.0338 / 0.0472 | — | 0.44x (>= 0.37) | 0.43x (>= 0.37) | `DELEGATE` |
| 256 x 256 | training | 0.3113 / 0.4869 | 0.1207 / 0.1501 | — | 0.39x (>= 0.36) | 0.31x (>= 0.27) | `DELEGATE` |
| 256 x 1024 | inference | 0.3304 / 0.4640 | 0.1342 / 0.1743 | — | 0.41x (>= 0.36) | 0.38x (>= 0.34) | `DELEGATE` |
| 256 x 1024 | training | 1.2702 / 1.7509 | 0.6256 / 0.8064 | — | 0.49x (>= 0.46) | 0.46x (>= 0.32) | `DELEGATE` |
| 256 x 4096 | inference | 0.9270 / 1.3351 | 0.4830 / 0.5815 | — | 0.52x (>= 0.47) | 0.44x (>= 0.35) | `DELEGATE` |
| 256 x 4096 | training | 3.2351 / 4.9251 | 2.0022 / 2.3946 | — | 0.62x (>= 0.57) | 0.49x (>= 0.36) | `DELEGATE` |
| 4096 x 256 | inference | 1.7100 / 2.1948 | 0.5641 / 0.6658 | — | 0.33x (>= 0.31) | 0.30x (>= 0.27) | `DELEGATE` |
| 4096 x 256 | training | 4.2929 / 9.6191 | 2.0309 / 2.5239 | — | 0.47x (>= 0.44) | 0.26x (>= 0.25) | `DELEGATE` |
| 4096 x 1024 | inference | 5.0701 / 5.8594 | 3.3581 / 3.7158 | — | 0.66x (>= 0.64) | 0.63x (>= 0.52) | `DELEGATE` |
| 4096 x 1024 | training | 15.9461 / 20.2539 | 11.4202 / 14.5224 | — | 0.72x (>= 0.66) | 0.72x (>= 0.64) | `DELEGATE` |
| 4096 x 4096 | inference | 12.8909 / 15.4906 | 11.2825 / 14.9008 | — | 0.88x (>= 0.84) | 0.96x (>= 0.87) | `DELEGATE` |
| 4096 x 4096 | training | 94.0771 / 116.2592 | 92.2263 / 119.0698 | — | 0.98x (>= 0.93) | 1.02x (>= 0.93) | `DELEGATE` |

#### SwiGLU

| Rows x width | Mode | `alrust` p50 / p95 (ms) | PyTorch p50 / p95 (ms) | `torch.compile` p50 / p95 (ms) | p50 speedup (95 % bound) | p95 speedup (95 % bound) | Tier |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 x 256 | inference | 0.0075 / 0.0105 | 0.0071 / 0.0118 | — | 0.95x (>= 0.90) | 1.12x (>= 0.98) | `DELEGATE` |
| 1 x 256 | training | 0.0588 / 0.0832 | 0.0458 / 0.0735 | — | 0.78x (>= 0.69) | 0.88x (>= 0.73) | `DELEGATE` |
| 1 x 1024 | inference | 0.0094 / 0.0140 | 0.0080 / 0.0120 | — | 0.86x (>= 0.82) | 0.86x (>= 0.76) | `DELEGATE` |
| 1 x 1024 | training | 0.0560 / 0.0835 | 0.0489 / 0.0757 | — | 0.87x (>= 0.83) | 0.91x (>= 0.71) | `DELEGATE` |
| 1 x 4096 | inference | 0.0118 / 0.0163 | 0.0104 / 0.0153 | — | 0.88x (>= 0.76) | 0.94x (>= 0.87) | `DELEGATE` |
| 1 x 4096 | training | 0.0730 / 0.1280 | 0.0528 / 0.0858 | — | 0.72x (>= 0.64) | 0.67x (>= 0.53) | `DELEGATE` |
| 16 x 256 | inference | 0.0108 / 0.0149 | 0.0109 / 0.0180 | — | 1.01x (>= 0.95) | 1.21x (>= 1.03) | `DELEGATE` |
| 16 x 256 | training | 0.0650 / 0.1515 | 0.0553 / 0.0938 | — | 0.85x (>= 0.77) | 0.62x (>= 0.45) | `DELEGATE` |
| 16 x 1024 | inference | 0.0166 / 0.0255 | 0.0179 / 0.0319 | — | 1.08x (>= 1.04) | 1.25x (>= 1.13) | `CANDIDATE_LOW_MARGIN` |
| 16 x 1024 | training | 0.1226 / 0.1891 | 0.0924 / 0.1944 | — | 0.75x (>= 0.68) | 1.03x (>= 0.78) | `DELEGATE` |
| 16 x 4096 | inference | 0.0514 / 0.0706 | 0.0475 / 0.0616 | — | 0.92x (>= 0.81) | 0.87x (>= 0.72) | `DELEGATE` |
| 16 x 4096 | training | 0.4541 / 0.5905 | 0.3306 / 0.4242 | — | 0.73x (>= 0.63) | 0.72x (>= 0.53) | `DELEGATE` |
| 256 x 256 | inference | 0.0477 / 0.1153 | 0.0432 / 0.0746 | — | 0.91x (>= 0.82) | 0.65x (>= 0.52) | `DELEGATE` |
| 256 x 256 | training | 0.4778 / 0.6835 | 0.2567 / 0.4372 | — | 0.54x (>= 0.48) | 0.64x (>= 0.52) | `DELEGATE` |
| 256 x 1024 | inference | 0.2350 / 0.4130 | 0.1827 / 0.2288 | — | 0.78x (>= 0.74) | 0.55x (>= 0.39) | `DELEGATE` |
| 256 x 1024 | training | 1.2452 / 1.9443 | 0.9511 / 1.1160 | — | 0.76x (>= 0.74) | 0.57x (>= 0.46) | `DELEGATE` |
| 256 x 4096 | inference | 0.8002 / 1.3192 | 0.8365 / 1.0266 | — | 1.05x (>= 0.96) | 0.78x (>= 0.71) | `DELEGATE` |
| 256 x 4096 | training | 4.4492 / 7.4426 | 3.5296 / 4.5714 | — | 0.79x (>= 0.70) | 0.61x (>= 0.53) | `DELEGATE` |
| 4096 x 256 | inference | 0.6764 / 1.1897 | 0.9231 / 1.2264 | — | 1.36x (>= 1.29) | 1.03x (>= 0.88) | `DELEGATE` |
| 4096 x 256 | training | 3.7029 / 5.7673 | 3.5609 / 4.0943 | — | 0.96x (>= 0.91) | 0.71x (>= 0.60) | `DELEGATE` |
| 4096 x 1024 | inference | 3.6695 / 4.3377 | 4.4379 / 5.2417 | — | 1.21x (>= 1.17) | 1.21x (>= 1.13) | `ADOPT` |
| 4096 x 1024 | training | 16.1035 / 20.9926 | 18.3389 / 20.3116 | — | 1.14x (>= 1.10) | 0.97x (>= 0.88) | `DELEGATE` |
| 4096 x 4096 | inference | 35.2582 / 43.1635 | 48.5764 / 56.3856 | — | 1.38x (>= 1.35) | 1.31x (>= 1.23) | `HERO` |
| 4096 x 4096 | training | 115.7483 / 129.9208 | 183.6309 / 208.1669 | — | 1.59x (>= 1.55) | 1.60x (>= 1.53) | `HERO` |

#### GeGLU

| Rows x width | Mode | `alrust` p50 / p95 (ms) | PyTorch p50 / p95 (ms) | `torch.compile` p50 / p95 (ms) | p50 speedup (95 % bound) | p95 speedup (95 % bound) | Tier |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 x 256 | inference | 0.0092 / 0.0134 | 0.0189 / 0.0320 | — | 2.06x (>= 1.83) | 2.40x (>= 1.82) | `HERO` |
| 1 x 256 | training | 0.0679 / 0.1313 | 0.0952 / 0.2706 | — | 1.40x (>= 1.23) | 2.06x (>= 1.33) | `HERO` |
| 1 x 1024 | inference | 0.0120 / 0.0160 | 0.0233 / 0.0344 | — | 1.94x (>= 1.64) | 2.16x (>= 1.90) | `HERO` |
| 1 x 1024 | training | 0.0723 / 0.1453 | 0.1004 / 0.1772 | — | 1.39x (>= 1.24) | 1.22x (>= 0.85) | `DELEGATE` |
| 1 x 4096 | inference | 0.0121 / 0.0146 | 0.0215 / 0.0332 | — | 1.78x (>= 1.71) | 2.28x (>= 1.89) | `HERO` |
| 1 x 4096 | training | 0.0829 / 0.1482 | 0.1141 / 0.1836 | — | 1.38x (>= 1.18) | 1.24x (>= 1.03) | `ADOPT` |
| 16 x 256 | inference | 0.0121 / 0.0160 | 0.0117 / 0.0159 | — | 0.97x (>= 0.95) | 0.99x (>= 0.90) | `DELEGATE` |
| 16 x 256 | training | 0.0999 / 0.1397 | 0.0625 / 0.1089 | — | 0.63x (>= 0.59) | 0.78x (>= 0.62) | `DELEGATE` |
| 16 x 1024 | inference | 0.0232 / 0.0304 | 0.0235 / 0.0342 | — | 1.01x (>= 0.95) | 1.13x (>= 1.02) | `DELEGATE` |
| 16 x 1024 | training | 0.1144 / 0.1750 | 0.1075 / 0.1650 | — | 0.94x (>= 0.86) | 0.94x (>= 0.73) | `DELEGATE` |
| 16 x 4096 | inference | 0.0781 / 0.1210 | 0.0663 / 0.0823 | — | 0.85x (>= 0.69) | 0.68x (>= 0.62) | `DELEGATE` |
| 16 x 4096 | training | 0.4305 / 0.6549 | 0.3044 / 0.4004 | — | 0.71x (>= 0.66) | 0.61x (>= 0.52) | `DELEGATE` |
| 256 x 256 | inference | 0.0877 / 0.1368 | 0.0557 / 0.0857 | — | 0.63x (>= 0.56) | 0.63x (>= 0.57) | `DELEGATE` |
| 256 x 256 | training | 0.4846 / 0.9704 | 0.3404 / 0.7244 | — | 0.70x (>= 0.62) | 0.75x (>= 0.39) | `DELEGATE` |
| 256 x 1024 | inference | 0.3454 / 0.6429 | 0.2768 / 0.4100 | — | 0.80x (>= 0.74) | 0.64x (>= 0.44) | `DELEGATE` |
| 256 x 1024 | training | 1.7082 / 2.1247 | 1.2433 / 1.6374 | — | 0.73x (>= 0.67) | 0.77x (>= 0.48) | `DELEGATE` |
| 256 x 4096 | inference | 0.9938 / 1.6402 | 1.0289 / 1.5876 | — | 1.04x (>= 0.91) | 0.97x (>= 0.70) | `DELEGATE` |
| 256 x 4096 | training | 5.9965 / 7.4407 | 4.3462 / 5.7059 | — | 0.72x (>= 0.70) | 0.77x (>= 0.71) | `DELEGATE` |
| 4096 x 256 | inference | 1.1877 / 1.7496 | 1.2006 / 1.7923 | — | 1.01x (>= 0.91) | 1.02x (>= 0.95) | `DELEGATE` |
| 4096 x 256 | training | 6.2418 / 7.5447 | 4.3639 / 6.1924 | — | 0.70x (>= 0.67) | 0.82x (>= 0.66) | `DELEGATE` |
| 4096 x 1024 | inference | 4.6526 / 5.6545 | 5.8514 / 6.6745 | — | 1.26x (>= 1.20) | 1.18x (>= 1.09) | `ADOPT` |
| 4096 x 1024 | training | 19.5963 / 23.7175 | 22.3021 / 26.8363 | — | 1.14x (>= 1.11) | 1.13x (>= 1.03) | `CANDIDATE_LOW_MARGIN` |
| 4096 x 4096 | inference | 39.1047 / 48.4094 | 51.3886 / 63.2940 | — | 1.31x (>= 1.26) | 1.31x (>= 1.18) | `HERO` |
| 4096 x 4096 | training | 130.7694 / 145.8816 | 193.8935 / 211.5055 | — | 1.48x (>= 1.45) | 1.45x (>= 1.38) | `HERO` |

#### ReGLU

| Rows x width | Mode | `alrust` p50 / p95 (ms) | PyTorch p50 / p95 (ms) | `torch.compile` p50 / p95 (ms) | p50 speedup (95 % bound) | p95 speedup (95 % bound) | Tier |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 x 256 | inference | 0.0092 / 0.0137 | 0.0082 / 0.0124 | — | 0.89x (>= 0.75) | 0.90x (>= 0.83) | `DELEGATE` |
| 1 x 256 | training | 0.0563 / 0.1183 | 0.0451 / 0.0657 | — | 0.80x (>= 0.75) | 0.56x (>= 0.51) | `DELEGATE` |
| 1 x 1024 | inference | 0.0082 / 0.0106 | 0.0070 / 0.0091 | — | 0.85x (>= 0.81) | 0.86x (>= 0.69) | `DELEGATE` |
| 1 x 1024 | training | 0.0762 / 0.0997 | 0.0541 / 0.0829 | — | 0.71x (>= 0.62) | 0.83x (>= 0.63) | `DELEGATE` |
| 1 x 4096 | inference | 0.0115 / 0.0130 | 0.0091 / 0.0128 | — | 0.79x (>= 0.71) | 0.99x (>= 0.92) | `DELEGATE` |
| 1 x 4096 | training | 0.0775 / 0.1212 | 0.0662 / 0.1078 | — | 0.85x (>= 0.71) | 0.89x (>= 0.71) | `DELEGATE` |
| 16 x 256 | inference | 0.0097 / 0.0128 | 0.0089 / 0.0127 | — | 0.91x (>= 0.85) | 0.99x (>= 0.86) | `DELEGATE` |
| 16 x 256 | training | 0.0592 / 0.1143 | 0.0490 / 0.0676 | — | 0.83x (>= 0.80) | 0.59x (>= 0.39) | `DELEGATE` |
| 16 x 1024 | inference | 0.0108 / 0.0136 | 0.0118 / 0.0141 | — | 1.09x (>= 1.05) | 1.03x (>= 0.98) | `DELEGATE` |
| 16 x 1024 | training | 0.0680 / 0.1081 | 0.0664 / 0.1178 | — | 0.98x (>= 0.92) | 1.09x (>= 0.91) | `DELEGATE` |
| 16 x 4096 | inference | 0.0187 / 0.0239 | 0.0251 / 0.0337 | — | 1.34x (>= 1.27) | 1.41x (>= 1.19) | `HERO` |
| 16 x 4096 | training | 0.2559 / 0.3627 | 0.1969 / 0.3108 | — | 0.77x (>= 0.68) | 0.86x (>= 0.79) | `DELEGATE` |
| 256 x 256 | inference | 0.0181 / 0.0254 | 0.0255 / 0.0323 | — | 1.41x (>= 1.29) | 1.27x (>= 0.86) | `DELEGATE` |
| 256 x 256 | training | 0.2338 / 0.4292 | 0.1872 / 0.3165 | — | 0.80x (>= 0.73) | 0.74x (>= 0.51) | `DELEGATE` |
| 256 x 1024 | inference | 0.2076 / 0.3460 | 0.1398 / 0.3066 | — | 0.67x (>= 0.61) | 0.89x (>= 0.75) | `DELEGATE` |
| 256 x 1024 | training | 0.9183 / 1.1450 | 0.8373 / 1.0578 | — | 0.91x (>= 0.89) | 0.92x (>= 0.81) | `DELEGATE` |
| 256 x 4096 | inference | 0.4790 / 0.8213 | 0.6417 / 0.7356 | — | 1.34x (>= 1.29) | 0.90x (>= 0.73) | `DELEGATE` |
| 256 x 4096 | training | 3.5606 / 5.5049 | 3.3556 / 4.1998 | — | 0.94x (>= 0.88) | 0.76x (>= 0.49) | `DELEGATE` |
| 4096 x 256 | inference | 0.4624 / 0.7979 | 0.7567 / 1.0009 | — | 1.64x (>= 1.50) | 1.25x (>= 1.06) | `ADOPT` |
| 4096 x 256 | training | 3.4725 / 4.6028 | 3.2728 / 3.7941 | — | 0.94x (>= 0.89) | 0.82x (>= 0.73) | `DELEGATE` |
| 4096 x 1024 | inference | 2.5669 / 3.3090 | 3.4825 / 4.3867 | — | 1.36x (>= 1.30) | 1.33x (>= 1.12) | `HERO` |
| 4096 x 1024 | training | 14.1889 / 17.3183 | 16.2862 / 18.6357 | — | 1.15x (>= 1.11) | 1.08x (>= 0.99) | `DELEGATE` |
| 4096 x 4096 | inference | 23.3900 / 27.8461 | 44.3618 / 51.5202 | — | 1.90x (>= 1.86) | 1.85x (>= 1.79) | `HERO` |
| 4096 x 4096 | training | 86.5930 / 98.0506 | 163.1270 / 187.7358 | — | 1.88x (>= 1.85) | 1.91x (>= 1.74) | `HERO` |

#### Sparsemax

| Rows x width | Mode | `alrust` p50 / p95 (ms) | PyTorch p50 / p95 (ms) | `torch.compile` p50 / p95 (ms) | p50 speedup (95 % bound) | p95 speedup (95 % bound) | Tier |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 x 16 | inference | 0.0066 / 0.0105 | 0.0398 / 0.0606 | — | 5.99x (>= 5.60) | 5.80x (>= 5.18) | `HERO` |
| 1 x 16 | training | 0.0523 / 0.0833 | 0.1417 / 0.2739 | — | 2.71x (>= 2.44) | 3.29x (>= 2.61) | `HERO` |
| 1 x 128 | inference | 0.0079 / 0.0094 | 0.0363 / 0.0438 | — | 4.59x (>= 4.48) | 4.68x (>= 4.23) | `HERO` |
| 1 x 128 | training | 0.0515 / 0.0725 | 0.1463 / 0.2026 | — | 2.84x (>= 2.68) | 2.79x (>= 2.42) | `HERO` |
| 1 x 1024 | inference | 0.0216 / 0.0275 | 0.0553 / 0.0801 | — | 2.56x (>= 2.46) | 2.91x (>= 2.66) | `HERO` |
| 1 x 1024 | training | 0.0833 / 0.1321 | 0.2488 / 0.4006 | — | 2.98x (>= 2.52) | 3.03x (>= 2.47) | `HERO` |
| 64 x 16 | inference | 0.0132 / 0.0168 | 0.0495 / 0.0908 | — | 3.74x (>= 3.56) | 5.40x (>= 4.10) | `HERO` |
| 64 x 16 | training | 0.0573 / 0.0892 | 0.1758 / 0.3060 | — | 3.07x (>= 2.81) | 3.43x (>= 3.02) | `HERO` |
| 64 x 128 | inference | 0.0992 / 0.1187 | 0.3389 / 0.4704 | — | 3.42x (>= 3.30) | 3.96x (>= 3.21) | `HERO` |
| 64 x 128 | training | 0.1771 / 0.2553 | 0.5453 / 0.7376 | — | 3.08x (>= 2.90) | 2.89x (>= 2.34) | `HERO` |
| 64 x 1024 | inference | 0.6719 / 0.9070 | 1.8343 / 2.0520 | — | 2.73x (>= 2.64) | 2.26x (>= 2.08) | `HERO` |
| 64 x 1024 | training | 1.6846 / 1.9538 | 2.5347 / 2.9641 | — | 1.50x (>= 1.46) | 1.52x (>= 1.44) | `HERO` |
| 1024 x 16 | inference | 0.1994 / 0.2979 | 0.3403 / 0.4936 | — | 1.71x (>= 1.60) | 1.66x (>= 1.35) | `HERO` |
| 1024 x 16 | training | 0.5298 / 0.8441 | 0.7699 / 1.0667 | — | 1.45x (>= 1.27) | 1.26x (>= 1.14) | `ADOPT` |
| 1024 x 128 | inference | 1.2592 / 1.6185 | 2.9833 / 3.5417 | — | 2.37x (>= 2.23) | 2.19x (>= 1.99) | `HERO` |
| 1024 x 128 | training | 2.8252 / 3.3848 | 3.8867 / 4.5622 | — | 1.38x (>= 1.32) | 1.35x (>= 1.19) | `HERO` |
| 1024 x 1024 | inference | 10.9401 / 13.6240 | 31.0209 / 33.3157 | — | 2.84x (>= 2.75) | 2.45x (>= 2.37) | `HERO` |
| 1024 x 1024 | training | 16.7713 / 20.2365 | 38.4116 / 46.0573 | — | 2.29x (>= 2.22) | 2.28x (>= 1.98) | `HERO` |
| 8192 x 16 | inference | 1.3561 / 1.7875 | 1.7293 / 2.6736 | — | 1.28x (>= 1.19) | 1.50x (>= 1.17) | `ADOPT` |
| 8192 x 16 | training | 3.1734 / 3.6116 | 2.8708 / 3.4428 | — | 0.90x (>= 0.88) | 0.95x (>= 0.86) | `DELEGATE` |
| 8192 x 128 | inference | 9.2520 / 10.6251 | 23.5524 / 28.7454 | — | 2.55x (>= 2.46) | 2.71x (>= 2.34) | `HERO` |
| 8192 x 128 | training | 13.0682 / 15.9714 | 30.8693 / 37.5851 | — | 2.36x (>= 2.28) | 2.35x (>= 2.23) | `HERO` |
| 8192 x 1024 | inference | 79.9495 / 106.7420 | 246.5509 / 310.8904 | — | 3.08x (>= 3.01) | 2.91x (>= 2.85) | `HERO` |
| 8192 x 1024 | training | 104.9094 / 131.2231 | 406.7780 / 453.3636 | — | 3.88x (>= 3.74) | 3.45x (>= 3.35) | `HERO` |

#### RMSNorm

| Rows x width | Mode | `alrust` p50 / p95 (ms) | PyTorch p50 / p95 (ms) | `torch.compile` p50 / p95 (ms) | p50 speedup (95 % bound) | p95 speedup (95 % bound) | Tier |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 x 256 | inference | 0.0120 / 0.0196 | 0.0141 / 0.0207 | — | 1.18x (>= 1.09) | 1.05x (>= 0.98) | `DELEGATE` |
| 1 x 256 | training | 0.0738 / 0.1294 | 0.0859 / 0.1408 | — | 1.16x (>= 1.08) | 1.09x (>= 1.01) | `CANDIDATE_LOW_MARGIN` |
| 1 x 1024 | inference | 0.0119 / 0.0190 | 0.0141 / 0.0212 | — | 1.18x (>= 1.05) | 1.12x (>= 1.03) | `CANDIDATE_LOW_MARGIN` |
| 1 x 1024 | training | 0.0833 / 0.1233 | 0.1003 / 0.1892 | — | 1.21x (>= 1.08) | 1.53x (>= 1.26) | `ADOPT` |
| 1 x 4096 | inference | 0.0139 / 0.0198 | 0.0177 / 0.0235 | — | 1.27x (>= 1.10) | 1.19x (>= 0.98) | `DELEGATE` |
| 1 x 4096 | training | 0.0849 / 0.1345 | 0.1021 / 0.1555 | — | 1.20x (>= 1.07) | 1.16x (>= 0.96) | `DELEGATE` |
| 16 x 256 | inference | 0.0121 / 0.0174 | 0.0142 / 0.0202 | — | 1.17x (>= 1.14) | 1.16x (>= 1.04) | `ADOPT` |
| 16 x 256 | training | 0.0749 / 0.1583 | 0.0935 / 0.1322 | — | 1.25x (>= 1.19) | 0.84x (>= 0.67) | `DELEGATE` |
| 16 x 1024 | inference | 0.0149 / 0.0236 | 0.0190 / 0.0287 | — | 1.27x (>= 1.22) | 1.21x (>= 1.15) | `ADOPT` |
| 16 x 1024 | training | 0.0824 / 0.1602 | 0.1335 / 0.1660 | — | 1.62x (>= 1.52) | 1.04x (>= 0.88) | `DELEGATE` |
| 16 x 4096 | inference | 0.0291 / 0.0465 | 0.0431 / 0.0596 | — | 1.48x (>= 1.41) | 1.28x (>= 1.04) | `ADOPT` |
| 16 x 4096 | training | 0.3440 / 0.7218 | 0.4653 / 0.7844 | — | 1.35x (>= 1.21) | 1.09x (>= 0.86) | `DELEGATE` |
| 256 x 256 | inference | 0.0308 / 0.0407 | 0.0435 / 0.0633 | — | 1.41x (>= 1.34) | 1.56x (>= 1.32) | `HERO` |
| 256 x 256 | training | 0.2731 / 0.4215 | 0.4006 / 0.5937 | — | 1.47x (>= 1.14) | 1.41x (>= 1.29) | `HERO` |
| 256 x 1024 | inference | 0.1903 / 0.2950 | 0.1423 / 0.1924 | — | 0.75x (>= 0.68) | 0.65x (>= 0.57) | `DELEGATE` |
| 256 x 1024 | training | 0.7859 / 1.3463 | 0.9935 / 1.7096 | — | 1.26x (>= 1.19) | 1.27x (>= 0.90) | `DELEGATE` |
| 256 x 4096 | inference | 0.4573 / 0.7563 | 0.8373 / 0.9893 | — | 1.83x (>= 1.73) | 1.31x (>= 1.01) | `HERO` |
| 256 x 4096 | training | 3.7994 / 7.8587 | 4.2782 / 4.8646 | — | 1.13x (>= 1.03) | 0.62x (>= 0.59) | `DELEGATE` |
| 4096 x 256 | inference | 0.4511 / 0.7496 | 0.9506 / 1.3480 | — | 2.11x (>= 1.96) | 1.80x (>= 1.64) | `HERO` |
| 4096 x 256 | training | 2.3201 / 6.1663 | 4.3049 / 5.5890 | — | 1.86x (>= 1.73) | 0.91x (>= 0.71) | `DELEGATE` |
| 4096 x 1024 | inference | 1.5109 / 3.0641 | 3.6398 / 4.1009 | — | 2.41x (>= 2.01) | 1.34x (>= 1.22) | `HERO` |
| 4096 x 1024 | training | 11.6449 / 13.6769 | 20.8797 / 26.2345 | — | 1.79x (>= 1.75) | 1.92x (>= 1.45) | `HERO` |
| 4096 x 4096 | inference | 11.1425 / 12.6389 | 39.9076 / 45.8393 | — | 3.58x (>= 3.50) | 3.63x (>= 3.38) | `HERO` |
| 4096 x 4096 | training | 66.2428 / 75.5404 | 210.5498 / 249.5397 | — | 3.18x (>= 3.05) | 3.30x (>= 2.51) | `HERO` |

This trial ran without `torch.compile` (`--no-compile`), so its tiers compare with eager PyTorch only; the gate adds the compiled baseline to every row.
<!-- b2-trial:end -->

### Headroom probe (development server, information only)

Which operations of section 2.13 could a Rust kernel speed up at all? The probe compares the best PyTorch time with an
estimated floor: writing every output once, reading every input once, or alrust's call cost, whichever is larger. The
estimate was off by up to about 30 % in both directions and leaves out arithmetic, so it overstates the headroom of
operations with `exp` or `sqrt`. It chose what B2 builds; it decides nothing about routing.

<!-- b2-headroom:begin -->
Information. **VERIFIED (local)** 2026-12-22 13:55, `python python/benchmarks/probe_b2_headroom.py --no-compile --ops RMSNorm,LayerNorm,GroupNorm,Softmax,LogSoftmax,CrossEntropy,Sparsemax`. Linux-6.18.44-fc-v4990-x86_64-with-glibc2.39, x86_64, Python 3.13.18, PyTorch 2.16.0+cu132, 2 threads, CPU capability AVX512, torch.compile in 0 of 168 rows.

Headroom = best PyTorch time (eager or `torch.compile`) / an estimated floor (memory traffic or alrust's call cost; not arithmetic). Below 1.15 a kernel cannot reach `ADOPT`.

| Operation | Mode | Headroom | Shapes at 1.15 or more | Which (rows x width) |
| :--- | :--- | :--- | :--- | :--- |
| RMSNorm | inference | 1.79 to 6.79 | 12 of 12 | 1x256, 1x1024, 1x4096, 16x256, 16x1024, 16x4096, 256x256, 256x1024, 256x4096, 4096x256, 4096x1024, 4096x4096 |
| RMSNorm | training | 2.89 to 18.13 | 12 of 12 | 1x256, 1x1024, 1x4096, 16x256, 16x1024, 16x4096, 256x256, 256x1024, 256x4096, 4096x256, 4096x1024, 4096x4096 |
| LayerNorm | inference | 0.42 to 2.72 | 11 of 12 | 1x256, 1x1024, 1x4096, 16x256, 16x1024, 16x4096, 256x256, 256x1024, 256x4096, 4096x256, 4096x1024 |
| LayerNorm | training | 0.97 to 10.37 | 10 of 12 | 1x4096, 16x256, 16x1024, 16x4096, 256x256, 256x1024, 256x4096, 4096x256, 4096x1024, 4096x4096 |
| GroupNorm | inference | 0.49 to 4.50 | 9 of 12 | 1x256, 1x1024, 1x4096, 16x256, 16x1024, 16x4096, 256x256, 256x1024, 4096x4096 |
| GroupNorm | training | 1.78 to 10.97 | 12 of 12 | 1x256, 1x1024, 1x4096, 16x256, 16x1024, 16x4096, 256x256, 256x1024, 256x4096, 4096x256, 4096x1024, 4096x4096 |
| Softmax | inference | 0.78 to 5.89 | 9 of 12 | 16x16, 16x128, 16x1024, 256x16, 256x128, 256x1024, 4096x16, 4096x128, 4096x1024 |
| Softmax | training | 0.71 to 8.63 | 7 of 12 | 16x1024, 256x16, 256x128, 256x1024, 4096x16, 4096x128, 4096x1024 |
| LogSoftmax | inference | 0.83 to 5.87 | 9 of 12 | 16x16, 16x128, 16x1024, 256x16, 256x128, 256x1024, 4096x16, 4096x128, 4096x1024 |
| LogSoftmax | training | 0.68 to 8.00 | 7 of 12 | 16x1024, 256x16, 256x128, 256x1024, 4096x16, 4096x128, 4096x1024 |
| CrossEntropy | inference | 1.73 to 16.99 | 12 of 12 | 1x16, 1x128, 1x1024, 16x16, 16x128, 16x1024, 256x16, 256x128, 256x1024, 4096x16, 4096x128, 4096x1024 |
| CrossEntropy | training | 1.17 to 18.89 | 12 of 12 | 1x16, 1x128, 1x1024, 16x16, 16x128, 16x1024, 256x16, 256x128, 256x1024, 4096x16, 4096x128, 4096x1024 |
| Sparsemax | inference | 10.11 to 351.27 | 12 of 12 | 1x16, 1x128, 1x1024, 16x16, 16x128, 16x1024, 256x16, 256x128, 256x1024, 4096x16, 4096x128, 4096x1024 |
| Sparsemax | training | 3.70 to 161.94 | 12 of 12 | 1x16, 1x128, 1x1024, 16x16, 16x128, 16x1024, 256x16, 256x128, 256x1024, 4096x16, 4096x128, 4096x1024 |

The same probe with `torch.compile`, on the smallest and largest shapes:

Information. **VERIFIED (local)** 2026-12-22 13:56, `python python/benchmarks/probe_b2_headroom.py --quick --ops RMSNorm,LayerNorm,CrossEntropy`. Linux-6.18.44-fc-v4990-x86_64-with-glibc2.39, x86_64, Python 3.13.18, PyTorch 2.16.0+cu132, 2 threads, CPU capability AVX512, torch.compile in 12 of 12 rows.

Headroom = best PyTorch time (eager or `torch.compile`) / an estimated floor (memory traffic or alrust's call cost; not arithmetic). Below 1.15 a kernel cannot reach `ADOPT`.

| Operation | Mode | Headroom | Shapes at 1.15 or more | Which (rows x width) |
| :--- | :--- | :--- | :--- | :--- |
| RMSNorm | inference | 1.16 to 3.22 | 2 of 2 | 1x256, 4096x4096 |
| RMSNorm | training | 1.58 to 2.10 | 2 of 2 | 1x256, 4096x4096 |
| LayerNorm | inference | 1.05 to 1.20 | 1 of 2 | 4096x4096 |
| LayerNorm | training | 1.02 to 1.81 | 1 of 2 | 4096x4096 |
| CrossEntropy | inference | 1.13 to 3.76 | 1 of 2 | 4096x1024 |
| CrossEntropy | training | 0.96 to 4.76 | 1 of 2 | 4096x1024 |
<!-- b2-headroom:end -->

---

## B2 backfill — the rest of section 2.13

The 51 items of section 2.13 that B2 left to PyTorch (activations, normalizations, dropout
variants, losses): each now has an API in `alrust.nn` and a Rust kernel, tested against PyTorch and
float64 references. Rules: DECISIONS.md, "B2 backfill, build rule", "B2 backfill, gate" and
"B2 backfill, routing". The gate below has run; Rust runs only at the shapes that the routing rule
opens (152 of the 612 gate rows), PyTorch everywhere else.

### Gate on the reference machine

<!-- b2x-gate:begin -->
Gate run. **VERIFIED (local)** 2026-12-23 04:55, `python python/benchmarks/bench_b2x.py --update-benchmarks`. Windows-10-10.0.19045-SP0, AMD64 Family 25 Model 33 Stepping 0, AuthenticAMD, Python 3.12.10, PyTorch 2.14.1+cu126, 8 threads, CPU capability AVX2, 88 minutes.

s = min(p50 speedup, p95 speedup) over the faster of PyTorch eager and `torch.compile`, 50 runs each. Tiers as in DECISIONS.md; per-row numbers in the JSON file.

| Item | Checks | HERO | ADOPT | CANDIDATE_LOW_MARGIN | DELEGATE | INCOMPLETE | s |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| ReLU | gradcheck ok, parity 0.0e+00 ok | 0 | 0 | 0 | 12 | 0 | 0.33x to 1.00x |
| LeakyReLU | gradcheck ok, parity 0.0e+00 ok | 0 | 0 | 0 | 12 | 0 | 0.35x to 1.05x |
| PReLU | gradcheck ok, parity 0.0e+00 ok | 0 | 0 | 0 | 12 | 0 | 0.03x to 0.56x |
| ELU | gradcheck ok, parity 3.1e-08 ok | 4 | 1 | 2 | 5 | 0 | 0.47x to 2.52x |
| SELU | gradcheck ok, parity 8.9e-08 ok | 4 | 2 | 2 | 4 | 0 | 0.50x to 2.42x |
| CELU | gradcheck ok, parity 3.1e-08 ok | 4 | 1 | 3 | 4 | 0 | 0.50x to 2.54x |
| Hardswish | gradcheck ok, parity 6.3e-08 ok | 0 | 0 | 0 | 12 | 0 | 0.44x to 1.02x |
| Hardsigmoid | gradcheck ok, parity 0.0e+00 ok | 0 | 0 | 0 | 12 | 0 | 0.44x to 1.02x |
| Softplus | gradcheck ok, parity 6.2e-08 ok | 4 | 1 | 2 | 5 | 0 | 0.40x to 2.05x |
| Softsign | gradcheck ok, parity 5.9e-08 ok | 4 | 2 | 2 | 4 | 0 | 0.85x to 1.75x |
| Tanh | gradcheck ok, parity 1.2e-07 ok | 3 | 0 | 0 | 9 | 0 | 0.58x to 2.60x |
| Sigmoid | gradcheck ok, parity 1.5e-07 ok | 2 | 0 | 0 | 10 | 0 | 0.44x to 1.50x |
| LogSigmoid | gradcheck ok, parity 8.0e-08 ok | 5 | 0 | 0 | 7 | 0 | 0.51x to 2.42x |
| Softmax | gradcheck ok, parity 9.0e-08 ok | 2 | 0 | 0 | 10 | 0 | 0.23x to 1.47x |
| LogSoftmax | gradcheck ok, parity 1.5e-07 ok | 0 | 2 | 0 | 10 | 0 | 0.26x to 1.29x |
| Gumbel-Softmax | gradcheck ok, parity 2.2e-07 ok | 0 | 0 | 0 | 12 | 0 | 0.28x to 1.02x |
| LayerNorm | gradcheck ok, parity 4.7e-07 ok | 0 | 0 | 0 | 12 | 0 | 0.17x to 1.00x |
| BatchNorm | gradcheck ok, parity 1.1e-06 ok | 0 | 0 | 0 | 12 | 0 | 0.45x to 1.01x |
| GroupNorm | gradcheck ok, parity 3.0e-07 ok | 2 | 1 | 0 | 9 | 0 | 0.27x to 2.89x |
| InstanceNorm | gradcheck ok, parity 5.1e-07 ok | 5 | 1 | 0 | 6 | 0 | 0.61x to 3.40x |
| WeightNorm | gradcheck ok, parity 1.7e-07 ok | 0 | 0 | 0 | 12 | 0 | 0.13x to 0.68x |
| SpectralNorm | gradcheck ok, parity 6.5e-08 ok | 1 | 1 | 0 | 10 | 0 | 0.13x to 1.37x |
| LocalResponseNorm | gradcheck ok, parity 1.2e-07 ok | 2 | 0 | 1 | 9 | 0 | 0.78x to 1.80x |
| Dropout | keep fraction 0.900, values and gradient ok | 9 | 0 | 0 | 3 | 0 | 0.65x to 21.11x |
| DropPath | keep fraction 0.900, values and gradient ok | 0 | 0 | 0 | 12 | 0 | 0.33x to 1.00x |
| Stochastic Depth | keep fraction 1.000, values and gradient ok | 0 | 0 | 0 | 12 | 0 | 0.30x to 0.98x |
| CrossEntropy | gradcheck ok, parity 8.0e-08 ok | 1 | 0 | 0 | 11 | 0 | 0.17x to 1.70x |
| NLL | gradcheck ok, parity 8.0e-08 ok | 0 | 0 | 0 | 12 | 0 | 0.06x to 0.77x |
| KL | gradcheck ok, parity 2.4e-07 ok | 4 | 0 | 1 | 7 | 0 | 0.16x to 2.80x |
| BCE | gradcheck ok, parity 1.2e-07 ok | 4 | 0 | 2 | 6 | 0 | 0.32x to 2.83x |
| BCEWithLogits | gradcheck ok, parity 2.0e-07 ok | 5 | 0 | 1 | 6 | 0 | 0.26x to 2.67x |
| MSE | gradcheck ok, parity 1.2e-07 ok | 1 | 1 | 0 | 10 | 0 | 0.76x to 1.93x |
| L1 | gradcheck ok, parity 2.1e-07 ok | 3 | 4 | 1 | 4 | 0 | 0.92x to 1.89x |
| SmoothL1/Huber | gradcheck ok, parity 1.6e-07 ok | 1 | 1 | 2 | 8 | 0 | 0.76x to 1.83x |
| Focal | gradcheck ok, parity 1.0e-07 ok | 3 | 2 | 1 | 6 | 0 | 0.57x to 1.81x |
| SigmoidFocal | gradcheck ok, parity 1.5e-07 ok | 1 | 0 | 0 | 11 | 0 | 0.07x to 1.87x |
| Dice/IoU/Tversky | gradcheck ok, parity 1.2e-07 ok | 0 | 0 | 0 | 12 | 0 | 0.14x to 1.05x |
| InfoNCE | gradcheck ok, parity 1.6e-07 ok | 0 | 0 | 0 | 12 | 0 | 0.45x to 0.92x |
| Triplet | gradcheck ok, parity 1.4e-07 ok | 0 | 0 | 2 | 10 | 0 | 0.06x to 1.10x |
| Margin | gradcheck ok, parity 2.1e-07 ok | 1 | 1 | 0 | 10 | 0 | 0.29x to 1.98x |
| CosineEmbedding | gradcheck ok, parity 9.4e-08 ok | 0 | 1 | 0 | 11 | 0 | 0.10x to 1.25x |
| CTC | gradcheck ok, parity 1.4e-05 ok | 0 | 2 | 0 | 10 | 0 | 0.11x to 1.30x |
| Quantile/Pinball | gradcheck ok, parity 1.8e-08 ok | 10 | 0 | 0 | 2 | 0 | 1.01x to 16.48x |
| Hinge | gradcheck ok, parity 2.2e-07 ok | 4 | 1 | 0 | 7 | 0 | 0.62x to 2.05x |
| MultiMargin | gradcheck ok, parity 2.6e-06 ok | 7 | 0 | 0 | 5 | 0 | 0.13x to 7.91x |
| MultiLabelSoftMargin | gradcheck ok, parity 1.5e-07 ok | 6 | 0 | 0 | 6 | 0 | 0.34x to 4.83x |
| PoissonNLL | gradcheck ok, parity 7.2e-08 ok | 2 | 1 | 1 | 8 | 0 | 0.25x to 1.54x |
| GaussianNLL | gradcheck ok, parity 1.1e-07 ok | 12 | 0 | 0 | 0 | 0 | 2.04x to 10.79x |
| VICReg | gradcheck ok, parity 2.2e-07 ok | 2 | 2 | 1 | 7 | 0 | 0.22x to 1.98x |
| Barlow Twins | gradcheck ok, parity 7.5e-07 ok | 1 | 0 | 0 | 11 | 0 | 0.18x to 1.54x |
| DINO | gradcheck ok, parity 1.2e-06 ok | 11 | 0 | 0 | 1 | 0 | 1.10x to 5.21x |
<!-- b2x-gate:end -->

### Trial on the development server (information only, not the gate)

<!-- b2x-trial:begin -->
**Information only, not the gate**. **VERIFIED (local)** 2026-12-23 02:15, `python python/benchmarks/bench_b2x.py --no-compile --update-benchmarks`. Linux-6.18.44-fc-v4990-x86_64-with-glibc2.39, x86_64, Python 3.13.18, PyTorch 2.16.0+cu132, 2 threads, CPU capability AVX512, 95 minutes.

s = min(p50 speedup, p95 speedup) over PyTorch eager only (this run used `--no-compile`; the gate also compares `torch.compile`), 50 runs each. Tiers as in DECISIONS.md; per-row numbers in the JSON file.

| Item | Checks | HERO | ADOPT | CANDIDATE_LOW_MARGIN | DELEGATE | INCOMPLETE | s |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| ReLU | gradcheck ok, parity 0.0e+00 ok | 0 | 0 | 0 | 12 | 0 | 0.23x to 1.04x |
| LeakyReLU | gradcheck ok, parity 0.0e+00 ok | 0 | 0 | 0 | 12 | 0 | 0.25x to 0.93x |
| PReLU | gradcheck ok, parity 0.0e+00 ok | 0 | 0 | 0 | 12 | 0 | 0.05x to 0.46x |
| ELU | gradcheck ok, parity 3.1e-08 ok | 0 | 1 | 0 | 11 | 0 | 0.37x to 1.30x |
| SELU | gradcheck ok, parity 8.9e-08 ok | 0 | 1 | 0 | 11 | 0 | 0.37x to 1.18x |
| CELU | gradcheck ok, parity 3.1e-08 ok | 0 | 0 | 0 | 12 | 0 | 0.36x to 1.16x |
| Hardswish | gradcheck ok, parity 6.3e-08 ok | 0 | 0 | 0 | 12 | 0 | 0.24x to 0.93x |
| Hardsigmoid | gradcheck ok, parity 0.0e+00 ok | 0 | 0 | 0 | 12 | 0 | 0.24x to 0.94x |
| Softplus | gradcheck ok, parity 6.2e-08 ok | 0 | 0 | 0 | 12 | 0 | 0.22x to 0.95x |
| Softsign | gradcheck ok, parity 5.9e-08 ok | 6 | 1 | 1 | 4 | 0 | 0.76x to 3.63x |
| Tanh | gradcheck ok, parity 1.2e-07 ok | 0 | 0 | 0 | 12 | 0 | 0.08x to 0.67x |
| Sigmoid | gradcheck ok, parity 1.5e-07 ok | 0 | 0 | 0 | 12 | 0 | 0.10x to 0.73x |
| LogSigmoid | gradcheck ok, parity 8.0e-08 ok | 1 | 2 | 0 | 9 | 0 | 0.23x to 1.62x |
| Softmax | gradcheck ok, parity 1.2e-07 ok | 0 | 0 | 0 | 12 | 0 | 0.18x to 0.87x |
| LogSoftmax | gradcheck ok, parity 9.3e-08 ok | 0 | 0 | 0 | 12 | 0 | 0.16x to 0.90x |
| Gumbel-Softmax | gradcheck ok, parity 4.4e-07 ok | 0 | 0 | 0 | 12 | 0 | 0.28x to 0.89x |
| LayerNorm | gradcheck ok, parity 4.7e-07 ok | 0 | 0 | 0 | 12 | 0 | 0.18x to 0.92x |
| BatchNorm | gradcheck ok, parity 1.0e-06 ok | 0 | 0 | 0 | 12 | 0 | 0.24x to 0.85x |
| GroupNorm | gradcheck ok, parity 3.4e-07 ok | 0 | 0 | 1 | 11 | 0 | 0.29x to 1.10x |
| InstanceNorm | gradcheck ok, parity 5.1e-07 ok | 2 | 0 | 1 | 9 | 0 | 0.44x to 2.20x |
| WeightNorm | gradcheck ok, parity 1.7e-07 ok | 0 | 0 | 0 | 12 | 0 | 0.17x to 0.58x |
| SpectralNorm | gradcheck ok, parity 1.3e-07 ok | 1 | 0 | 0 | 11 | 0 | 0.18x to 1.47x |
| LocalResponseNorm | gradcheck ok, parity 1.2e-07 ok | 9 | 0 | 0 | 3 | 0 | 0.82x to 3.33x |
| Dropout | keep fraction 0.900, values and gradient ok | 7 | 2 | 0 | 3 | 0 | 0.55x to 4.51x |
| DropPath | keep fraction 0.900, values and gradient ok | 0 | 0 | 0 | 12 | 0 | 0.26x to 0.88x |
| Stochastic Depth | keep fraction 1.000, values and gradient ok | 0 | 0 | 0 | 12 | 0 | 0.21x to 0.92x |
| CrossEntropy | gradcheck ok, parity 8.0e-08 ok | 2 | 0 | 0 | 10 | 0 | 0.18x to 1.48x |
| NLL | gradcheck ok, parity 8.0e-08 ok | 0 | 0 | 0 | 12 | 0 | 0.06x to 0.68x |
| KL | gradcheck ok, parity 1.2e-07 ok | 5 | 0 | 0 | 7 | 0 | 0.73x to 4.22x |
| BCE | gradcheck ok, parity 1.2e-07 ok | 5 | 0 | 0 | 7 | 0 | 0.71x to 8.15x |
| BCEWithLogits | gradcheck ok, parity 2.0e-07 ok | 3 | 0 | 0 | 9 | 0 | 0.63x to 4.39x |
| MSE | gradcheck ok, parity 1.2e-07 ok | 2 | 0 | 0 | 10 | 0 | 0.17x to 2.62x |
| L1 | gradcheck ok, parity 2.1e-07 ok | 4 | 1 | 0 | 7 | 0 | 0.46x to 5.52x |
| SmoothL1/Huber | gradcheck ok, parity 1.6e-07 ok | 1 | 1 | 0 | 10 | 0 | 0.46x to 1.51x |
| Focal | gradcheck ok, parity 1.0e-07 ok | 2 | 0 | 1 | 9 | 0 | 0.39x to 1.83x |
| SigmoidFocal | gradcheck ok, parity 1.5e-07 ok | 2 | 1 | 0 | 9 | 0 | 0.64x to 3.43x |
| Dice/IoU/Tversky | gradcheck ok, parity 1.2e-07 ok | 4 | 1 | 0 | 7 | 0 | 0.31x to 4.66x |
| InfoNCE | gradcheck ok, parity 1.6e-07 ok | 0 | 0 | 2 | 10 | 0 | 0.45x to 1.12x |
| Triplet | gradcheck ok, parity 1.1e-07 ok | 1 | 0 | 0 | 11 | 0 | 0.12x to 1.34x |
| Margin | gradcheck ok, parity 2.1e-07 ok | 4 | 0 | 1 | 7 | 0 | 0.56x to 9.01x |
| CosineEmbedding | gradcheck ok, parity 9.4e-08 ok | 3 | 0 | 0 | 9 | 0 | 0.52x to 1.99x |
| CTC | gradcheck ok, parity 1.3e-05 ok | 0 | 0 | 0 | 12 | 0 | 0.09x to 0.72x |
| Quantile/Pinball | gradcheck ok, parity 1.8e-08 ok | 9 | 1 | 0 | 2 | 0 | 1.04x to 7.78x |
| Hinge | gradcheck ok, parity 2.2e-07 ok | 6 | 0 | 0 | 6 | 0 | 0.73x to 10.34x |
| MultiMargin | gradcheck ok, parity 2.6e-06 ok | 8 | 0 | 0 | 4 | 0 | 0.18x to 6.75x |
| MultiLabelSoftMargin | gradcheck ok, parity 1.5e-07 ok | 6 | 0 | 0 | 6 | 0 | 0.45x to 8.84x |
| PoissonNLL | gradcheck ok, parity 7.2e-08 ok | 2 | 0 | 1 | 9 | 0 | 0.46x to 4.18x |
| GaussianNLL | gradcheck ok, parity 1.1e-07 ok | 10 | 0 | 0 | 2 | 0 | 1.13x to 6.99x |
| VICReg | gradcheck ok, parity 2.6e-07 ok | 2 | 1 | 1 | 8 | 0 | 0.17x to 1.66x |
| Barlow Twins | gradcheck ok, parity 8.6e-07 ok | 0 | 0 | 0 | 12 | 0 | 0.27x to 1.07x |
| DINO | gradcheck ok, parity 1.3e-06 ok | 8 | 1 | 0 | 3 | 0 | 0.94x to 3.91x |
<!-- b2x-trial:end -->

### Kernel timings before and after the optimization round (information only, not the gate)

**VERIFIED (local)** 2026-12-23, development server (Linux, 2 cores, AVX-512, Python 3.13, PyTorch
2.16.0+cu132, 2 threads). `python python/benchmarks/kernels_b2x.py`, run once on the commit
before the round (`d88a092`, built the same way) and once after it. The script calls the Rust
kernels directly through `alrust._raw` (no autograd, no routing) and PyTorch's matching ATen
operations, `float32`, median of up to 2000 calls each.

Each cell is PyTorch's time divided by alrust's (above 1: alrust is faster), before the round and
**after**. The 4096 x 4096 rows are bound by memory, and on this shared server their absolute
times moved by up to 3x between the two runs, for PyTorch as much as for alrust; the ratios are
what can be compared, and even they are rough: two runs an hour apart, with the same code path for that row,
gave `tanh` at 256 x 256 0.65 and 0.27. This server has AVX-512, which PyTorch uses (16 lanes) and alrust does not
(8 lanes); the reference machine has AVX2 only. None of this is the gate.

| Kernel | 256x256 before | after | 4096x256 before | after | 256x4096 before | after | 4096x4096 before | after |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `softmax` | 0.27 | **0.50** | 0.59 | **0.82** | 0.51 | **0.71** | 0.45 | **1.04** |
| `softmax_bwd` | 0.44 | **0.50** | 0.82 | **0.71** | 0.73 | **0.70** | 0.63 | **0.90** |
| `tanh` | 0.01 | **0.27** | 0.03 | **0.35** | 0.02 | **0.37** | 0.11 | **0.91** |
| `tanh_bwd` | 0.01 | **0.12** | 0.03 | **0.34** | 0.03 | **0.35** | 0.04 | **0.49** |
| `softplus` | 0.05 | **1.18** | 0.06 | **1.04** | 0.07 | **1.25** | 0.13 | **0.92** |
| `logsigmoid` | 0.06 | **0.94** | 0.09 | **1.24** | 0.11 | **1.20** | 0.20 | **1.79** |
| `layer_norm` | 0.57 | **0.76** | 0.50 | **0.94** | 0.48 | **0.83** | 1.03 | **1.06** |
| `layer_norm_bwd` | 0.24 | **0.64** | 0.40 | **1.02** | 0.37 | **0.56** | 0.59 | **1.08** |
| `batch_norm` | 0.14 | **1.48** | 0.07 | **0.91** | 0.05 | **0.86** | 0.11 | **1.04** |
| `mse` | 0.28 | **1.64** | 0.43 | **1.81** | 0.34 | **1.50** | 0.34 | **7.02** |
| `mse_bwd` | 0.07 | **1.73** | 0.24 | **0.95** | 0.28 | **1.18** | 0.47 | **1.31** |
| `bce_logits` | 0.10 | **1.46** | 0.19 | **2.24** | 0.14 | **3.05** | 0.34 | **4.50** |
| `ce` | 0.10 | **0.53** | 0.12 | **0.78** | 0.19 | **0.64** | 0.44 | **2.00** |
| `ce_bwd` | 0.04 | **0.25** | 0.09 | **0.58** | 0.09 | **0.58** | 0.21 | **1.35** |
| `dino` | 0.98 | **4.45** | 0.70 | **3.71** | 0.54 | **2.56** | 1.06 | **3.38** |


### Trial before and after the optimization round (information only, not the gate)

The same command on the same server, `python python/benchmarks/bench_b2x.py --no-compile`: on 2026-12-22 before the
round (611 of 612 rows; stopped during DINO 4096 x 4096 training) and on 2026-12-23 after it (612 rows, table above).
These rows go through the modules and `autograd`, so they include alrust's call cost, which the kernel table does not.
s = min(p50, p95 speedup) over PyTorch eager; the median is over each item's 12 rows.

Totals before: HERO 63, ADOPT 11, CANDIDATE_LOW_MARGIN 7, DELEGATE 530.
After: HERO 115, ADOPT 14, CANDIDATE_LOW_MARGIN 9, DELEGATE 474.

| Item | median s before | after | HERO + ADOPT rows before | after |
| :--- | ---: | ---: | ---: | ---: |
| ReLU | 0.46 | **0.43** | 0 | **0** |
| LeakyReLU | 0.45 | **0.47** | 0 | **0** |
| PReLU | 0.28 | **0.25** | 0 | **0** |
| ELU | 0.76 | **0.64** | 1 | **1** |
| SELU | 0.63 | **0.67** | 2 | **1** |
| CELU | 0.64 | **0.71** | 1 | **0** |
| Hardswish | 0.52 | **0.46** | 0 | **0** |
| Hardsigmoid | 0.48 | **0.40** | 0 | **0** |
| Softplus | 0.11 | **0.52** | 0 | **0** |
| Softsign | 1.29 | **1.30** | 7 | **7** |
| Tanh | 0.07 | **0.37** | 0 | **0** |
| Sigmoid | 0.39 | **0.46** | 0 | **0** |
| LogSigmoid | 0.10 | **0.77** | 0 | **3** |
| Softmax | 0.29 | **0.33** | 0 | **0** |
| LogSoftmax | 0.31 | **0.35** | 0 | **0** |
| Gumbel-Softmax | 0.33 | **0.44** | 0 | **0** |
| LayerNorm | 0.30 | **0.41** | 0 | **0** |
| BatchNorm | 0.13 | **0.59** | 0 | **0** |
| GroupNorm | 0.44 | **0.43** | 0 | **0** |
| InstanceNorm | 0.92 | **0.87** | 4 | **2** |
| WeightNorm | 0.31 | **0.30** | 0 | **0** |
| SpectralNorm | 0.55 | **0.45** | 1 | **1** |
| LocalResponseNorm | 1.69 | **1.73** | 11 | **9** |
| Dropout | 1.36 | **1.42** | 6 | **9** |
| DropPath | 0.36 | **0.41** | 0 | **0** |
| Stochastic Depth | 0.36 | **0.38** | 0 | **0** |
| CrossEntropy | 0.15 | **0.40** | 0 | **2** |
| NLL | 0.22 | **0.19** | 0 | **0** |
| KL | 0.77 | **0.98** | 1 | **5** |
| BCE | 0.88 | **1.02** | 3 | **5** |
| BCEWithLogits | 0.66 | **0.91** | 0 | **3** |
| MSE | 0.34 | **0.91** | 0 | **2** |
| L1 | 0.51 | **1.20** | 1 | **5** |
| SmoothL1/Huber | 0.20 | **0.55** | 0 | **2** |
| Focal | 0.26 | **0.68** | 1 | **2** |
| SigmoidFocal | 0.78 | **0.95** | 1 | **3** |
| Dice/IoU/Tversky | 0.97 | **1.02** | 5 | **5** |
| InfoNCE | 0.72 | **0.76** | 0 | **0** |
| Triplet | 0.69 | **0.64** | 1 | **1** |
| Margin | 0.78 | **0.95** | 1 | **4** |
| CosineEmbedding | 0.89 | **0.88** | 3 | **3** |
| CTC | 0.42 | **0.31** | 0 | **0** |
| Quantile/Pinball | 0.88 | **2.10** | 5 | **10** |
| Hinge | 0.99 | **1.25** | 5 | **6** |
| MultiMargin | 1.44 | **2.71** | 6 | **8** |
| MultiLabelSoftMargin | 0.74 | **1.54** | 1 | **6** |
| PoissonNLL | 0.79 | **0.86** | 0 | **2** |
| GaussianNLL | 0.86 | **2.10** | 4 | **10** |
| VICReg | 0.85 | **0.94** | 2 | **3** |
| Barlow Twins | 0.67 | **0.73** | 1 | **0** |
| DINO | 0.05 (11 of 12 rows) | **1.38** | 0 | **9** |

### Headroom on the CPU (decided the build rule)

<!-- b2-backfill-headroom:begin -->
Information. **VERIFIED (local)** 2026-12-22, `python python/benchmarks/probe_b2_backfill.py --no-compile`. Linux-6.18.44-fc-v4990-x86_64-with-glibc2.39, x86_64, Python 3.13.18, PyTorch 2.16.0+cu132, 2 threads, CPU capability AVX512, torch.compile in 0 of 612 rows (eager baseline only).

Headroom = best PyTorch time (eager or `torch.compile`) / floor (alrust's call cost, or memory traffic plus the matrix products PyTorch must also do; not arithmetic). Rule (DECISIONS.md, "B2 backfill, build rule"): BUILD at 1.30 or more on two shapes of one mode; DELEGATE (proof) below 1.15 everywhere.

| Item | Inference headroom | Training headroom | Verdict |
| :--- | :--- | :--- | :--- |
| ReLU | 0.52 to 1.14 (0 of 6 at 1.30+) | 0.49 to 2.35 (4 of 6 at 1.30+) | BUILD |
| LeakyReLU | 0.79 to 1.18 (0 of 6 at 1.30+) | 0.53 to 2.16 (4 of 6 at 1.30+) | BUILD |
| PReLU | 1.00 to 1.41 (1 of 6 at 1.30+) | 0.77 to 9.40 (4 of 6 at 1.30+) | BUILD |
| ELU | 1.18 to 8.36 (5 of 6 at 1.30+) | 0.69 to 4.36 (4 of 6 at 1.30+) | BUILD |
| SELU | 0.79 to 9.73 (5 of 6 at 1.30+) | 0.67 to 4.34 (4 of 6 at 1.30+) | BUILD |
| CELU | 0.86 to 9.46 (5 of 6 at 1.30+) | 0.73 to 4.34 (4 of 6 at 1.30+) | BUILD |
| Hardswish | 0.90 to 1.62 (1 of 6 at 1.30+) | 0.63 to 2.33 (4 of 6 at 1.30+) | BUILD |
| Hardsigmoid | 0.57 to 1.58 (1 of 6 at 1.30+) | 0.54 to 2.36 (4 of 6 at 1.30+) | BUILD |
| Softplus | 0.82 to 10.88 (5 of 6 at 1.30+) | 0.64 to 4.62 (4 of 6 at 1.30+) | BUILD |
| Softsign | 1.93 to 4.62 (6 of 6 at 1.30+) | 1.28 to 7.53 (4 of 6 at 1.30+) | BUILD |
| Tanh | 1.21 to 2.20 (4 of 6 at 1.30+) | 0.78 to 2.37 (4 of 6 at 1.30+) | BUILD |
| Sigmoid | 0.83 to 2.83 (4 of 6 at 1.30+) | 0.74 to 2.44 (4 of 6 at 1.30+) | BUILD |
| LogSigmoid | 1.51 to 9.39 (6 of 6 at 1.30+) | 0.80 to 4.21 (4 of 6 at 1.30+) | BUILD |
| Softmax | 0.95 to 4.10 (5 of 6 at 1.30+) | 0.69 to 3.00 (4 of 6 at 1.30+) | BUILD |
| LogSoftmax | 0.83 to 3.55 (4 of 6 at 1.30+) | 0.69 to 3.28 (4 of 6 at 1.30+) | BUILD |
| Gumbel-Softmax | 1.29 to 2.85 (5 of 6 at 1.30+) | 0.96 to 3.61 (5 of 6 at 1.30+) | BUILD |
| LayerNorm | 1.05 to 2.58 (5 of 6 at 1.30+) | 1.43 to 4.10 (6 of 6 at 1.30+) | BUILD |
| BatchNorm | 1.44 to 15.58 (6 of 6 at 1.30+) | 2.09 to 5.67 (6 of 6 at 1.30+) | BUILD |
| GroupNorm | 1.03 to 8.91 (5 of 6 at 1.30+) | 1.59 to 7.55 (6 of 6 at 1.30+) | BUILD |
| InstanceNorm | 2.02 to 10.41 (6 of 6 at 1.30+) | 1.65 to 6.31 (6 of 6 at 1.30+) | BUILD |
| WeightNorm | 0.94 to 1.52 (1 of 6 at 1.30+) | 0.77 to 2.34 (4 of 6 at 1.30+) | BUILD |
| SpectralNorm | 1.07 to 10.70 (5 of 6 at 1.30+) | 5.76 to 21.02 (6 of 6 at 1.30+) | BUILD |
| LocalResponseNorm | 8.72 to 73.11 (6 of 6 at 1.30+) | 4.22 to 53.86 (6 of 6 at 1.30+) | BUILD |
| Dropout | 3.16 to 45.98 (6 of 6 at 1.30+) | 1.03 to 17.98 (5 of 6 at 1.30+) | BUILD |
| DropPath | 0.95 to 3.17 (3 of 6 at 1.30+) | 0.99 to 2.79 (4 of 6 at 1.30+) | BUILD |
| Stochastic Depth | 1.01 to 2.84 (3 of 6 at 1.30+) | 0.99 to 2.90 (4 of 6 at 1.30+) | BUILD |
| CrossEntropy | 1.49 to 11.43 (6 of 6 at 1.30+) | 1.02 to 5.60 (4 of 6 at 1.30+) | BUILD |
| NLL | 0.01 to 1.40 (1 of 6 at 1.30+) | 0.74 to 1.59 (3 of 6 at 1.30+) | BUILD |
| KL | 3.32 to 37.55 (6 of 6 at 1.30+) | 2.23 to 23.09 (6 of 6 at 1.30+) | BUILD |
| BCE | 4.00 to 121.79 (6 of 6 at 1.30+) | 1.75 to 34.28 (6 of 6 at 1.30+) | BUILD |
| BCEWithLogits | 4.85 to 17.78 (6 of 6 at 1.30+) | 1.62 to 12.39 (6 of 6 at 1.30+) | BUILD |
| MSE | 2.54 to 4.26 (6 of 6 at 1.30+) | 1.00 to 4.15 (5 of 6 at 1.30+) | BUILD |
| L1 | 2.89 to 7.19 (6 of 6 at 1.30+) | 1.38 to 5.89 (6 of 6 at 1.30+) | BUILD |
| SmoothL1/Huber | 2.89 to 5.50 (6 of 6 at 1.30+) | 0.93 to 5.00 (4 of 6 at 1.30+) | BUILD |
| Focal | 6.89 to 22.33 (6 of 6 at 1.30+) | 3.31 to 10.44 (6 of 6 at 1.30+) | BUILD |
| SigmoidFocal | 16.95 to 67.15 (6 of 6 at 1.30+) | 6.54 to 36.65 (6 of 6 at 1.30+) | BUILD |
| Dice/IoU/Tversky | 9.07 to 19.66 (6 of 6 at 1.30+) | 6.58 to 17.13 (6 of 6 at 1.30+) | BUILD |
| InfoNCE | 1.12 to 15.06 (4 of 6 at 1.30+) | 1.23 to 9.18 (5 of 6 at 1.30+) | BUILD |
| Triplet | 4.81 to 8.91 (6 of 6 at 1.30+) | 3.59 to 15.23 (6 of 6 at 1.30+) | BUILD |
| Margin | 2.96 to 9.61 (6 of 6 at 1.30+) | 1.85 to 13.42 (6 of 6 at 1.30+) | BUILD |
| CosineEmbedding | 6.08 to 14.21 (6 of 6 at 1.30+) | 4.58 to 13.17 (6 of 6 at 1.30+) | BUILD |
| CTC | 3.38 to 399.68 (6 of 6 at 1.30+) | 1.62 to 382.67 (6 of 6 at 1.30+) | BUILD |
| Quantile/Pinball | 4.32 to 12.67 (6 of 6 at 1.30+) | 2.33 to 32.06 (6 of 6 at 1.30+) | BUILD |
| Hinge | 5.65 to 86.23 (6 of 6 at 1.30+) | 1.79 to 37.69 (6 of 6 at 1.30+) | BUILD |
| MultiMargin | 0.91 to 55.52 (5 of 6 at 1.30+) | 0.82 to 27.33 (5 of 6 at 1.30+) | BUILD |
| MultiLabelSoftMargin | 9.21 to 40.75 (6 of 6 at 1.30+) | 3.37 to 20.25 (6 of 6 at 1.30+) | BUILD |
| PoissonNLL | 2.81 to 11.49 (6 of 6 at 1.30+) | 1.41 to 7.17 (6 of 6 at 1.30+) | BUILD |
| GaussianNLL | 9.41 to 26.31 (6 of 6 at 1.30+) | 3.81 to 18.49 (6 of 6 at 1.30+) | BUILD |
| VICReg | 1.24 to 27.67 (5 of 6 at 1.30+) | 1.81 to 32.98 (6 of 6 at 1.30+) | BUILD |
| Barlow Twins | 1.21 to 26.57 (5 of 6 at 1.30+) | 1.25 to 27.69 (5 of 6 at 1.30+) | BUILD |
| DINO | 13.52 to 99.10 (6 of 6 at 1.30+) | 5.72 to 82.57 (6 of 6 at 1.30+) | BUILD |

The floor counts memory traffic and alrust's call cost, not arithmetic: for items heavy in `exp`, `log` or `pow` (DINO, CTC, the focal losses, LRN) the true headroom is much smaller than shown. The rule needs room only to justify writing a kernel; whether it is used is the gate's decision.
<!-- b2-backfill-headroom:end -->

### Headroom on the GPU (RTX 3060)

`UNVERIFIED`: not run yet. No CUDA kernel is written for a backfill item before this probe shows
room. Command: `python python/benchmarks/probe_b2x_gpu.py --update-benchmarks`.

<!-- b2x-gpu-headroom:begin -->
Not run yet.
<!-- b2x-gpu-headroom:end -->

---

## Phase 2 — one-layer LSTM gate

Rule, fixed before the first measurement: the targets are variable-length input and small batches, hidden
sizes 64 to 256, inference and training. **Every** target row must reach 1.30x against the fastest PyTorch
variant that ran. If one misses, the gate is not passed and nothing is built on top of the LSTM.

**Decision, 2026-12-19: `STATUS: FAILED / NOT ADOPTED`** for all shapes together; see above for what came of the
variable-length part. 26 of 30 target rows passed. All 12 variable-length
rows passed; the four misses are small dense batches with H=256. Two passing rows are too close to the
limit to rely on (1.30x: `B=1 T=32 H=128` and `B=4 T=32 H=256`, training). Both libraries got their input
ready-made, packed for alrust and padded for PyTorch, so the cost of packing is in neither number.

<!-- phase2-lstm:begin -->
**VERIFIED (local)** 2026-12-19 01:33, `python python/benchmarks/bench_phase2_lstm.py --update-benchmarks`. Windows-10-10.0.19045-SP0, AMD64 Family 25 Model 33 Stepping 0, AuthenticAMD, Python 3.12.10, PyTorch 2.14.1+cu126, 8 threads each, median ms per call.

| Group | Shape | Mode | `alrust` (ms) | PyTorch eager (ms) | `torch.compile` (ms) | Speedup | Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| variable length | 32 sequences, len 10-64, H=64 | inference | 0.6253 | 0.9578 (padded) | 4.2140 | 1.53x | `PASS` |
| variable length | 32 sequences, len 10-64, H=64 | training | 1.9807 | 3.2844 (padded) | 20.6730 | 1.66x | `PASS` |
| variable length | 32 sequences, len 10-64, H=128 | inference | 1.3937 | 2.2431 (padded) | 5.7750 | 1.61x | `PASS` |
| variable length | 32 sequences, len 10-64, H=128 | training | 4.4499 | 7.4423 (padded) | 29.0468 | 1.67x | `PASS` |
| variable length | 32 sequences, len 10-64, H=256 | inference | 4.3596 | 6.6259 (padded) | 10.1407 | 1.52x | `PASS` |
| variable length | 32 sequences, len 10-64, H=256 | training | 14.2757 | 25.5182 (padded) | 44.6763 | 1.79x | `PASS` |
| variable length | 16 sequences, len 8 and one 128, H=64 | inference | 0.2846 | 1.1517 (padded) | 3.6515 | 4.05x | `PASS` |
| variable length | 16 sequences, len 8 and one 128, H=64 | training | 0.8818 | 4.7895 (padded) | 27.5344 | 5.43x | `PASS` |
| variable length | 16 sequences, len 8 and one 128, H=128 | inference | 0.6517 | 2.4101 (padded) | 5.5481 | 3.70x | `PASS` |
| variable length | 16 sequences, len 8 and one 128, H=128 | training | 1.6101 | 8.5688 (padded) | 35.3587 | 5.32x | `PASS` |
| variable length | 256 sequences, len 1-20, H=64 | inference | 0.5890 | 1.7551 (padded) | 2.9719 | 2.98x | `PASS` |
| variable length | 256 sequences, len 1-20, H=64 | training | 2.8246 | 5.8196 (padded) | 12.0743 | 2.06x | `PASS` |
| small batch | B=1 T=1 H=64 | inference | 0.0474 | 0.1504 | 0.1946 | 3.18x | `PASS` |
| small batch | B=1 T=1 H=64 | training | 0.3574 | 0.4920 | 0.5393 | 1.38x | `PASS` |
| small batch | B=1 T=1 H=128 | inference | 0.0545 | 0.1751 | 0.1937 | 3.21x | `PASS` |
| small batch | B=1 T=1 H=128 | training | 0.3943 | 0.5820 | 0.6196 | 1.48x | `PASS` |
| small batch | B=1 T=1 H=256 | inference | 0.0764 | 0.2093 | 0.2309 | 2.74x | `PASS` |
| small batch | B=1 T=1 H=256 | training | 0.8073 | 0.9880 | 0.9427 | 1.17x | `BELOW GATE` |
| small batch | B=1 T=32 H=64 | inference | 0.0967 | 0.2488 | 0.2724 | 2.57x | `PASS` |
| small batch | B=1 T=32 H=64 | training | 0.4528 | 0.6976 | 0.7259 | 1.54x | `PASS` |
| small batch | B=1 T=32 H=128 | inference | 0.2239 | 0.3206 | 0.3254 | 1.43x | `PASS` |
| small batch | B=1 T=32 H=128 | training | 0.7272 | 0.9471 | 0.9621 | 1.30x | `PASS` |
| small batch | B=1 T=32 H=256 | inference | 0.5994 | 0.5007 | 0.5336 | 0.84x | `BELOW GATE` |
| small batch | B=1 T=32 H=256 | training | 1.5430 | 1.6643 | 1.7613 | 1.08x | `BELOW GATE` |
| small batch | B=4 T=32 H=64 | inference | 0.1863 | 0.3414 | 0.3543 | 1.83x | `PASS` |
| small batch | B=4 T=32 H=64 | training | 0.6473 | 1.0076 | 0.9555 | 1.48x | `PASS` |
| small batch | B=4 T=32 H=128 | inference | 0.2717 | 0.4209 | 0.4603 | 1.55x | `PASS` |
| small batch | B=4 T=32 H=128 | training | 0.8919 | 1.4076 | 1.4439 | 1.58x | `PASS` |
| small batch | B=4 T=32 H=256 | inference | 0.7188 | 0.7604 | 0.7732 | 1.06x | `BELOW GATE` |
| small batch | B=4 T=32 H=256 | training | 1.9428 | 2.5344 | 2.5818 | 1.30x | `PASS` |
| large dense | B=32 T=64 H=128 | inference | 1.7670 | 2.2557 | 2.2821 | 1.28x | `BELOW GATE` (information only) |
| large dense | B=32 T=64 H=128 | training | 6.5964 | 7.3620 | 7.3878 | 1.12x | `BELOW GATE` (information only) |
| large dense | B=64 T=64 H=256 | inference | 11.3166 | 12.8587 | 13.0533 | 1.14x | `BELOW GATE` (information only) |
| large dense | B=64 T=64 H=256 | training | 38.5004 | 44.1411 | 43.9391 | 1.14x | `BELOW GATE` (information only) |

`GATE NOT PASSED`: 26 of 30 target rows reached 1.3x.
- B=1 T=1 H=256, training: 1.17x
- B=1 T=32 H=256, inference: 0.84x
- B=1 T=32 H=256, training: 1.08x
- B=4 T=32 H=256, inference: 1.06x
<!-- phase2-lstm:end -->

---

## Phase 1 — v1 CPU Results

<!-- phase1-cpu:begin -->
**VERIFIED (local)** 2026-12-20 21:11, `python python/benchmarks/bench_phase1_cpu.py --update-benchmarks`. Windows-10-10.0.19045-SP0, AMD64 Family 25 Model 33 Stepping 0, AuthenticAMD, Python 3.12.10, PyTorch 2.14.1+cu126, 8 threads each, median ms per call.

| Module | Regime / Shape | `alrust` (ms) | PyTorch Eager (ms) | `torch.compile` (ms) | Speedup vs Best PyTorch | Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| RNN | streaming B=1 T=1 H=64, inference | 0.0274 | 0.0575 (nn.RNN) | 0.0792 | 2.10x | `VERIFIED-PASS` |
| RNN | low latency B=1 T=32 H=64, inference | 0.0383 | 0.3735 (nn.RNN) | 0.4273 | 9.76x | `VERIFIED-PASS` |
| RNN | low latency B=1 T=32 H=256, inference | 0.2138 | 0.6623 (nn.RNN) | 0.6917 | 3.10x | `VERIFIED-PASS` |
| RNN | small batch B=4 T=32 H=128, inference | 0.1600 | 0.6082 (nn.RNN) | 0.6454 | 3.80x | `VERIFIED-PASS` |
| RNN | ragged B=16 len 128,8x15 H=64, inference | 0.1118 | 1.6258 (nn.RNN packed) | — | 14.54x | `VERIFIED-PASS (eager only)` |
| RNN | ragged B=16 len 128,8x15 H=64, training step | 0.5020 | 12.8378 (nn.RNN packed) | — | 25.57x | `VERIFIED-PASS (eager only)` |
| RNN | ragged B=32 len 10-128 H=128, inference | 0.5938 | 3.9495 (nn.RNN packed) | — | 6.65x | `VERIFIED-PASS (eager only)` |
| RNN | ragged B=32 len 10-128 H=128, training step | 2.3351 | 17.0599 (nn.RNN padded) | — | 7.31x | `VERIFIED-PASS (eager only)` |
| RNN | dense B=32 T=64 I=128 H=128, forward (grad on) | 0.5429 | 3.1475 (nn.RNN) | 3.0518 | 5.62x | `VERIFIED-PASS` |
| RNN | dense B=32 T=64 I=128 H=128, backward | 1.2324 | 6.1165 (nn.RNN) | — | 4.96x | `VERIFIED-PASS (eager only)` |
| RNN | dense B=32 T=64 I=128 H=128, training step | 2.0924 | 8.8748 (nn.RNN) | — | 4.24x | `VERIFIED-PASS (eager only)` |
| RNN | dense B=64 T=64 I=256 H=256, forward (grad on) | 2.4976 | 6.7074 (nn.RNN) | 6.9435 | 2.69x | `VERIFIED-PASS` |
| RNN | dense B=64 T=64 I=256 H=256, backward | 6.6637 | 12.1182 (nn.RNN) | — | 1.82x | `VERIFIED-PASS (eager only)` |
| RNN | dense B=64 T=64 I=256 H=256, training step | 10.4578 | 19.1851 (nn.RNN) | — | 1.83x | `VERIFIED-PASS (eager only)` |
| RNN | dense B=16 T=32 H=128, inference, 1 threads | 0.4547 | 0.9641 (nn.RNN) | 0.9862 | 2.12x | `VERIFIED-PASS` |
| RNN | dense B=16 T=32 H=128, inference, 4 threads | 0.1982 | 0.7867 (nn.RNN) | 0.8426 | 3.97x | `VERIFIED-PASS` |
| RNN | dense B=16 T=32 H=128, inference, 8 threads | 0.2107 | 0.8633 (nn.RNN) | 0.8869 | 4.10x | `VERIFIED-PASS` |
| SiLU | 64 elements, inference | 0.0032 | 0.0021 (F) | 0.0299 | 0.64x | `VERIFIED-FAIL/SLOWER` |
| SiLU | 4096 elements, inference | 0.0052 | 0.0065 (F) | 0.0392 | 1.24x | `VERIFIED-FAIL/SLOWER` |
| SiLU | 4096 elements, forward + backward | 0.1028 | 0.0602 (F) | — | 0.59x | `VERIFIED-FAIL/SLOWER (eager only)` |
| SiLU | 16384 elements, inference | 0.0107 | 0.0193 (F) | 0.0446 | 1.81x | `VERIFIED-PASS` |
| SiLU | 65536 elements, inference | 0.0357 | 0.0504 (F) | 0.0648 | 1.41x | `VERIFIED-PASS` |
| SiLU | 65536 elements, forward + backward | 0.1926 | 0.1941 (F) | — | 1.01x | `VERIFIED-FAIL/SLOWER (eager only)` |
| SiLU | 262144 elements, inference | 0.0527 | 0.0649 (F) | 0.1143 | 1.23x | `VERIFIED-FAIL/SLOWER` |
| SiLU | 1048576 elements, inference | 0.1112 | 0.2417 (F) | 0.2894 | 2.17x | `VERIFIED-PASS` |
| SiLU | 1048576 elements, forward + backward | 0.3485 | 0.6007 (F) | — | 1.72x | `VERIFIED-PASS (eager only)` |
| GELU tanh | 64 elements, inference | 0.0034 | 0.0023 (F) | 0.0300 | 0.68x | `VERIFIED-FAIL/SLOWER` |
| GELU tanh | 4096 elements, inference | 0.0082 | 0.0185 (F) | 0.0392 | 2.26x | `VERIFIED-PASS` |
| GELU tanh | 4096 elements, forward + backward | 0.1102 | 0.0847 (F) | — | 0.77x | `VERIFIED-FAIL/SLOWER (eager only)` |
| GELU tanh | 16384 elements, inference | 0.0225 | 0.0672 (F) | 0.0496 | 2.20x | `VERIFIED-PASS` |
| GELU tanh | 65536 elements, inference | 0.0507 | 0.0525 (F) | 0.0919 | 1.04x | `VERIFIED-FAIL/SLOWER` |
| GELU tanh | 65536 elements, forward + backward | 0.2246 | 0.2760 (F) | — | 1.23x | `VERIFIED-FAIL/SLOWER (eager only)` |
| GELU tanh | 262144 elements, inference | 0.0782 | 0.1935 (F) | 0.2247 | 2.47x | `VERIFIED-PASS` |
| GELU tanh | 1048576 elements, inference | 0.2077 | 0.7545 (F) | 0.7330 | 3.53x | `VERIFIED-PASS` |
| GELU tanh | 1048576 elements, forward + backward | 0.5750 | 1.5778 (F) | — | 2.74x | `VERIFIED-PASS (eager only)` |
| GELU | 64 elements, inference | 0.0033 | 0.0232 (F) | 0.0348 | 6.96x | `VERIFIED-PASS` |
| GELU | 4096 elements, inference | 0.0066 | 0.0210 (F) | 0.0457 | 3.20x | `VERIFIED-PASS` |
| GELU | 4096 elements, forward + backward | 0.1087 | 0.1425 (F) | — | 1.31x | `VERIFIED-PASS (eager only)` |
| GELU | 16384 elements, inference | 0.0155 | 0.0208 (F) | 0.0494 | 1.34x | `VERIFIED-PASS` |
| GELU | 65536 elements, inference | 0.0429 | 0.0314 (F) | 0.0700 | 0.73x | `VERIFIED-FAIL/SLOWER` |
| GELU | 65536 elements, forward + backward | 0.2064 | 0.1689 (F) | — | 0.82x | `VERIFIED-FAIL/SLOWER (eager only)` |
| GELU | 262144 elements, inference | 0.0639 | 0.0710 (F) | 0.1333 | 1.11x | `VERIFIED-FAIL/SLOWER` |
| GELU | 1048576 elements, inference | 0.1566 | 0.2102 (F) | 0.3819 | 1.34x | `VERIFIED-PASS` |
| GELU | 1048576 elements, forward + backward | 0.4611 | 0.6061 (F) | — | 1.31x | `VERIFIED-PASS (eager only)` |
| Mish | 64 elements, inference | 0.0033 | 0.0027 (F) | 0.0295 | 0.80x | `VERIFIED-FAIL/SLOWER` |
| Mish | 4096 elements, inference | 0.0055 | 0.0378 (F) | 0.0470 | 6.85x | `VERIFIED-PASS` |
| Mish | 4096 elements, forward + backward | 0.0991 | 0.1305 (F) | — | 1.32x | `VERIFIED-PASS (eager only)` |
| Mish | 16384 elements, inference | 0.0113 | 0.1439 (F) | 0.0677 | 6.01x | `VERIFIED-PASS` |
| Mish | 65536 elements, inference | 0.0368 | 0.3115 (F) | 0.1432 | 3.89x | `VERIFIED-PASS` |
| Mish | 65536 elements, forward + backward | 0.2008 | 0.7672 (F) | — | 3.82x | `VERIFIED-PASS (eager only)` |
| Mish | 262144 elements, inference | 0.0545 | 0.3621 (F) | 0.4153 | 6.64x | `VERIFIED-PASS` |
| Mish | 1048576 elements, inference | 0.1202 | 1.4234 (F) | 1.4709 | 11.85x | `VERIFIED-PASS` |
| Mish | 1048576 elements, forward + backward | 0.4008 | 3.1890 (F) | — | 7.96x | `VERIFIED-PASS (eager only)` |
| CSR sample | V=20k deg~25 seeds=1024 fanout=10 | 0.0932 | 1.3033 (vectorized PyTorch) | — | 13.98x | `VERIFIED-PASS (no torch primitive)` |
| CSR sample | V=100k deg~30 seeds=4096 fanout=15 | 0.1994 | 2.9962 (vectorized PyTorch) | — | 15.03x | `VERIFIED-PASS (no torch primitive)` |
<!-- phase1-cpu:end -->

## Memory

Highest extra memory during the calls, in a fresh process each: outputs, saved tensors and scratch buffers.

<!-- memory:begin -->
**VERIFIED (local)** 2026-12-20 21:11, `python python/benchmarks/bench_memory.py --update-benchmarks`. Windows-10-10.0.19045-SP0, AMD64 Family 25 Model 33 Stepping 0, AuthenticAMD, Python 3.12.10, PyTorch 2.14.1+cu126, median of 3 processes.

| Memory | Case | `alrust` (MB) | PyTorch (MB) | alrust / PyTorch |
| :--- | :--- | :--- | :--- | :--- |
| RSS | RNN training step, dense B=64 T=64 H=256 | 59.7 | 40.3 | 1.48x |
| RSS | RNN training step, 64 sequences, len 16-128, H=256 | 48.0 | 38.0 | 1.26x |
| RSS | LSTM training step, 64 sequences, len 16-128, H=128 | 52.6 | 75.2 | 0.70x |
| RSS | LSTM training step, 64 sequences, len 16-128, H=256 | 80.5 | 113.0 | 0.71x |
| RSS | GRU training step, 64 sequences, len 16-128, H=128 | 53.8 | 66.7 | 0.81x |
| RSS | GRU training step, 64 sequences, len 16-128, H=256 | 80.6 | 116.1 | 0.69x |
| RSS | LSTM training step, 2 layers, both directions, 64 seq, len 16-128, H=128 | 125.2 | 163.3 | 0.77x |
| RSS | GRU training step, 2 layers, both directions, 64 seq, len 16-128, H=128 | 121.0 | 157.0 | 0.77x |
| RSS | Multi-hop sampling, V=1000k, 1024 seeds, [15, 10, 5] | 78.9 | 99.1 | 0.80x |
| VRAM | Multi-hop sampling, V=1000k, 1024 seeds, [15, 10, 5] | 71.5 | 65.7 | 1.09x |
<!-- memory:end -->

The tanh RNN needs more memory than PyTorch here, 1.25x to 1.5x: a loss. The LSTM, the GRU and the CPU sampler
need less, the GPU sampler slightly more. The LSTM and the GRU were measured with H=128 and H=256.

---

## Phase 1 — v2 GPU Results

<!-- phase1-gpu:begin -->
**VERIFIED (local)** 2026-12-20 21:13, `python python/benchmarks/bench_phase1_gpu.py --update-benchmarks`. Windows-10-10.0.19045-SP0, AMD64 Family 25 Model 33 Stepping 0, AuthenticAMD, Python 3.12.10, PyTorch 2.14.1+cu126, NVIDIA GeForce RTX 3060, CUDA 12.6. Median ms per call including GPU completion. The last column is alrust's CPU kernel plus the copy to the GPU.

| Module | Regime / Shape | `alrust-gpu` (ms) | PyTorch GPU (ms) | Speedup | Status | CPU kernel + copy (ms) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| CSR sample | V=20k deg~25 seeds=1024 fanout=10 | 0.1726 | 0.5371 (PyTorch top-k) | 3.11x | `VERIFIED-PASS` | 0.2921 |
| CSR sample | V=100k deg~30 seeds=4096 fanout=15 | 0.1892 | 0.6288 (PyTorch top-k) | 3.32x | `VERIFIED-PASS` | 0.4650 |
| CSR sample | V=1000k deg~30 seeds=65536 fanout=10 | 0.7665 | 2.5823 (PyTorch top-k) | 3.37x | `VERIFIED-PASS` | 8.5588 |
| Subgraph | V=100k deg~30 seeds=512 fanouts=[10, 10] | 2.1541 | 3.9130 (top-k + unique) | 1.82x | `VERIFIED-PASS` | 1.9906 |
| Subgraph | V=1000k deg~30 seeds=1024 fanouts=[15, 10, 5] | 4.8927 | 11.8656 (top-k + unique) | 2.43x | `VERIFIED-PASS` | 54.7149 |
| Mish | 4096 elements | 0.0172 | 0.0075 (F.mish) | 0.44x | `VERIFIED-FAIL/SLOWER` | — |
| Mish | 1048576 elements | 0.0326 | 0.0320 (F.mish) | 0.98x | `VERIFIED-FAIL/SLOWER` | — |
| Mish | 16777216 elements | 0.4801 | 0.4658 (F.mish) | 0.97x | `VERIFIED-FAIL/SLOWER` | — |

- **CSR sample (GPU):** passed the gate in every regime.
- **Mish (GPU):** `STATUS: FAILED / NOT ADOPTED`.
- **Subgraph (GPU):** passed the gate in every regime.
<!-- phase1-gpu:end -->

RNN on GPU: `FALLBACK TO PYTORCH GPU`. No kernel was written: PyTorch already calls cuDNN, a fused
vendor kernel that also handles packed sequences.

---

## Threads

Why a mid-size RNN was slower on 8 threads than on 4, and what PyTorch's busy-waiting workers cost.
The rule that follows from it is in [README.md](README.md#threads).

<!-- threads:begin -->
**VERIFIED (local)** 2026-12-20 21:07, `python python/benchmarks/bench_threads.py --update-benchmarks`. Windows-10-10.0.19045-SP0, AMD64 Family 25 Model 33 Stepping 0, AuthenticAMD, Python 3.12.10, PyTorch 2.14.1+cu126, 8 physical and 16 logical cores.

| Shape | Threads | Alone (ms) | Right after a PyTorch op (ms) | Same, spin set to 1 ms (ms) | Same, spin set to 0 (ms) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| B=16 T=32 H=128 | 1 | 0.453 | 0.463 | 0.474 | 0.474 |
| B=16 T=32 H=128 | 2 | 0.269 | 0.284 | 0.324 | 0.302 |
| B=16 T=32 H=128 | 4 | 0.185 | 0.211 | 0.201 | 0.206 |
| B=16 T=32 H=128 | 6 | 0.194 | 0.290 | 0.278 | 0.210 |
| B=16 T=32 H=128 | 8 | 0.200 | 0.295 | 0.299 | 0.221 |
| B=16 T=32 H=128 | 16 | 0.212 | 0.285 | 0.299 | 0.231 |
| B=64 T=64 H=256 | 1 | 12.151 | 12.662 | 13.100 | 12.564 |
| B=64 T=64 H=256 | 2 | 5.972 | 6.063 | 6.091 | 6.151 |
| B=64 T=64 H=256 | 4 | 3.109 | 3.198 | 3.151 | 3.144 |
| B=64 T=64 H=256 | 6 | 2.136 | 3.895 | 2.600 | 2.219 |
| B=64 T=64 H=256 | 8 | 1.989 | 3.556 | 3.130 | 2.877 |
| B=64 T=64 H=256 | 16 | 1.902 | 1.915 | 2.058 | 2.001 |

The same setting and work that never leaves PyTorch, 8 threads:

| PyTorch's own work | Default spin (ms) | 1 ms spin (ms) | 0 spin (ms) | 1 ms / default | 0 / default |
| :--- | :--- | :--- | :--- | :--- | :--- |
| exp, 40k elements | 0.0143 | 0.0146 | 0.0303 | 1.02x | 2.12x |
| exp, 40k elements, after a 3 ms pause | 0.0335 | 0.0400 | 0.0482 | 1.19x | 1.44x |
| exp, 4M elements | 0.8717 | 0.8559 | 0.8170 | 0.98x | 0.94x |
| matrix product 512x512 | 0.7032 | 0.6917 | 0.6028 | 0.98x | 0.86x |
| nn.LSTM, T=32 B=64 H=128 | 2.3953 | 2.2609 | 3.1546 | 0.94x | 1.32x |
| MLP training step with Adam | 2.0181 | 2.1606 | 2.4377 | 1.07x | 1.21x |
<!-- threads:end -->

Use `with alrust.torch_spin(0):` around the code that needs it; it restores the old setting. Neither
setting is free, and the sizes change between runs. Three runs on the reference machine:

| | 1 ms | 0 |
| :--- | :--- | :--- |
| alrust, `B=64 T=64 H=256`, slowdown after a PyTorch op | partly, completely, partly gone | gone, gone, partly gone (3.5 to 2.5 ms, alone 1.9 ms) |
| alrust, `B=16 T=32 H=128`, same | still there | mostly gone |
| Small PyTorch op (`exp`, 40k elements) | 1.41x, 0.93x and 0.99x of the default time | **3.37x, 2.22x and 2.27x slower** |
| MLP training step | 1.06x, 1.00x and 0.99x | 1.15x, 1.23x and 1.32x slower |

---

## Engineering ideas

Hypotheses and pass rules are in [DECISIONS.md](DECISIONS.md#phase-1-hardening-gap-analysis-and-ideas).

<!-- ideas:begin -->
**VERIFIED (local)** 2026-12-20 21:13, `python python/benchmarks/bench_ideas.py --update-benchmarks`. Windows-10-10.0.19045-SP0, AMD64 Family 25 Model 33 Stepping 0, AuthenticAMD, Python 3.12.10, PyTorch 2.14.1+cu126, 8 threads each.

| Idea | Case | `alrust` (ms) | Best alternative (ms) | Speedup | Status | Others |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| H1 jagged RNN | 32 sequences, len 10-128, H=128, inference | 1.4389 | 4.5753 (torch index pack) | 3.18x | `VERIFIED-PASS` | torch pack_sequence 5.863 |
| H1 jagged RNN | 32 sequences, len 10-128, H=128, gain over our packed path | 1.4150 | 1.9392 (alrust with pack_sequence) | 1.37x | `VERIFIED-PASS` | — |
| H1 jagged RNN | 32 sequences, len 10-128, H=128, training step | 2.8002 | 23.2526 (torch index pack) | 8.30x | `VERIFIED-PASS` | torch pack_sequence 27.755 |
| H1 jagged RNN | 16 sequences, len 8 and one 128, H=64, inference | 0.1263 | 1.8285 (torch index pack) | 14.48x | `VERIFIED-PASS` | torch pack_sequence 2.064 |
| H1 jagged RNN | 16 sequences, len 8 and one 128, H=64, gain over our packed path | 0.1274 | 0.4920 (alrust with pack_sequence) | 3.86x | `VERIFIED-PASS` | — |
| H1 jagged RNN | 16 sequences, len 8 and one 128, H=64, training step | 0.6633 | 11.5000 (torch index pack) | 17.34x | `VERIFIED-PASS` | torch pack_sequence 13.611 |
| H1 jagged RNN | 256 sequences, len 1-20, H=64, inference | 0.4161 | 1.3576 (torch index pack) | 3.26x | `VERIFIED-PASS` | torch pack_sequence 3.649 |
| H1 jagged RNN | 256 sequences, len 1-20, H=64, gain over our packed path | 0.3736 | 2.4689 (alrust with pack_sequence) | 6.61x | `VERIFIED-PASS` | — |
| H1 jagged RNN | 256 sequences, len 1-20, H=64, training step | 1.5157 | 5.3373 (torch index pack) | 3.52x | `VERIFIED-PASS` | torch pack_sequence 8.871 |
| H2 multi-hop sampling | V=100k deg~30 seeds=512 fanouts=[10, 10] | 1.5847 | 3.4735 (PyG pyg_lib) | 2.19x | `VERIFIED-PASS` | torch top-k + unique 16.784 |
| H2 multi-hop sampling | V=100k deg~30 seeds=512 fanouts=[10, 10], one alrust thread against PyG | 1.8478 | 3.4142 (PyG pyg_lib) | 1.85x | `VERIFIED-PASS` | — |
| H2 multi-hop sampling | V=100k deg~30 seeds=512 fanouts=[10, 10], gain from fusing | 1.5002 | 12.6480 (alrust one-hop + unique) | 8.43x | `VERIFIED-PASS` | — |
| H2 multi-hop sampling | V=1000k deg~30 seeds=1024 fanouts=[15, 10, 5] | 56.6934 | 175.7663 (PyG pyg_lib) | 3.10x | `VERIFIED-PASS` | torch top-k + unique 310.488 |
| H2 multi-hop sampling | V=1000k deg~30 seeds=1024 fanouts=[15, 10, 5], one alrust thread against PyG | 68.8236 | 180.5666 (PyG pyg_lib) | 2.62x | `VERIFIED-PASS` | — |
| H2 multi-hop sampling | V=1000k deg~30 seeds=1024 fanouts=[15, 10, 5], gain from fusing | 51.5070 | 233.8415 (alrust one-hop + unique) | 4.54x | `VERIFIED-PASS` | — |

PyG: `pyg_lib` 0.9.0+pt214cu126, default options. DGL: not applicable, its last release on PyPI (2.2.1) needs PyTorch 2.3 or older.

Time relative to always picking the faster engine, 96 random activation cases:

| Policy | Relative time |
| :--- | :--- |
| Always PyTorch | 1.508 |
| Always Rust | 1.161 |
| Built-in table | 1.043 |
| Calibrated router | 1.037 |

H3 `VERIFIED-PASS`: calibrated routing is within 10% of perfect and at least as good as either library.
Cases routed to Rust although PyTorch was faster: none.

Dense RNN, Rust speedup over `nn.RNN` in alternating calls, by number of steps `T`. `*` marks cells that the built-in rule gives to Rust:

| Mode | H | B | T=1 | T=2 | T=4 | T=8 | T=32 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| inference | 32 | 1 | 1.44x* | 1.74x* | 2.06x* | 2.88x* | 5.74x* |
| inference | 32 | 8 | 1.58x* | 1.83x* | 2.29x* | 3.08x* | 6.96x* |
| inference | 32 | 64 | 1.55x* | 1.71x* | 1.95x* | 2.34x* | 2.75x* |
| inference | 128 | 1 | 1.49x* | 1.79x* | 2.14x* | 2.73x* | 4.19x* |
| inference | 128 | 8 | 1.33x* | 1.44x* | 1.61x* | 1.82x* | 2.93x* |
| inference | 128 | 64 | 1.03x | 0.89x | 1.09x | 1.58x* | 2.53x* |
| inference | 256 | 1 | 1.49x* | 1.63x* | 1.86x* | 1.91x* | 2.46x* |
| inference | 256 | 8 | 0.90x | 1.00x | 0.96x | 1.38x* | 2.31x* |
| inference | 256 | 64 | 0.75x | 0.99x | 1.26x | 1.42x* | 1.64x* |
| inference | 512 | 1 | 1.43x | 1.34x | 1.43x | 1.23x | 0.98x |
| inference | 512 | 8 | 0.56x | 0.36x | 0.48x | 0.63x | 1.23x |
| inference | 512 | 64 | 0.42x | 0.59x | 0.76x | 0.94x | 1.35x |
| training | 32 | 1 | 0.77x | 0.96x | 1.15x | 2.00x* | 5.00x* |
| training | 32 | 8 | 0.85x | 0.97x | 1.48x | 2.23x* | 6.22x* |
| training | 32 | 64 | 0.85x | 1.19x | 1.38x | 1.84x* | 4.16x* |
| training | 128 | 1 | 0.79x | 1.05x | 1.29x | 1.88x* | 4.92x* |
| training | 128 | 8 | 0.82x | 0.99x | 1.20x | 1.82x* | 3.35x* |
| training | 128 | 64 | 0.74x | 0.88x | 0.96x | 1.35x* | 2.27x* |
| training | 256 | 1 | 0.79x | 0.97x | 1.32x | 1.92x* | 3.93x* |
| training | 256 | 8 | 0.73x | 0.85x | 0.95x | 1.23x* | 2.55x* |
| training | 256 | 64 | 0.59x | 0.67x | 0.86x | 1.15x* | 1.43x* |
| training | 512 | 1 | 0.63x | 0.57x | 0.85x | 0.79x | 1.06x |
| training | 512 | 8 | 0.31x | 0.27x | 0.26x | 0.36x | 0.91x |
| training | 512 | 64 | 0.22x | 0.32x | 0.44x | 0.68x | 1.12x |

`BELOW GATE`, although that rule gives them to Rust (not a full gate pass): T=8 B=8 H=256 training: 1.23x, T=8 B=64 H=256 training: 1.15x.
<!-- ideas:end -->

---

## Other Rust frameworks

Same weights and inputs, results compared before timing. Candle and Burn have no packed sequences,
so ragged batches are padded for them. Neither used an external BLAS.

<!-- competitors:begin -->
**VERIFIED (local)** 2026-12-18 23:46, `python python/benchmarks/bench_competitors.py --update-benchmarks`. Windows-10-10.0.19045-SP0, AMD64 Family 25 Model 33 Stepping 0, AuthenticAMD, Python 3.12.10, PyTorch 2.14.1+cu126 (not used here). Candle 0.11.1, Burn 0.22.1 (flex), 16 Rayon threads.

| Op | Regime / Shape | `alrust-core` (ms) | Candle (ms) | Burn (ms) | Speedup vs best | Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| RNN | B=1 T=1 H=64 | 0.0006 | 0.0194 | 0.0072 | 12.54x | `VERIFIED-PASS` |
| RNN | B=1 T=32 H=64 | 0.0111 | 0.3283 | 0.1740 | 15.71x | `VERIFIED-PASS` |
| RNN | dense B=16 T=32 H=128 | 0.1796 | 1.4199 | 1.3759 | 7.66x | `VERIFIED-PASS` |
| RNN | dense B=64 T=64 H=256 | 1.9004 | 21.5771 | 29.2820 | 11.35x | `VERIFIED-PASS` |
| RNN | ragged B=16 len 128,8x15 H=64 | 0.0634 | 2.6980 | 2.0477 | 32.30x | `VERIFIED-PASS` |
| RNN | ragged B=32 len 10-128 H=128 | 0.5319 | 9.5552 | 10.4660 | 17.96x | `VERIFIED-PASS` |
| SiLU | 4096 elements | 0.0021 | 0.0135 | 0.0277 | 6.52x | `VERIFIED-PASS` |
| SiLU | 65536 elements | 0.0315 | 0.0933 | 0.4354 | 2.96x | `VERIFIED-PASS` |
| SiLU | 1048576 elements | 0.6157 | 1.0209 | 7.4932 | 1.66x | `VERIFIED-PASS` |
| GELU | 4096 elements | 0.0033 | 0.0549 | 0.0577 | 16.52x | `VERIFIED-PASS` |
| GELU | 65536 elements | 0.0366 | 0.3287 | 0.9280 | 8.99x | `VERIFIED-PASS` |
| GELU | 1048576 elements | 0.5990 | 2.7042 | 15.1747 | 4.51x | `VERIFIED-PASS` |
| Mish | 4096 elements | 0.0024 | 0.0627 | 0.0883 | 26.16x | `VERIFIED-PASS` |
| Mish | 65536 elements | 0.0326 | 0.5728 | 1.4162 | 17.57x | `VERIFIED-PASS` |
| Mish | 1048576 elements | 0.5765 | 5.6658 | 22.9634 | 9.83x | `VERIFIED-PASS` |
<!-- competitors:end -->

---

## Profile and matrix back ends

**`UNVERIFIED (server)`**, 2026-12-20: times from the 2-core development server, not the reference machine. Repeat with
`python scripts/run_phase1.py --criterion` (Criterion) and `python scripts/profile_kernels.py` (Callgrind, Linux only).

Tanh RNN, forward pass, median microseconds with the 95 % interval, `cargo bench -p alrust-core`:

| Shape | Own AVX2 engine | `faer` | `faer`, weights transposed before | `matrixmultiply` |
| :--- | :--- | :--- | :--- | :--- |
| B1 T32 H64 | 9.8 (9.8 to 9.8) | 13.4 (13.3 to 13.4) | 15.2 (15.1 to 15.3) | 64.7 (64.6 to 64.7) |
| B1 T32 H256 | 174.2 (174.0 to 174.3) | 192.7 (191.5 to 193.9) | 214.1 (213.8 to 214.8) | 884.3 (883.4 to 884.7) |
| B16 T32 H128 | 328.8 (327.7 to 330.0) | 397.3 (389.5 to 403.1) | 359.9 (356.4 to 365.4) | 420.4 (419.2 to 421.4) |
| B64 T64 H256 | 6764.8 (6739.9 to 6815.4) | 11479.9 (11341.2 to 11539.5) | 10662.0 (10507.0 to 10769.0) | 9742.8 (9723.6 to 9765.0) |

| Kernel | Median, microseconds |
| :--- | :--- |
| `activations_f32/silu/256` | 0.138 |
| `activations_f32/silu/65536` | 49.778 |
| `activations_f32/gelu_tanh/256` | 0.278 |
| `activations_f32/gelu_tanh/65536` | 58.436 |
| `activations_f32/mish/256` | 0.157 |
| `activations_f32/mish/65536` | 41.448 |
| `csr_sample_20k_fanout10_seeds1024` | 76.073 |

Simulated L2 misses (512 KB, 8-way, one thread, 4 sequences of 64 steps), as a share of the cache lines of the recurrent weights
per step. Above 512 KB every step loads all weights again. Counts, not times:

| Cell | H | Weights | Instructions | Reading misses | Share per step |
| :--- | :--- | :--- | :--- | :--- | :--- |
| LSTM | 64 | 64 KB | 14.5 M | 3,819 | 0.01 |
| LSTM | 96 | 144 KB | 29.3 M | 39,406 | 0.07 |
| LSTM | 128 | 256 KB | 49.5 M | 258,633 | 0.25 |
| LSTM | 160 | 400 KB | 74.9 M | 428,365 | 0.26 |
| LSTM | 176 | 484 KB | 89.7 M | 1,004,542 | 0.51 |
| LSTM | 192 | 576 KB | 105.7 M | 2,807,619 | 1.19 |
| LSTM | 224 | 784 KB | 141.9 M | 3,809,442 | 1.19 |
| LSTM | 256 | 1024 KB | 183.4 M | 4,959,844 | 1.18 |
| GRU | 64 | 48 KB | 11.0 M | 3,342 | 0.02 |
| GRU | 96 | 108 KB | 22.0 M | 23,531 | 0.05 |
| GRU | 128 | 192 KB | 37.2 M | 113,480 | 0.14 |
| GRU | 160 | 300 KB | 56.3 M | 315,242 | 0.26 |
| GRU | 176 | 363 KB | 67.3 M | 385,622 | 0.26 |
| GRU | 192 | 432 KB | 79.3 M | 549,436 | 0.31 |
| GRU | 224 | 588 KB | 106.4 M | 2,850,179 | 1.18 |
| GRU | 256 | 768 KB | 137.4 M | 3,712,103 | 1.18 |

Quick comparisons with `pytest-benchmark`: `python -m pytest python/benchmarks/micro.py --benchmark-group-by=group`. They are for
comparing two versions of the code. Speed gates use `python/benchmarks/_common.py`.
