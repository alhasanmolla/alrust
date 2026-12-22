# Roadmap and decision table

Every family named in the project mandate of 2026-12-20, judged before any code is written. Failed work is in
[RESEARCH_LOG.md](RESEARCH_LOG.md), measured results are in [BENCHMARKS.md](BENCHMARKS.md).

## How to read it

Rust needs a reason: **(a)** variable-length data without padding, **(b)** an operation PyTorch lacks, **(c)** small,
low-latency CPU calls, **(d)** running without PyTorch, **(e)** sparse or graph operations and data pipelines,
**(f)** quantized CPU kernels.

| Status | Meaning |
| :--- | :--- |
| `VERIFIED-PASS` | Built, and past its gate on the reference machine |
| `CANDIDATE_LOW_MARGIN` | 1.02x to 1.14x and significant under the tiered gate (DECISIONS.md, "Batch B1, tiered gate"). Not adopted; to be checked again on the target machine |
| `RESEARCH-RETEST` | Missed its gate, but the limit leaves room |
| `ARCHITECTURALLY_BOUND` | A hardware limit rules out 1.3x |
| `UNVERIFIED` | Has a reason for Rust, nothing measured yet. The hypothesis may be wrong |
| `DELEGATE` | No reason for Rust, or a good native library exists. Not planned |

**Only `VERIFIED-PASS`, `RESEARCH-RETEST` and `ARCHITECTURALLY_BOUND` rest on measurements.** Every other row is a
judgement from how the operation works and from general knowledge of the named libraries. No speed is promised for them.

## Order of work

1. **Finish recurrent layers:** multi-layer, bidirectional and dropout are done. Idea H6 for small dense LSTM
   batches passed its second gate, up to H=256. Done, except the dense GRU and training on small dense batches.
2. **Release 0.1.0** with what is proven; the files are prepared, see [RELEASING.md](RELEASING.md). Other people's machines
   are the biggest open question, above all [CPUs with AVX-512](RESEARCH_LOG.md#r5-lstm-and-gru-on-cpus-with-avx-512),
   where the LSTM and GRU use PyTorch for now.
3. **GNN message passing** next to the samplers, which are the other proven strength.
4. **Ragged CPU attention, fused linear recurrences, small int8 models without PyTorch:** one at a time, each with a gate.
5. Everything else only if a user asks for it.

## Recurrent and sequence models

| Family | Rust? | Hypothesis | Must beat | Status |
| :--- | :--- | :--- | :--- | :--- |
| Tanh (Elman) RNN, one layer | Yes (a, c) | Weights packed once, one fork per sequence | `nn.RNN`, oneDNN, Candle, Burn | `VERIFIED-PASS` up to H=256; see [gate exceptions](BENCHMARKS.md#gate-exceptions) |
| LSTM, GRU, one layer, packed | Yes (a) | PyTorch works step by step, alrust in windows | PyTorch's packed route; padding as information | `VERIFIED-PASS` |
| LSTM, dense | (c) | Split the recurrence by rows | oneDNN | `VERIFIED-PASS` for inference on 1 to 4 sequences up to H=256; `RESEARCH-RETEST` for the rest, [R2](RESEARCH_LOG.md#r2-dense-lstm) |
| GRU, dense and equal lengths | (c) | PyTorch has no fast dense GRU on the CPU; 3.5x to 4.8x over it in two information rows | `nn.GRU` | `UNVERIFIED`, needs a gate |
| Multi-layer, bidirectional, dropout | Yes (a) | Same kernels; both directions can run at once | Same PyTorch modules | `VERIFIED-PASS` |
| minGRU, minLSTM, QRNN, RG-LRU, LRU, IndRNN, SRU (batch B1) | Yes (b) | PyTorch has no native kernel, so each step pays for several calls; the gates come from one matrix product, the loop is fused in Rust | The PyTorch loop and a `torch.compile`d loop | Gate passed on the reference machine for packed input and dense input with at least 256 steps (`VERIFIED (local)`, routing in DECISIONS.md, "Batch B1, routing"). Dense input with fewer steps: `UNVERIFIED` against `torch.compile`, runs in PyTorch |
| Peephole LSTM, CIFG, LayerNorm LSTM, MGU, Jordan RNN | Yes (a, b) | As above, but the recurrence holds a matrix product per step | A `torch.compile`d loop | `UNVERIFIED`, not built (AUDIT_MATRIX.md) |
| TCN, causal and dilated Conv1d | No | A convolution, oneDNN is tuned for it | oneDNN | `DELEGATE` |

## Activations, normalization, losses

| Family | Rust? | Hypothesis | Must beat | Status |
| :--- | :--- | :--- | :--- | :--- |
| Mish, GELU, SiLU, CPU | Yes (b) | Cheaper polynomials | ATen, `torch.compile` | `VERIFIED-PASS` in the routed ranges, [R4](RESEARCH_LOG.md#r4-silu-and-large-exact-gelu-on-the-cpu) |
| Mish, GPU | No | Memory bandwidth | `F.mish` | `ARCHITECTURALLY_BOUND` at 16M elements, `NOT_ADOPTED` below, [R1](RESEARCH_LOG.md#r1-mish-on-the-gpu) |
| ReLU, LeakyReLU, SELU | No | One or two instructions per element: memory decides | ATen | `DELEGATE` |
| GLU, SwiGLU, GeGLU, ReGLU (batch B2) | Yes (b) | Split, activate and multiply in one pass; PyTorch writes `act(b)` first, then multiplies | PyTorch eager, `torch.compile` | Built and tested; `UNVERIFIED` until the B2 gate runs. PyTorch meanwhile |
| Sparsemax (batch B2) | Yes (b) | PyTorch has none; the sort-based form takes several passes | Sort-based PyTorch, `torch.compile` | Built and tested; `UNVERIFIED` until the B2 gate runs. PyTorch meanwhile |
| The rest of section 2.13: 13 element-wise activations and PReLU, softmax, log-softmax, Gumbel-softmax, LayerNorm, BatchNorm, GroupNorm, InstanceNorm, LocalResponseNorm, WeightNorm, SpectralNorm, dropout, DropPath, stochastic depth, 26 losses (B2 backfill) | Yes (b) | One pass for the loss and one for its gradient where PyTorch chains several operations; the probe found room for every item (BENCHMARKS.md, "B2 backfill") | PyTorch eager, `torch.compile` | Built and tested; `UNVERIFIED` until the backfill gate runs on the reference machine (`bench_b2x.py`). PyTorch meanwhile. GPU: no CUDA kernel before `probe_b2x_gpu.py` runs on the RTX 3060 |
| RMSNorm (batch B2) | Yes (b) | PyTorch's CPU `rms_norm` is several operations; one pass per row instead | `F.rms_norm`, `torch.compile` | Built and tested; `UNVERIFIED` until the B2 gate runs. PyTorch meanwhile |
| Cross-entropy | Yes (b) | Loss without writing the log-softmax of all classes first | `F.cross_entropy`, `torch.compile` | Built in the B2 backfill (with label smoothing, focal, NLL and multi-class margin); `UNVERIFIED` until its gate runs |
| MSE, Huber, BCE, KL, quantile, focal, triplet, InfoNCE, IoU | No | Small share of a training step | ATen, `torch.compile` | `DELEGATE` |
| CTC | (a) | Variable-length dynamic programming | `F.ctc_loss`, which is native already | `UNVERIFIED`, low |

## Graphs and sparse data

| Family | Rust? | Hypothesis | Must beat | Status |
| :--- | :--- | :--- | :--- | :--- |
| Neighbor and multi-hop sampling, CPU and GPU | Yes (e) | Sampling, de-duplication and relabelling in one pass | PyG's `pyg_lib`, PyTorch ops | `VERIFIED-PASS` |
| Negative sampling, link-prediction batches | Yes (e) | Reuses the sampler | PyG | `UNVERIFIED` |
| GCN, GraphSAGE, GIN, MPNN, PNA on CSR | Yes (e) | One pass per node instead of gather, then scatter | `torch.sparse` with MKL, `pyg_lib`, `torch_scatter` | `UNVERIFIED`, **after the release** |
| GAT, GATv2, graph transformer | Yes (e) | Softmax per node fused with the aggregation | PyG | `UNVERIFIED` |
| Heterogeneous and temporal sampling | Yes (e) | Reuses the sampler, with time filters | `pyg_lib` | `UNVERIFIED` |
| TopK and DiffPool pooling | No | Sorting and dense products | PyTorch | `DELEGATE` |
| SpMV, SpGEMM | (e) | Limited by memory for large matrices | MKL sparse, SciPy | `UNVERIFIED`, low |

## Attention and transformers

| Family | Rust? | Hypothesis | Must beat | Status |
| :--- | :--- | :--- | :--- | :--- |
| Dense multi-head attention, FlashAttention style, CPU and GPU | No | Already tiled, flash kernels on the GPU | `scaled_dot_product_attention` | `DELEGATE` |
| Ragged attention, CPU | Yes (a) | Work grows with the square of each length, so padding costs more than in an RNN | SDPA with masks and nested tensors | `UNVERIFIED` |
| Longformer, BigBird, sliding window | (a, b) | Only the needed blocks | SDPA with masks, FlexAttention | `UNVERIFIED` |
| Linear attention, Performer, Linformer | No | Dense matrix products | oneDNN, MKL | `DELEGATE` |
| RoPE, ALiBi, relative positions | No | Cheap next to attention | ATen | `DELEGATE` |

## State-space models and neural ODEs

| Family | Rust? | Hypothesis | Must beat | Status |
| :--- | :--- | :--- | :--- | :--- |
| Mamba selective scan, S4, S5, LRU, CPU | Yes (b, c) | A step-by-step scan PyTorch has no CPU kernel for; fits the RNN engine | A compiled PyTorch loop | `UNVERIFIED` |
| The same on the GPU | No | Tuned CUDA kernels exist | `mamba-ssm` | `DELEGATE` |
| RK4, Dopri5, Euler around a Python model | No | The model's own calls take the time | `torchdiffeq` | `DELEGATE` |
| Liquid and continuous-time RNNs | (b) | Fused solver and cell | A compiled loop | `UNVERIFIED`, low |

## Vision, generative models, audio

| Family | Rust? | Hypothesis | Must beat | Status |
| :--- | :--- | :--- | :--- | :--- |
| Convolutions, ResNet, VGG, EfficientNet, ConvNeXt, ViT, Swin, DeiT | No | Dense, GPU work | oneDNN, cuDNN | `DELEGATE` |
| YOLO, DETR, SAM, Mask R-CNN models; RoI Align, FPN | No | Native already | torchvision | `DELEGATE` |
| NMS and box decoding, CPU | (c) | Small branching loops | torchvision's C++ NMS | `UNVERIFIED`, low |
| Resize, crop, normalize, decode | (e) | Fusing saves passes over memory | torchvision v2, OpenCV, DALI | `UNVERIFIED`, strong rivals |
| DDPM, DDIM, flow matching, GAN, StyleGAN, CycleGAN, autoencoder, VAE, normalizing flows | No | The network takes nearly all the time | PyTorch on the GPU | `DELEGATE` |
| STFT, mel, MFCC | (e) | One pass from samples to features | torchaudio, MKL's FFT | `UNVERIFIED`, low |
| CLIP, LLaVA preprocessing | No | Made of the parts above | The parts above | `DELEGATE` |

## Classic machine learning and statistics

| Family | Rust? | Hypothesis | Must beat | Status |
| :--- | :--- | :--- | :--- | :--- |
| Linear and logistic regression, MLP | No | Dense products | BLAS, PyTorch | `DELEGATE` |
| Decision trees, random forest, boosting | No | Years of tuning to match | XGBoost, LightGBM | `DELEGATE` |
| SVM, KNN, naive Bayes | No | Native already | scikit-learn, FAISS | `DELEGATE` |
| K-means, DBSCAN, hierarchical, GMM, spectral clustering | No | Native already | scikit-learn, FAISS | `DELEGATE` |
| PCA, t-SNE, UMAP | No | Dense algebra, or tuned native code | scikit-learn, openTSNE, umap-learn | `DELEGATE` |
| HMC, NUTS, variational inference (ELBO), Bayesian neural networks | No | The model's gradient takes the time | NumPyro, nutpie (Rust already) | `DELEGATE` |
| ARIMA, SARIMA, ETS, Prophet, GARCH, VAR | No | Outside PyTorch, compiled rivals exist | statsforecast, statsmodels | `DELEGATE` |
| Kalman filter over many series | (a, b) | Small matrices, many steps: like a small-batch RNN | A compiled PyTorch loop | `UNVERIFIED`, low |
| DeepAR, N-BEATS, N-HiTS, TFT | No | Built from LSTMs and dense layers; DeepAR gains from the LSTM | PyTorch | `DELEGATE` |

## Optimizers and scientific computing

| Family | Rust? | Hypothesis | Must beat | Status |
| :--- | :--- | :--- | :--- | :--- |
| Adam, AdamW, SGD, Adagrad | No | One pass over memory either way: Adam moves 28 bytes per `f32` parameter | PyTorch with `fused=True` | `DELEGATE` |
| RMSprop, Adadelta, RAdam, LAMB, Lion, Sophia, AdaBelief | (b) | PyTorch has no fused CPU version of some, so it makes several passes | `foreach`, `torch.compile` | `UNVERIFIED`, low: large models train on the GPU |
| Shampoo, L-BFGS | No | Dense factorizations and products | LAPACK, MKL | `DELEGATE` |
| GEMM, SVD, eigenvalues, Cholesky, FFT | No | Near the hardware limit already | MKL, OpenBLAS | `DELEGATE` |
| Krylov, Lanczos, matrix exponential | No | Their cost is SpMV | SciPy | `DELEGATE` |
| PDE, FEM, FDM stencils | No | Outside PyTorch | Numba, Devito, FEniCS | `DELEGATE` |
| CMA-ES, differential evolution, Gaussian processes | No | The objective takes the time | pycma, BoTorch | `DELEGATE` |

## Reinforcement learning

| Family | Rust? | Hypothesis | Must beat | Status |
| :--- | :--- | :--- | :--- | :--- |
| GAE and returns | (b, c) | A backward loop over time, slow in Python | A vectorized PyTorch loop, Numba | `UNVERIFIED`, small and cheap to try |
| Prioritized replay | (e) | Tree updates in batches | TorchRL, which has C++ trees | `UNVERIFIED`, low |
| DQN family, REINFORCE, A2C, A3C, PPO, TRPO, DDPG, TD3, SAC, world models (Dreamer) | No | Networks and environments take the time | TorchRL, Stable-Baselines3 | `DELEGATE` |
| Environment stepping | No | A simulator, not a kernel | EnvPool | `DELEGATE` |

## Text, search and data loading

| Family | Rust? | Hypothesis | Must beat | Status |
| :--- | :--- | :--- | :--- | :--- |
| BPE, WordPiece, SentencePiece, Unigram, streaming detokenizer | No | Written in Rust or C++ already | Hugging Face `tokenizers` (Rust), SentencePiece | `DELEGATE` |
| Embedding lookup, Word2Vec, FastText | No | Limited by memory latency | `EmbeddingBag`, gensim, fastText | `DELEGATE` |
| Vector search, HNSW | No | Mature native code | FAISS, hnswlib | `DELEGATE` |
| BERT, GPT, T5 and LLM pipelines | No | Dense GPU work | PyTorch, vLLM | `DELEGATE` |
| Batching variable-length data, sorting by length | Yes (a, e) | Feeds `forward_jagged` without padding | `pad_sequence` + `DataLoader` | `UNVERIFIED`, fits the proven part |
| General data loading, feature encoding, audio and video decoding | No | Disk and codecs take the time | `DataLoader`, TorchCodec, FFmpeg | `DELEGATE` |

## Inference without PyTorch

| Family | Rust? | Hypothesis | Must beat | Status |
| :--- | :--- | :--- | :--- | :--- |
| RNN, LSTM, GRU from safetensors, without PyTorch | Yes (d) | `alrust-core` has no Python in it; small download, fast start | ONNX Runtime, tract | `UNVERIFIED` |
| WebAssembly build of the same | Yes (d) | Scalar path exists; SIMD would be new | ONNX Runtime Web, tract | `UNVERIFIED` |
| Int8 recurrent layers | Yes (f) | A quarter of the weight memory, so larger models fit the cache | PyTorch's dynamic quantization, ONNX Runtime | `UNVERIFIED` |
| Int8 and int4 for large models | No | Very strong rivals | llama.cpp, ONNX Runtime | `DELEGATE` |
| General ONNX runtime | No | Exists in Rust | tract, rten, ONNX Runtime | `DELEGATE` |
| Serving, dynamic batching | No | A server product, not a kernel library | vLLM, Triton | `DELEGATE` |

## Gaps between the mandate and the project

| Mandate | State on 2026-12-20 | Action |
| :--- | :--- | :--- |
| Baseline: 15 steps, 113 Python tests | Out of date: 18 steps and 217 tests on the reference machine | Use [BENCHMARKS.md](BENCHMARKS.md) |
| `alrust.nn.LSTM`, `load_from_torch` | Both names work, for all modules | Done |
| Full `LICENSE` file, SPDX headers | `LICENSE-MIT` and `LICENSE-APACHE` are complete, every source file has the header | Done. Keeping both licenses is allowed by the mandate |
| Rust 1.85 | The CPU build compiles with it. The GPU build needs 1.88, the Rust tests 1.88 (`proptest`) | Documented in [COMPAT.md](COMPAT.md) |
| Latest PyTorch | 2.16.0 (2026-12-17) passes the tests on the development server; speed measured with 2.14.1 | Measure again before the release |
| manylinux wheels, macOS x86_64, publish workflow | Prepared for Windows, Linux and Apple Silicon. Not for Intel Macs: PyTorch has had no packages for them since 2.3 | Runs once the project is on GitHub |
| Tutorials, docs site, contributing guide, code of conduct | Done for what exists (`docs/`). No tutorials on optimizers, quantization or use without PyTorch, because alrust does not have them | Extend with each feature |
| Paper | Draft in `paper/`, compiled, every number generated from the logs | Results from other machines, then peer review |
| DGL comparison | Impossible: its last PyPI release needs PyTorch 2.3 or older | Closed |

Three goals of the mandate are not written into the project as claims, because nothing supports them: that alrust is
strictly better than leaving PyTorch, that it matches native Rust in general, and that labs will have to adopt it.
