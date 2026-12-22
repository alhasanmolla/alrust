# alrust: faster sequences and graphs in PyTorch

alrust makes some slow parts of PyTorch faster. You keep writing normal Python and PyTorch. The fast parts are written in
Rust, but **you never need to know Rust**.

Think of a kitchen. PyTorch is the cook who can make everything. alrust is a helper who is very fast at a few dishes. When
one of those dishes is ordered, the helper makes it. Everything else still goes to the cook.

## What it is good at

| Your problem | What alrust does | Page |
| :--- | :--- | :--- |
| Sequences of different lengths in an LSTM, GRU or RNN | Computes only the real steps, no padding | [Different lengths](4-different-lengths.md) |
| An LSTM that answers one request at a time | Uses several cores for a single sequence | [Replace nn.LSTM](3-replace-nn-lstm.md) |
| Picking neighbors in a big graph | Does all hops in one call | [Graphs](5-graphs.md) |
| Trying minGRU, SRU, QRNN, LRU and other new recurrent layers | Has them, with the time loop in one call | [New recurrent layers](9-new-layers.md) |
| SwiGLU, GeGLU, ReGLU, sparsemax or RMSNorm | Has them as functions and modules; Rust only after its speed test | [Gated units, sparsemax, RMSNorm](10-gated-units-and-sparsemax.md) |
| Any other activation, normalization, dropout variant or loss | Has them with PyTorch's arguments; Rust only after its speed test | [Activations, norms, losses](11-activations-norms-losses.md) |

## What it does not do

alrust is not faster at everything, and it does not pretend to be. Where PyTorch is as fast or faster, alrust hands the work
to PyTorch. Your results stay the same. See [When not to use it](7-problems.md#when-not-to-use-alrust).

## Start here

1. [Install it](1-install.md)
2. [First steps](2-first-steps.md)
3. [Replace nn.LSTM](3-replace-nn-lstm.md)
4. [Sequences of different lengths](4-different-lengths.md)
5. [Graphs](5-graphs.md)
6. [Activations and training](6-training.md)
7. [Problems and questions](7-problems.md)
8. [For research groups](8-research.md)
9. [New recurrent layers](9-new-layers.md)
10. [Gated units, sparsemax, RMSNorm](10-gated-units-and-sparsemax.md)
11. [Activations, norms, losses](11-activations-norms-losses.md)

Every example was run, and its printed result was compared with the one on the page.
