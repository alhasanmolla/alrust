# 9. Layers PyTorch does not have

**You need:** a sequence model and the wish to try one of the newer recurrent layers.

## Seven layers with a simple time loop

Some newer recurrent layers are fast to train because every hidden unit only looks at itself from one step to the next.
alrust has seven of them. They are called like `torch.nn.RNN`: `output, state = layer(input, state)`.

| Layer | From | In one sentence |
| :--- | :--- | :--- |
| `alrust.nn.MinGRU` | Feng et al., 2024 | A GRU whose gate looks only at the input |
| `alrust.nn.MinLSTM` | Feng et al., 2024 | The same idea for the LSTM |
| `alrust.nn.QRNN` | Bradbury et al., 2017 | Gates from a small window of inputs, then "forget or keep" |
| `alrust.nn.SRU` | Lei et al., 2018 | A cell with a highway around it |
| `alrust.nn.IndRNN` | Li et al., 2018 | Each hidden unit has its own single recurrent weight |
| `alrust.nn.RGLRU` | De et al., 2024 | The recurrence inside Griffin and Hawk |
| `alrust.nn.LRU` | Orvieto et al., 2023 | A linear recurrence with complex numbers |

```python
import torch
from torch.nn.utils.rnn import pack_sequence

import alrust

torch.manual_seed(0)
layer = alrust.nn.MinGRU(16, 32)
output, state = layer(torch.randn(50, 4, 16))  # 50 steps, 4 sequences
print(output.shape, state.shape)

sequences = [torch.randn(n, 16) for n in (30, 12, 7)]
packed_output, state = layer(pack_sequence(sequences, enforce_sorted=False))
print(packed_output.data.shape)
```

```text
torch.Size([50, 4, 32]) torch.Size([1, 4, 32])
torch.Size([49, 32])
```

Different lengths work as for the LSTM: no padding, only the 49 real steps are computed.

## How it is fast

For each layer, one matrix product computes the gate inputs of all steps, in PyTorch. Then **one** Rust call computes the
gates, the time loop and the output together, forward and backward. Written in PyTorch, the same loop makes several
calls for every step.

Whether Rust or PyTorch runs is decided the same way as everywhere in alrust: Rust only where it passed a speed test.
For these layers that means a processor where PyTorch uses AVX2, `float32`, a hidden size up to 256 and up to 64
sequences, and either a `PackedSequence` or at least 256 steps. Everything else runs the PyTorch version. The results
are the same either way, up to rounding. The speed test and the full rule are in BENCHMARKS.md and DECISIONS.md.

## Put alrust into a model you have

`alrust.optimize` replaces `nn.LSTM`, `nn.GRU`, `nn.RNN`, `nn.GELU`, `nn.SiLU` and `nn.Mish` in a model by alrust's
versions, with the same weights:

```python
model = torch.nn.Sequential(torch.nn.Linear(8, 8), torch.nn.GELU())
fast = alrust.optimize(model)
print(type(fast[1]).__name__)
```

```text
AlRustGELU
```

`model` itself stays as it was; pass `inplace=True` to change it instead.

Next: [Problems and questions](7-problems.md)
