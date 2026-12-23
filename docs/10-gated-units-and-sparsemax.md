# 10. Gated units, sparsemax and RMSNorm

**You need:** a transformer-style MLP with a gated activation or RMSNorm, or a softmax whose outputs may be exactly zero.

## Gated linear units

A gated linear unit splits its input in two halves `a` and `b` and multiplies one by an activation of the other. alrust
has four, as functions in `alrust.nn` and as modules:

| Function | Module | Result |
| :--- | :--- | :--- |
| `alrust.nn.glu` | `alrust.nn.GLU` | `a * sigmoid(b)`, the same as `torch.nn.functional.glu` |
| `alrust.nn.swiglu` | `alrust.nn.SwiGLU` | `a * silu(b)` |
| `alrust.nn.geglu` | `alrust.nn.GeGLU` | `a * gelu(b)`; `approximate="tanh"` for the tanh form |
| `alrust.nn.reglu` | `alrust.nn.ReGLU` | `a * relu(b)` |

`a, b = x.chunk(2, dim)`, so the last dimension (or `dim`) must be even, and the result is half as wide. The activation
is on the **second** half, as in PyTorch's `glu`. Code that puts it on the first half gives the same result with the two
halves of its projection swapped. These are the activations only: the `nn.Linear` layers around them stay as they are.

```python
import torch

import alrust

torch.manual_seed(0)
x = torch.randn(4, 8)
a, b = x.chunk(2, -1)
y = alrust.nn.swiglu(x)
print(y.shape, torch.allclose(y, a * torch.nn.functional.silu(b)))
print(alrust.nn.GeGLU(approximate="tanh"))
```

```text
torch.Size([4, 4]) True
GeGLU(dim=-1, approximate='tanh')
```

## Sparsemax

`alrust.nn.sparsemax(z, dim=-1)` is like a softmax, but small values become exactly zero: it is the closest point to `z`
whose values are not negative and add up to one (Martins and Astudillo, 2016). PyTorch has no sparsemax; alrust's Rust
version sorts each row once. A row that contains NaN or `+inf` has no sparsemax; the Rust version returns NaN for it.

```python
import torch

import alrust

z = torch.tensor([[1.0, 2.0, 3.0], [0.1, 0.2, 0.0]])
print(alrust.nn.sparsemax(z))
```

```text
tensor([[0.0000, 0.0000, 1.0000],
        [0.3333, 0.4333, 0.2333]])
```

## RMSNorm

`alrust.nn.rms_norm(x, normalized_shape, weight=None, eps=None)` and `alrust.nn.RMSNorm` have the same arguments as
`torch.nn.functional.rms_norm` and `torch.nn.RMSNorm`, and the module has the same `state_dict`, so a saved model loads
into either. PyTorch's CPU version is several separate steps; alrust's Rust version does one pass per row.

```python
import torch

import alrust

torch.manual_seed(0)
norm = alrust.nn.RMSNorm(8)
norm.load_state_dict(torch.nn.RMSNorm(8).state_dict())
x = torch.randn(3, 8)
print(torch.allclose(norm(x), torch.nn.functional.rms_norm(x, (8,), norm.weight), atol=1e-6))
```

```text
True
```

## When does Rust run?

As everywhere in alrust: only where it passed a speed test against PyTorch, including `torch.compile`. The test ran on
the reference computer (Ryzen 7 5800X, AVX2) on 2026-12-23. Rust now runs for `float32` on an AVX2 CPU, at the shapes
where it was clearly faster (DECISIONS.md, "Batch B2, routing"): Sparsemax at nearly every size measured (2.8x to 17x),
RMSNorm with a weight at most sizes (1.3x to 2.1x), and the gated units at some sizes only (GeGLU mostly at 1 to 16 rows
and at 256 x 4096; SwiGLU at 16 to 256 rows; GLU and ReGLU at two sizes each). GeGLU with `approximate="tanh"` and
RMSNorm without a weight were not in the test, so they run PyTorch, as does everything on other CPUs. The results are the
same either way, up to rounding.

The other activations, norms and losses of the research list (LayerNorm, GroupNorm, softmax, cross-entropy, Focal,
Dice, InfoNCE and more) are in chapter 11.
