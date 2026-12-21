# 3. Replace nn.LSTM

**Goal:** your own model uses alrust, with the same results as before.

**You need:** a model with `torch.nn.LSTM`, `torch.nn.GRU` or `torch.nn.RNN`.

## New model: change one name

```python
import torch

import alrust

lstm = alrust.nn.LSTM(16, 64, num_layers=2, bidirectional=True, dropout=0.1)
```

Before, it said `torch.nn.LSTM`. Everything in the brackets stays the same.

`alrust.nn.LSTM` and `alrust.AlRustLSTM` are the same thing with two names. Use the one you like.

## Trained model: keep its weights

The *weights* are the numbers a model has learned. `from_torch` makes a new module with a copy of them:

```python
old = torch.nn.LSTM(16, 64)  # imagine that this one is trained
new = alrust.nn.LSTM.from_torch(old)

x = torch.randn(30, 1, 16)  # 30 steps, 1 sequence
with torch.no_grad():  # inference: we do not train here
    same = torch.allclose(new(x)[0], old(x)[0], atol=1e-5)
print(same)
```

```text
True
```

Saved files work too, in both directions, because the names of the weights are the same:

```python
new.load_state_dict(old.state_dict())
old.load_state_dict(new.state_dict())
print(list(new.state_dict()) == list(old.state_dict()))
```

```text
True
```

## When does the fast part run?

alrust uses Rust only for the kinds of input where it passed a speed test. Everything else goes to PyTorch on its own.

| Input | LSTM | GRU |
| :--- | :--- | :--- |
| Sequences of **different lengths**, as a `PackedSequence`: 16 or more sequences, the longest with 16 or more steps, hidden size 32 to 256 | Rust | Rust |
| **1 to 4 sequences** of equal length, inference only, hidden size 64 to 256 | Rust | PyTorch |
| Everything else | PyTorch | PyTorch |

This is for normal 32-bit numbers (`float32`) on a processor where PyTorch uses AVX2. Most PCs of the last ten years have it.
On processors with AVX-512 (for example Ryzen 7000 and newer) and on Apple computers the LSTM and the GRU use PyTorch,
because the Rust versions have not passed a speed test there yet. Check yours with
`python -c "import torch; print(torch.backends.cpu.get_cpu_capability())"`.

## How much faster is it?

That depends on your computer and your data, so measure it:

```python
import time


def milliseconds(model, data, repeats=50):
    with torch.no_grad():
        model(data)  # the first call is always slower
        start = time.perf_counter()
        for _ in range(repeats):
            model(data)
    return (time.perf_counter() - start) / repeats * 1000


old = torch.nn.LSTM(128, 128)
new = alrust.nn.LSTM.from_torch(old)
x = torch.randn(200, 1, 128)
print(f"PyTorch {milliseconds(old, x):.2f} ms, alrust {milliseconds(new, x):.2f} ms")
```

On the test computer (Ryzen 7 5800X) this shape took 1.07 ms with PyTorch and 0.36 ms with alrust.

## Common mistakes

- **Forgetting `torch.no_grad()`.** Without it PyTorch prepares for training, and a batch of equal lengths then runs in PyTorch.
- **Expecting `proj_size` to be fast.** An LSTM with `proj_size` works, but always runs in PyTorch.

Next: [Sequences of different lengths](4-different-lengths.md)
