# 7. Problems and questions

## When not to use alrust

- **Your model runs on a graphics card.** PyTorch is excellent there. alrust passes the work on, so you gain nothing, except
  in graph sampling with a special build.
- **Your sequences all have the same length and come in big batches.** PyTorch is as fast or faster.
- **Your model is mostly big matrix products**, such as a transformer. That is PyTorch's home ground.
- **You need gradients of gradients.** alrust raises an error.

## Questions

**Do I need Rust?** No. The package is ready to use.

**Are the results the same as PyTorch's?** Yes, up to tiny rounding differences in the last digits, as between two PyTorch
versions. The tests compare them.

**Why is my model not faster?** Check these, in this order:

1. Is your input in the [table of fast inputs](3-replace-nn-lstm.md#when-does-the-fast-part-run)?
2. Is the LSTM the slow part at all? If it takes 5 % of the time, making it faster changes little.
3. Is the data on the CPU and `float32`?
4. Does your processor use AVX2 in PyTorch? `torch.backends.cpu.get_cpu_capability()` must say `AVX2` for the LSTM and GRU.

**It is slower right after other PyTorch work.** On Windows, PyTorch's helpers keep their processor cores busy for a moment
after they finish, in case more work comes. This takes them away from alrust. You can tell them to let go at once:

```python
import torch

import alrust

gru = alrust.nn.GRU(8, 32)
with alrust.torch_spin(0):  # only inside this block
    output, memory = gru(torch.randn(10, 2, 8))
print(output.shape)
```

```text
torch.Size([10, 2, 32])
```

Small PyTorch operations inside the block get slower, so measure whether it helps you.

**How many cores does it use?** `alrust.set_num_threads(8)` sets the number. Use the number of *real* cores of your
processor.

**I see "CPU-only; falling back to PyTorch".** Your tensor is on a graphics card, and PyTorch does the work. This is only a
note, and it comes once.

**On my Mac I get "could not create a primitive".** This is a [bug in PyTorch
2.15.0 and 2.16.0](https://github.com/pytorch/pytorch/issues/210121), with or without alrust: on Apple Silicon its LSTM fails if
you give it one sequence inside `torch.no_grad()`. Install an older version with `python -m pip install "torch<2.15"`, or switch
off the part that fails:

```python
lstm = alrust.nn.LSTM(8, 32)
with torch.no_grad(), torch.backends.mkldnn.flags(enabled=False):
    output, memory = lstm(torch.randn(10, 1, 8))
print(output.shape)
```

```text
torch.Size([10, 1, 32])
```

## Report a problem

Open an [issue](https://github.com/alhasanmolla/alrust/issues). Please include:

- what you did, as a short piece of code
- what you expected and what happened
- the output of `python -c "import alrust, torch, platform; print(alrust.__version__, torch.__version__, platform.platform())"`
