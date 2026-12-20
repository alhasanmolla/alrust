# 8. For research groups

**Goal:** you find out in an afternoon whether alrust helps your project, without changing your results.

## Step 1: Is it your case?

| You have | Expect on the test computer |
| :--- | :--- |
| LSTM or GRU on a `PackedSequence`, at least 16 sequences | Mostly 2 to 14 times as fast as before |
| LSTM on padded batches, much padding | The share of wasted steps: twice as many steps as needed, about twice as fast. Less if one sequence is much longer than the rest |
| LSTM on padded batches, little padding | Nothing. Stay with `nn.LSTM` |
| Neighbor sampling for a graph network on the CPU | 2 to 4 times as fast as PyTorch Geometric's sampler |
| Training on a GPU, no graph sampling | Nothing. PyTorch is already good at this |
| A CPU with AVX-512, or a Mac | LSTM and GRU run in PyTorch, so nothing yet |

How much time do you waste on padding? If this number is below 1.3, the LSTM is not worth changing:

```python
import torch

lengths = torch.tensor([12, 48, 31, 7])  # the lengths of one typical batch
print(round(len(lengths) * lengths.max().item() / lengths.sum().item(), 2))
```

```text
1.96
```

## Step 2: Try it on a trained model

You do not train again. `from_torch` copies the weights:

```python
import alrust

trained = torch.nn.LSTM(64, 128, num_layers=2, bidirectional=True)
fast = alrust.nn.LSTM.from_torch(trained)

# Or into a module that you already have:
other = alrust.nn.LSTM(64, 128, num_layers=2, bidirectional=True)
other.load_from_torch(trained)

# The names of the weights are PyTorch's, so checkpoints work in both directions.
print(list(fast.state_dict()) == list(trained.state_dict()))
```

```text
True
```

`examples/swap_lstm.py` replaces every LSTM and GRU inside a model, compares the results and measures both. Start from it.

## Step 3: Graph networks

`sample_subgraph` takes the place of `NeighborLoader` in PyTorch Geometric. The result goes into its layers as it is:

```text
sub = alrust.sample_subgraph(indptr, indices, seeds, fanouts=[10, 5], rng_seed=step)
out = model(features[sub.nodes], torch.stack([sub.row, sub.col]))[:len(seeds)]
```

`examples/graph_sage.py` trains a complete GraphSAGE this way, with PyTorch Geometric's layers if it is installed (tested with version 2.8.1 and PyTorch 2.6; that version does not load with PyTorch 2.16). Three points
before you switch:

- alrust expects *incoming* neighbors in `indices`: those a node receives messages from. PyTorch Geometric's `to_torch_csc_tensor()`
  stores them like this.
- Different node types, edge weights and times are not supported.
- The samples differ from those of `NeighborLoader`, even with the same seed. Both are uniform.

DGL: its newest package on PyPI needs PyTorch 2.3 or older, and alrust needs 2.6. The two cannot be installed together.

## Step 4: Keep your results reproducible

- Write down the versions of alrust and PyTorch, the CPU, and `alrust.router` settings if you calibrated.
- Results equal PyTorch's up to rounding (about 0.00001), not bit for bit. Compare final metrics over several seeds, as you would after a
  PyTorch update.
- Samples depend only on the graph, the starting nodes, `fanouts` and `rng_seed`, not on threads or the device.

## Step 5: Measure on your machine, and tell us

All published numbers come from one computer. Yours may be different, in both directions. In the source folder:

```text
python scripts/run_phase1.py
```

runs all tests and speed tests and writes your results into `BENCHMARKS.md`. Please open an issue with them, also if alrust is slower.

## Read and cite

The folder `paper/` has a draft about the method, with the maths, all failures and the limits. It is not peer-reviewed. `CITATION.cff` has the
entry to cite; on GitHub it appears as *Cite this repository*.
