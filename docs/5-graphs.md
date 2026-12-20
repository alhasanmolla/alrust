# 5. Graphs

**Goal:** you pick neighbors from a big graph and use them in a graph network.

## How a graph is stored

alrust uses the *CSR* format. It is two lists. Picture a phone book:

- `indices` is one long list with the friends of everybody: first all friends of person 0, then those of person 1, and so on.
- `indptr` says where each person's part starts.

```text
person 0 knows 1, 2        indptr  = [0, 2, 3, 5]
person 1 knows 0           indices = [1, 2, 0, 0, 1]
person 2 knows 0, 1                   ----  -  ----
                                      of 0 of 1 of 2
```

## Pick neighbors over several steps

*Hop 1* means friends. *Hop 2* means friends of friends. `fanouts=[10, 5]` means: up to 10 friends of each starting person,
then up to 5 friends of each person found.

```python
import torch

import alrust

# A random graph: 1000 nodes with 20 neighbors each
indptr = torch.arange(0, 20_001, 20)
indices = torch.randint(0, 1000, (20_000,))

seeds = torch.tensor([7, 42])  # where we start
sub = alrust.sample_subgraph(indptr, indices, seeds, fanouts=[10, 5], rng_seed=1)

print(sub.nodes[:2].tolist())  # the starting nodes always come first
print(len(sub.row) == len(sub.col) == sum(sub.edges_per_hop))
```

```text
[7, 42]
True
```

| Field | Meaning |
| :--- | :--- |
| `sub.nodes` | The real numbers of the nodes that were found |
| `sub.row`, `sub.col` | The lines between them, from neighbor to target. They count from 0 within this small graph |
| `sub.eids` | Which line of the big graph each one is |
| `rng_seed` | The same number always gives the same sample |

## Use it in a graph network

Fetch the features of the found nodes, and put the lines into an `edge_index`. This is the format of PyTorch Geometric.

```python
features = torch.randn(1000, 16)  # 16 numbers for every node

x = features[sub.nodes]
edge_index = torch.stack([sub.row, sub.col])

# One simple step by hand: every node receives the sum of its neighbors
received = torch.zeros_like(x).index_add(0, edge_index[1], x[edge_index[0]])
print(received.shape == x.shape)
```

```text
True
```

With PyTorch Geometric it would be `GCNConv(16, 32)(x, edge_index)`.

On the test computer, sampling over several hops was 2.1 to 4.2 times as fast as `pyg_lib`, the sampler of PyTorch Geometric.

## On an NVIDIA GPU

Move the three inputs to the GPU. The result is then on the GPU as well, and it is the same sample, number for number:

```text
on_gpu = alrust.sample_subgraph(indptr.cuda(), indices.cuda(), seeds.cuda(), fanouts=[10, 5], rng_seed=1)
torch.equal(on_gpu.nodes.cpu(), sub.nodes)     # True
```

This needs a build with GPU support: `maturin develop --release --features gpu` in the source folder. The packages for `pip`
do not contain it. Without it, alrust warns once and lets PyTorch operations do the work.

Is it worth it? On the test computer (RTX 3060) the GPU was 1.6 to 2.7 times as fast as PyTorch operations on the same GPU. For 512
starting nodes and two hops, sampling on the CPU and copying the result was just as fast. Measure your own case with
`examples/graph_sampling_gpu.py`.

## Common mistakes

- **Using `sub.row` as real node numbers.** They are local. `sub.nodes[sub.row]` gives the real ones.
- **The same `rng_seed` in every round.** You then always get the same sample. Use a new number for each batch.

Next: [Activations and training](6-training.md)
