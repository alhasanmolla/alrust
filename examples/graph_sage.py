# SPDX-License-Identifier: MIT OR Apache-2.0
"""Train GraphSAGE on sampled mini-batches. Uses PyTorch Geometric if it is installed.

    python examples/graph_sage.py

``sample_subgraph`` replaces ``torch_geometric.loader.NeighborLoader``: it returns the nodes and the
``edge_index`` that every PyTorch Geometric layer takes.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

import alrust

try:
    from torch_geometric.nn import SAGEConv

    WITH_PYG = True
except (ImportError, AttributeError):  # AttributeError: PyG 2.x does not load with PyTorch 2.16
    WITH_PYG = False

    class SAGEConv(nn.Module):  # type: ignore[no-redef]
        """The same layer by hand: own features plus the mean of the neighbors."""

        def __init__(self, inputs: int, outputs: int) -> None:
            super().__init__()
            self.own, self.others = nn.Linear(inputs, outputs), nn.Linear(inputs, outputs, False)

        def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
            row, col = edge_index
            total = torch.zeros_like(x).index_add(0, col, x[row])
            count = torch.zeros(len(x)).index_add(0, col, torch.ones(len(col))).clamp(min=1)
            y: torch.Tensor = self.own(x) + self.others(total / count[:, None])
            return y


class Net(nn.Module):
    def __init__(self, inputs: int, hidden: int, classes: int) -> None:
        super().__init__()
        self.first: Any = SAGEConv(inputs, hidden)
        self.second: Any = SAGEConv(hidden, classes)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        y: torch.Tensor = self.second(F.relu(self.first(x, edge_index)), edge_index)
        return y


# A graph with two groups. A node mostly knows nodes of its own group; its features alone are noisy.
torch.manual_seed(0)
nodes, degree = 5000, 15
labels = torch.randint(0, 2, (nodes,))
groups = [torch.nonzero(labels == g).flatten() for g in (0, 1)]
same = torch.rand(nodes, degree) < 0.9
wanted = torch.where(same, labels[:, None], 1 - labels[:, None])
picks = [g[torch.randint(0, len(g), (nodes, degree))] for g in groups]
indices = torch.where(wanted == 0, picks[0], picks[1]).flatten()
indptr = torch.arange(0, nodes * degree + 1, degree)
features = torch.randn(nodes, 8) + 0.4 * labels[:, None]

model = Net(8, 32, 2)
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
order = torch.randperm(nodes)
train, test = order[:4000], order[4000:]


def predict(seeds: torch.Tensor, rng_seed: int) -> torch.Tensor:
    sub = alrust.sample_subgraph(indptr, indices, seeds, fanouts=[10, 5], rng_seed=rng_seed)
    # Compute on the small graph. The seeds are its first nodes.
    out: torch.Tensor = model(features[sub.nodes], torch.stack([sub.row, sub.col]))[: len(seeds)]
    return out


step = 0
for _ in range(3):
    for seeds in train[torch.randperm(len(train))].split(256):
        step += 1  # a new sample for every batch
        loss = F.cross_entropy(predict(seeds, step), labels[seeds])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

with torch.no_grad():
    accuracy = (predict(test, 0).argmax(1) == labels[test]).float().mean().item()
print(f"layers from {'PyTorch Geometric' if WITH_PYG else 'this file'}, accuracy {accuracy:.2f}")
assert accuracy > 0.85
