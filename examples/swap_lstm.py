# SPDX-License-Identifier: MIT OR Apache-2.0
"""Put alrust into an existing model without training it again, then check results and speed.

python examples/swap_lstm.py
"""

from __future__ import annotations

import time

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_sequence

import alrust


def swap(model: nn.Module) -> nn.Module:
    """Replace every nn.LSTM and nn.GRU inside ``model``. The weights are copied."""
    for name, child in model.named_children():
        if type(child) is nn.LSTM and not child.proj_size:
            setattr(model, name, alrust.nn.LSTM.from_torch(child))
        elif type(child) is nn.GRU:
            setattr(model, name, alrust.nn.GRU.from_torch(child))
        else:
            swap(child)
    return model


class Tagger(nn.Module):
    """Stands for your own model."""

    def __init__(self) -> None:
        super().__init__()
        self.lstm = nn.LSTM(64, 128, num_layers=2, bidirectional=True)
        self.out = nn.Linear(256, 10)

    def forward(self, x: nn.utils.rnn.PackedSequence) -> torch.Tensor:
        y: torch.Tensor = self.out(self.lstm(x)[0].data)
        return y


def milliseconds(model: nn.Module, x: object) -> float:
    model(x)
    times = []
    for _ in range(20):
        start = time.perf_counter()
        model(x)
        times.append((time.perf_counter() - start) * 1e3)
    return sorted(times)[len(times) // 2]


torch.manual_seed(0)
lengths = torch.randint(20, 121, (32,)).tolist()
batch = pack_sequence([torch.randn(n, 64) for n in lengths], enforce_sorted=False)
old = Tagger().eval()
new = Tagger().eval()
new.load_state_dict(old.state_dict())
new = swap(new)

with torch.no_grad():
    torch.testing.assert_close(new(batch), old(batch), atol=1e-4, rtol=1e-4)
    print("same results")
    print(f"PyTorch {milliseconds(old, batch):.2f} ms, alrust {milliseconds(new, batch):.2f} ms")
