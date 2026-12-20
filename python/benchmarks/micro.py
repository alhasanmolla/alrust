# SPDX-License-Identifier: MIT OR Apache-2.0
"""Quick timings with pytest-benchmark. For comparing two versions of the code, not for speed gates.

Run:
    python -m pytest python/benchmarks/micro.py --benchmark-group-by=group
    python -m pytest python/benchmarks/micro.py --benchmark-autosave     # then again later with
    python -m pytest python/benchmarks/micro.py --benchmark-compare
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest
import torch
import torch.nn.functional as F
from torch.nn.utils.rnn import PackedSequence, pack_sequence

import alrust

HIDDEN = 128


def packed() -> PackedSequence:
    lengths = torch.randint(20, 61, (32,), generator=torch.Generator().manual_seed(0)).tolist()
    return pack_sequence([torch.randn(n, HIDDEN) for n in lengths], enforce_sorted=False)


@pytest.mark.parametrize("library", ["alrust", "torch"])
@pytest.mark.parametrize("name", ["LSTM", "GRU"])
def test_packed(benchmark: Any, name: str, library: str) -> None:
    benchmark.group = f"{name}, 32 sequences of length 20 to 60, H={HIDDEN}"
    model = getattr(alrust.nn if library == "alrust" else torch.nn, name)(HIDDEN, HIDDEN)
    x = packed()
    with torch.no_grad():
        benchmark(model, x)


@pytest.mark.parametrize("library", ["alrust", "torch"])
def test_single_sequence(benchmark: Any, library: str) -> None:
    benchmark.group = f"LSTM, one sequence of 64 steps, H={HIDDEN}"
    model = (alrust.nn if library == "alrust" else torch.nn).LSTM(HIDDEN, HIDDEN)
    x = torch.randn(64, 1, HIDDEN)
    with torch.no_grad():
        benchmark(model, x)


@pytest.mark.parametrize("fn", [alrust.mish, F.mish], ids=["alrust", "torch"])
def test_mish(benchmark: Any, fn: Callable[[torch.Tensor], torch.Tensor]) -> None:
    benchmark.group = "Mish, 65536 elements"
    benchmark(fn, torch.randn(65536))


def test_subgraph(benchmark: Any) -> None:
    benchmark.group = "Subgraph, 100k nodes, 512 seeds, [10, 10]"
    nodes, degree = 100_000, 30
    indptr = torch.arange(0, nodes * degree + 1, degree)
    indices = torch.randint(0, nodes, (nodes * degree,))
    benchmark(alrust.sample_subgraph, indptr, indices, torch.arange(512), [10, 10], rng_seed=1)
