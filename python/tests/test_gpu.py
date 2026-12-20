# SPDX-License-Identifier: MIT OR Apache-2.0
"""v2 GPU kernels on a real CUDA device. Needs a build with ``--features gpu``.

Machines without a GPU deselect these with ``-m "not gpu"``; the kernel source itself is checked
there by ``cargo test -p alrust-gpu --features host-test``.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn.functional as F

import alrust
from alrust import _gpu


def _graph(num_nodes: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    rng = np.random.default_rng(seed)
    degrees = rng.integers(0, 40, size=num_nodes)
    degrees[:3] = (0, 1, 500)
    indptr = np.concatenate([[0], np.cumsum(degrees)]).astype(np.int64)
    indices = rng.integers(0, num_nodes, size=int(indptr[-1]), dtype=np.int64)
    return torch.from_numpy(indptr), torch.from_numpy(indices)


CASES = [(10, False), (1, False), (0, False), (64, False), (200, False), (7, True)]


pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(
        not (torch.cuda.is_available() and _gpu.built()),
        reason="needs CUDA and a build with --features gpu",
    ),
]


@pytest.fixture
def cuda_graph() -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
    yield _graph(20_000, seed=5)


@pytest.mark.parametrize("fanout,replace", CASES)
def test_gpu_sampler_is_identical_to_cpu(
    cuda_graph: tuple[torch.Tensor, torch.Tensor], fanout: int, replace: bool
) -> None:
    indptr, indices = cuda_graph
    seeds = torch.randint(0, 20_000, (5000,))
    seeds[:3] = torch.tensor([0, 1, 2])
    want = alrust.sample_neighbors(indptr, indices, seeds, fanout, replace, rng_seed=9)
    got = _gpu.sample_neighbors(indptr.cuda(), indices.cuda(), seeds.cuda(), fanout, replace, 9)
    for g, w in zip(got, want, strict=True):
        assert g.device.type == "cuda"
        assert torch.equal(g.cpu(), torch.as_tensor(w))


def test_public_api_samples_on_the_gpu(
    cuda_graph: tuple[torch.Tensor, torch.Tensor], monkeypatch: pytest.MonkeyPatch
) -> None:
    indptr, indices = cuda_graph
    seeds = torch.arange(2000)
    want = alrust.sample_neighbors(indptr, indices, seeds, 10, rng_seed=1)
    dev = (indptr.cuda(), indices.cuda(), seeds.cuda())
    calls: list[int] = []
    real = _gpu.sample_neighbors

    def counted(*args: Any) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        calls.append(1)
        return real(*args)

    monkeypatch.setattr(_gpu, "sample_neighbors", counted)
    try:
        for policy, gpu_calls in (("fallback", 1), ("error", 2), ("copy_to_cpu", 2)):
            alrust.set_device_policy(policy)  # type: ignore[arg-type]
            got = alrust.sample_neighbors(dev[0], dev[1], dev[2], fanout=10, rng_seed=1)
            assert len(calls) == gpu_calls
            for g, w in zip(got, want, strict=True):
                assert g.device.type == "cuda"
                assert torch.equal(g.cpu(), w)
    finally:
        alrust.set_device_policy("fallback")


def test_gpu_sampler_rejects_bad_input(cuda_graph: tuple[torch.Tensor, torch.Tensor]) -> None:
    indptr, indices = (t.cuda() for t in cuda_graph)
    for bad in (-1, 20_000):
        with pytest.raises(IndexError):
            _gpu.sample_neighbors(indptr, indices, torch.tensor([0, bad]).cuda(), 5, False, 0)
    with pytest.raises(ValueError):
        _gpu.sample_neighbors(indptr, indices[:10], torch.arange(20_000).cuda(), 5, False, 0)
    empty = _gpu.sample_neighbors(indptr, indices, indptr[:0], 5, False, 0)
    assert [t.numel() for t in empty] == [1, 0, 0]


def test_gpu_work_is_ordered_on_a_custom_stream(
    cuda_graph: tuple[torch.Tensor, torch.Tensor],
) -> None:
    indptr, indices = cuda_graph
    seeds = torch.arange(20_000)
    want = alrust.sample_neighbors(indptr, indices, seeds, 10, False, rng_seed=3)
    stream = torch.cuda.Stream()  # type: ignore[no-untyped-call]
    with torch.cuda.stream(stream):
        # The inputs are still being produced on this stream when the kernel is queued.
        dev = [t.cuda(non_blocking=True) + 0 for t in (indptr, indices, seeds)]
        got = _gpu.sample_neighbors(dev[0], dev[1], dev[2], 10, False, 3)
        total = got[1].sum()
    stream.synchronize()
    assert total.item() == torch.as_tensor(want[1]).sum().item()


def test_gpu_mish_matches_torch() -> None:
    x = torch.linspace(-100, 100, 100_001, device="cuda")
    torch.testing.assert_close(_gpu.mish(x), F.mish(x), atol=1e-5, rtol=1e-5)
