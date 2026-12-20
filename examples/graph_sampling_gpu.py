# SPDX-License-Identifier: MIT OR Apache-2.0
"""Sample on the GPU and on the CPU: same result, and which is faster on your computer?

    python examples/graph_sampling_gpu.py

Needs an NVIDIA GPU and a build with GPU support: maturin develop --release --features gpu
"""

from __future__ import annotations

import time

import torch

import alrust
from alrust.graph import Subgraph

nodes, degree = 1_000_000, 30
indptr = torch.arange(0, nodes * degree + 1, degree)
indices = torch.randint(0, nodes, (nodes * degree,))
seeds = torch.randperm(nodes)[:1024]


def run(device: str) -> tuple[Subgraph, float]:
    """Sample on ``device``; the time includes moving the result to the GPU if there is one."""
    inputs = [t.to(device) for t in (indptr, indices, seeds)]
    target = "cuda" if torch.cuda.is_available() else "cpu"
    times = []
    for _ in range(10):
        start = time.perf_counter()
        sub = alrust.sample_subgraph(*inputs, fanouts=[15, 10, 5], rng_seed=1)
        sub.nodes.to(target), sub.row.to(target), sub.col.to(target)
        if target == "cuda":
            torch.cuda.synchronize()
        times.append((time.perf_counter() - start) * 1e3)
    return sub, sorted(times)[len(times) // 2]


on_cpu, cpu_ms = run("cpu")
print(f"CPU: {cpu_ms:.1f} ms for {len(on_cpu.nodes)} nodes and {len(on_cpu.row)} edges")
if not torch.cuda.is_available():
    print("no CUDA device here, nothing to compare")
else:
    on_gpu, gpu_ms = run("cuda")
    print(f"GPU: {gpu_ms:.1f} ms")
    same = all(
        torch.equal(getattr(on_cpu, field), getattr(on_gpu, field).cpu())
        for field in ("nodes", "row", "col", "eids")
    )
    print("identical samples:", same)
