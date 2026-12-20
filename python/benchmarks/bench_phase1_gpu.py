# SPDX-License-Identifier: MIT OR Apache-2.0
"""Phase 1 v2 GPU gate: alrust CUDA kernels vs PyTorch on the same GPU.

Run (needs CUDA and a build with ``--features gpu``):
    python python/benchmarks/bench_phase1_gpu.py --update-benchmarks

A kernel is adopted only if it beats the fastest PyTorch variant by 1.3x in every regime; anything
else is logged as FAILED / NOT ADOPTED.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
import warnings

import torch
import torch.nn.functional as F
from _common import GATE, REPORTS, Fn, machine, table, update_section

import alrust
from alrust import _gpu

Row = tuple[str, str, float, float, str, float | None]


def time_gpu(fns: dict[str, Fn], budget_s: float = 0.4, rounds: int = 9) -> dict[str, float]:
    """Median milliseconds per call, including the time for the GPU to finish the work."""
    inner = {}
    for name, fn in fns.items():
        for _ in range(10):
            fn()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        inner[name] = max(1, int(budget_s / rounds / max(time.perf_counter() - t0, 1e-6)))
    samples: dict[str, list[float]] = {name: [] for name in fns}
    for _ in range(rounds):
        for name, fn in fns.items():
            t0 = time.perf_counter()
            for _ in range(inner[name]):
                fn()
            torch.cuda.synchronize()
            samples[name].append((time.perf_counter() - t0) * 1e3 / inner[name])
    return {name: statistics.median(v) for name, v in samples.items()}


def topk_sampler(
    indptr: torch.Tensor, indices: torch.Tensor, seeds: torch.Tensor, fanout: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pure PyTorch: random keys per edge, then top-k per seed. Returns the same three outputs."""
    start = indptr[seeds]
    deg = indptr[seeds + 1] - start
    max_deg = int(deg.max())
    valid = torch.arange(max_deg, device=seeds.device).unsqueeze(0) < deg.unsqueeze(1)
    keys = torch.rand(len(seeds), max_deg, device=seeds.device).masked_fill_(~valid, -1.0)
    vals, pos = keys.topk(min(fanout, max_deg), dim=1)
    eids = (start.unsqueeze(1) + pos)[vals >= 0]
    offsets = F.pad(deg.clamp(max=fanout).cumsum(0), (1, 0))
    return offsets, indices[eids], eids


def bench_sampler() -> list[Row]:
    rows: list[Row] = []
    gen = torch.Generator().manual_seed(42)
    for nodes, mean_deg, n_seeds, fanout in [
        (20_000, 25, 1024, 10),
        (100_000, 30, 4096, 15),
        (1_000_000, 30, 65_536, 10),
    ]:
        degrees = torch.randint(0, 2 * mean_deg + 1, (nodes,), generator=gen)
        indptr = F.pad(degrees.cumsum(0), (1, 0))
        indices = torch.randint(0, nodes, (int(indptr[-1]),), generator=gen)
        seeds = torch.randint(0, nodes, (n_seeds,), generator=gen)
        cpu, gpu = (indptr, indices, seeds), (indptr.cuda(), indices.cuda(), seeds.cuda())

        def ours(g: tuple[torch.Tensor, ...] = gpu, k: int = fanout) -> object:
            return _gpu.sample_neighbors(g[0], g[1], g[2], k, False, 7)

        def torch_topk(g: tuple[torch.Tensor, ...] = gpu, k: int = fanout) -> object:
            return topk_sampler(g[0], g[1], g[2], k)

        def cpu_copy(g: tuple[torch.Tensor, ...] = cpu, k: int = fanout) -> object:
            out = alrust.sample_neighbors(g[0], g[1], g[2], fanout=k)
            return [t.cuda() for t in out]

        ms = time_gpu({"alrust-gpu": ours, "topk": torch_topk, "cpu": cpu_copy})
        regime = f"V={nodes // 1000}k deg~{mean_deg} seeds={n_seeds} fanout={fanout}"
        rows.append(
            ("CSR sample", regime, ms["alrust-gpu"], ms["topk"], "PyTorch top-k", ms["cpu"])
        )
    return rows


def torch_subgraph(
    indptr: torch.Tensor, indices: torch.Tensor, seeds: torch.Tensor, fanouts: list[int]
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Multi-hop sampling from PyTorch ops: top-k per hop, then ``unique`` to relabel."""
    nodes, frontier, src, dst = seeds, seeds, [], []
    for fanout in fanouts:
        offsets, nbrs, _ = topk_sampler(indptr, indices, frontier, fanout)
        src.append(nbrs)
        dst.append(frontier.repeat_interleave(offsets.diff()))
        fresh = torch.unique(nbrs)
        frontier = fresh[~torch.isin(fresh, nodes)]
        nodes = torch.cat([nodes, frontier])
        if not len(frontier):
            break
    order = nodes.argsort()
    ends = torch.cat([torch.cat(src), torch.cat(dst)])
    row, col = order[torch.searchsorted(nodes[order], ends)].chunk(2)
    return nodes, row, col


def bench_subgraph() -> list[Row]:
    rows: list[Row] = []
    gen = torch.Generator().manual_seed(1)
    for nodes, n_seeds, fanouts in [(100_000, 512, [10, 10]), (1_000_000, 1024, [15, 10, 5])]:
        degrees = torch.randint(0, 61, (nodes,), generator=gen)
        indptr = F.pad(degrees.cumsum(0), (1, 0))
        indices = torch.randint(0, nodes, (int(indptr[-1]),), generator=gen)
        seeds = torch.randperm(nodes, generator=gen)[:n_seeds]
        cpu, gpu = (indptr, indices, seeds), (indptr.cuda(), indices.cuda(), seeds.cuda())

        def ours(g: tuple[torch.Tensor, ...] = gpu, f: list[int] = fanouts) -> object:
            return alrust.sample_subgraph(g[0], g[1], g[2], f, rng_seed=7)

        def composed(g: tuple[torch.Tensor, ...] = gpu, f: list[int] = fanouts) -> object:
            return torch_subgraph(g[0], g[1], g[2], f)

        def cpu_copy(g: tuple[torch.Tensor, ...] = cpu, f: list[int] = fanouts) -> object:
            return [t.cuda() for t in alrust.sample_subgraph(g[0], g[1], g[2], f)[:4]]

        ms = time_gpu({"alrust-gpu": ours, "torch": composed, "cpu": cpu_copy})
        regime = f"V={nodes // 1000}k deg~30 seeds={n_seeds} fanouts={fanouts}"
        rows.append(
            ("Subgraph", regime, ms["alrust-gpu"], ms["torch"], "top-k + unique", ms["cpu"])
        )
    return rows


def bench_mish() -> list[Row]:
    rows: list[Row] = []
    for n in (4096, 1_048_576, 16_777_216):
        x = torch.randn(n, device="cuda")

        def ours(x: torch.Tensor = x) -> object:
            return _gpu.mish(x)

        def ref(x: torch.Tensor = x) -> object:
            return F.mish(x)

        ms = time_gpu({"alrust-gpu": ours, "torch": ref})
        rows.append(("Mish", f"{n} elements", ms["alrust-gpu"], ms["torch"], "F.mish", None))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--update-benchmarks", action="store_true")
    args = parser.parse_args()
    warnings.filterwarnings("ignore", category=UserWarning)
    if not torch.cuda.is_available() or not _gpu.built():
        raise SystemExit("needs a CUDA device and a build with --features gpu")

    torch.cuda.manual_seed(0)
    command = "python python/benchmarks/bench_phase1_gpu.py --update-benchmarks"
    header = machine(
        command,
        f", {torch.cuda.get_device_name()}, CUDA {torch.version.cuda}. Median ms per call "
        "including GPU completion. The last column is alrust's CPU kernel plus the copy to the GPU",
    )
    rows = bench_sampler() + bench_subgraph() + bench_mish()
    adopted = {
        module: all(r[3] / r[2] >= GATE for r in rows if r[0] == module)
        for module in {r[0] for r in rows}
    }
    columns = ["Module", "Regime / Shape", "`alrust-gpu` (ms)", "PyTorch GPU (ms)", "Speedup"]
    columns += ["Status", "CPU kernel + copy (ms)"]
    cells = [
        [
            module,
            regime,
            f"{ours:.4f}",
            f"{ref:.4f} ({name})",
            f"{ref / ours:.2f}x",
            "`VERIFIED-PASS`" if ref / ours >= GATE else "`VERIFIED-FAIL/SLOWER`",
            "—" if cpu is None else f"{cpu:.4f}",
        ]
        for module, regime, ours, ref, name, cpu in rows
    ]
    verdicts = [
        f"- **{module} (GPU):** "
        + ("passed the gate in every regime." if ok else "`STATUS: FAILED / NOT ADOPTED`.")
        for module, ok in sorted(adopted.items())
    ]
    body = f"{header}\n\n{table(columns, cells)}\n\n" + "\n".join(verdicts)
    print(body)
    REPORTS.mkdir(exist_ok=True)
    payload = {"header": header, "rows": rows, "adopted": adopted}
    (REPORTS / "phase1_gpu.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    if args.update_benchmarks:
        update_section("phase1-gpu", body)


if __name__ == "__main__":
    main()
