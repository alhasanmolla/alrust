# SPDX-License-Identifier: MIT OR Apache-2.0
"""Phase 1 v1 CPU benchmarks: alrust vs PyTorch eager and torch.compile.

Run:
    python python/benchmarks/bench_phase1_cpu.py                      # print only
    python python/benchmarks/bench_phase1_cpu.py --update-benchmarks  # also fill BENCHMARKS.md

How the numbers are made comparable:
- Every contender is timed in the same process, in repeated blocks; the median is reported.
- Both libraries get the same thread count, never more than the physical cores.
- alrust is timed after PyTorch's busy-waiting threads have gone to sleep (see bench_threads.py).
- The speedup is against the FASTEST PyTorch variant that ran (eager, padded, or compiled).
- If torch.compile does not run on this machine the row says so and is marked "eager only".
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
import warnings
from collections.abc import Callable
from dataclasses import asdict, dataclass

import numpy as np
import numpy.typing as npt
import torch
import torch.nn as nn
import torch.nn.functional as F
from _common import (
    GATE,
    REPORTS,
    Fn,
    machine,
    set_threads,
    table,
    time_all,
    try_compile,
    update_section,
)
from torch.nn.utils.rnn import PackedSequence, pack_padded_sequence

import alrust

IntArray = npt.NDArray[np.int64]


@dataclass
class Row:
    module: str
    regime: str
    alrust_ms: float
    eager_ms: float
    compile_ms: float | None
    baseline: str
    note: str = ""

    @property
    def speedup(self) -> float:
        best = self.eager_ms if self.compile_ms is None else min(self.eager_ms, self.compile_ms)
        return best / self.alrust_ms

    @property
    def status(self) -> str:
        status = "VERIFIED-PASS" if self.speedup >= GATE else "VERIFIED-FAIL/SLOWER"
        return f"{status} ({self.note})" if self.note else status


ROWS: list[Row] = []


def record(
    module: str, regime: str, ours: Fn, eager: dict[str, Fn], compiled: Fn | None, note: str = ""
) -> None:
    fns: dict[str, Fn] = {"alrust": ours, **eager}
    if compiled is not None:
        fns["torch.compile"] = compiled
    ms = time_all(fns)
    best_eager = min(eager, key=lambda k: ms[k])
    row = Row(
        module, regime, ms["alrust"], ms[best_eager], ms.get("torch.compile"), best_eager, note
    )
    ROWS.append(row)
    comp = "n/a" if row.compile_ms is None else f"{row.compile_ms:.4f}"
    print(
        f"{module:10s} {regime:46s} {row.alrust_ms:10.4f} {row.eager_ms:10.4f} {comp:>10s} "
        f"{row.speedup:8.2f}x  {row.status}  [{best_eager}]"
    )


# ------------------------------------------------------------------------------------------- RNN


def make_rnns(in_dim: int, hidden: int) -> tuple[nn.RNN, alrust.AlRustRNN]:
    ref = nn.RNN(in_dim, hidden)
    return ref, alrust.AlRustRNN.from_torch(ref)


def rnn_inference(t: int, b: int, i: int, h: int, label: str) -> None:
    ref, ours = make_rnns(i, h)
    ref.eval()
    ours.eval()
    x = torch.randn(t, b, i)
    with torch.no_grad():
        comp, note = try_compile(ref, x)
        comp_fn = None if comp is None else lambda: comp(x)
        record("RNN", label, lambda: ours(x), {"nn.RNN": lambda: ref(x)}, comp_fn, note)


def train_step(mod: nn.Module, x: torch.Tensor | PackedSequence) -> None:
    mod.zero_grad(set_to_none=True)
    y, _ = mod(x)
    (y.data if isinstance(y, PackedSequence) else y).sum().backward()


def backward_ms(mod: nn.Module, x: torch.Tensor, rounds: int = 60) -> float:
    out = []
    for k in range(rounds + 5):
        mod.zero_grad(set_to_none=True)
        loss = mod(x)[0].sum()
        t0 = time.perf_counter()
        loss.backward()
        if k >= 5:
            out.append((time.perf_counter() - t0) * 1e3)
    return statistics.median(out)


def rnn_training(t: int, b: int, i: int, h: int) -> None:
    ref, ours = make_rnns(i, h)
    x = torch.randn(t, b, i)
    tag = f"B={b} T={t} I={i} H={h}"
    comp, note = try_compile(ref, x)
    record(
        "RNN",
        f"dense {tag}, forward (grad on)",
        lambda: ours(x),
        {"nn.RNN": lambda: ref(x)},
        None if comp is None else lambda: comp(x),
        note,
    )
    a1, t1 = backward_ms(ours, x), backward_ms(ref, x)
    a2, t2 = backward_ms(ours, x), backward_ms(ref, x)
    row = Row("RNN", f"dense {tag}, backward", min(a1, a2), min(t1, t2), None, "nn.RNN")
    row.note = "eager only"
    ROWS.append(row)
    print(
        f"{'RNN':10s} {row.regime:46s} {row.alrust_ms:10.4f} {row.eager_ms:10.4f} {'n/a':>10s} "
        f"{row.speedup:8.2f}x  {row.status}  [nn.RNN]"
    )
    record(
        "RNN",
        f"dense {tag}, training step",
        lambda: train_step(ours, x),
        {"nn.RNN": lambda: train_step(ref, x)},
        None,
        "eager only",
    )


def rnn_ragged(lengths: list[int], i: int, h: int, label: str) -> None:
    ref, ours = make_rnns(i, h)
    lens = torch.tensor(lengths)
    x = torch.randn(max(lengths), len(lengths), i)
    packed = pack_padded_sequence(x, lens, enforce_sorted=False)
    eager: dict[str, Fn] = {"nn.RNN packed": lambda: ref(packed), "nn.RNN padded": lambda: ref(x)}
    with torch.no_grad():
        record("RNN", f"{label}, inference", lambda: ours(packed), eager, None, "eager only")
    record(
        "RNN",
        f"{label}, training step",
        lambda: train_step(ours, packed),
        {
            "nn.RNN packed": lambda: train_step(ref, packed),
            "nn.RNN padded": lambda: train_step(ref, x),
        },
        None,
        "eager only",
    )


def bench_rnn(cores: int) -> None:
    rnn_inference(1, 1, 64, 64, "streaming B=1 T=1 H=64, inference")
    rnn_inference(32, 1, 64, 64, "low latency B=1 T=32 H=64, inference")
    rnn_inference(32, 1, 256, 256, "low latency B=1 T=32 H=256, inference")
    rnn_inference(32, 4, 128, 128, "small batch B=4 T=32 H=128, inference")
    rnn_ragged([128] + [8] * 15, 64, 64, "ragged B=16 len 128,8x15 H=64")
    gen = np.random.default_rng(0)
    mixed = [int(v) for v in gen.integers(10, 129, size=32)]
    rnn_ragged(mixed, 128, 128, "ragged B=32 len 10-128 H=128")
    rnn_training(64, 32, 128, 128)
    rnn_training(64, 64, 256, 256)
    for n in sorted({1, max(1, cores // 2), cores}):
        set_threads(n)
        rnn_inference(32, 16, 128, 128, f"dense B=16 T=32 H=128, inference, {n} threads")
    set_threads(cores)


# ----------------------------------------------------------------------------------- Activations


def bench_activations() -> None:
    alrust.set_activation_policy("rust")  # measure the kernels, not the routing to PyTorch
    ops: list[tuple[str, Callable[..., torch.Tensor], Callable[..., torch.Tensor]]] = [
        ("SiLU", alrust.silu, F.silu),
        ("GELU tanh", lambda z: alrust.gelu(z, "tanh"), lambda z: F.gelu(z, approximate="tanh")),
        ("GELU", alrust.gelu, F.gelu),
        ("Mish", alrust.mish, F.mish),
    ]
    for name, ours, ref in ops:
        for n in (64, 4096, 16_384, 65_536, 262_144, 1_048_576):
            _bench_activation(name, n, ours, ref)


def _bench_activation(
    name: str, n: int, ours: Callable[..., torch.Tensor], ref: Callable[..., torch.Tensor]
) -> None:
    x = torch.randn(n)
    with torch.no_grad():
        comp, note = try_compile(ref, x)
        comp_fn = None if comp is None else lambda: comp(x)
        regime = f"{n} elements, inference"
        record(name, regime, lambda: ours(x), {"F": lambda: ref(x)}, comp_fn, note)
    if n in (4096, 65_536, 1_048_576):
        leaf, g = x.clone().requires_grad_(), torch.ones(n)
        record(
            name,
            f"{n} elements, forward + backward",
            lambda: torch.autograd.grad(ours(leaf), leaf, g),
            {"F": lambda: torch.autograd.grad(ref(leaf), leaf, g)},
            None,
            "eager only",
        )


# ------------------------------------------------------------------------------------------- CSR


def _loop_sampler(
    indptr: IntArray, indices: IntArray, seeds: IntArray, fanout: int, rng: np.random.Generator
) -> IntArray:
    parts = []
    for u in seeds:
        nbrs = indices[int(indptr[u]) : int(indptr[u + 1])]
        parts.append(nbrs if len(nbrs) <= fanout else rng.choice(nbrs, fanout, replace=False))
    return np.concatenate(parts)


def _vectorized_sampler(
    indptr: torch.Tensor, indices: torch.Tensor, seeds: torch.Tensor, fanout: int
) -> torch.Tensor:
    """Best pure-PyTorch formulation we know of: random keys per edge, then top-k per seed."""
    start = indptr[seeds]
    deg = indptr[seeds + 1] - start
    max_deg = int(deg.max())
    valid = torch.arange(max_deg).unsqueeze(0) < deg.unsqueeze(1)
    keys = torch.rand(len(seeds), max_deg).masked_fill_(~valid, -1.0)
    vals, pos = keys.topk(min(fanout, max_deg), dim=1)
    return indices[(start.unsqueeze(1) + pos)[vals >= 0]]


def bench_csr() -> None:
    for nodes, deg, n_seeds, fanout in [(20_000, 25, 1024, 10), (100_000, 30, 4096, 15)]:
        _bench_csr(nodes, deg, n_seeds, fanout)


def _bench_csr(nodes: int, mean_deg: int, n_seeds: int, fanout: int) -> None:
    rng = np.random.default_rng(42)
    degrees = rng.integers(0, 2 * mean_deg + 1, size=nodes)
    indptr = np.concatenate([[0], np.cumsum(degrees)]).astype(np.int64)
    indices = rng.integers(0, nodes, size=int(indptr[-1]), dtype=np.int64)
    seeds = rng.integers(0, nodes, size=n_seeds, dtype=np.int64)
    tp, ti, ts = (torch.from_numpy(a) for a in (indptr, indices, seeds))
    record(
        "CSR sample",
        f"V={nodes // 1000}k deg~{mean_deg} seeds={n_seeds} fanout={fanout}",
        lambda: alrust.sample_neighbors(tp, ti, ts, fanout=fanout, rng_seed=7),
        {
            "vectorized PyTorch": lambda: _vectorized_sampler(tp, ti, ts, fanout),
            "NumPy loop": lambda: _loop_sampler(indptr, indices, seeds, fanout, rng),
        },
        None,
        "no torch primitive",
    )


# ---------------------------------------------------------------------------------------- Report


def render_table() -> str:
    columns = ["Module", "Regime / Shape", "`alrust` (ms)", "PyTorch Eager (ms)"]
    columns += ["`torch.compile` (ms)", "Speedup vs Best PyTorch", "Status"]
    return table(
        columns,
        [
            [
                r.module,
                r.regime,
                f"{r.alrust_ms:.4f}",
                f"{r.eager_ms:.4f} ({r.baseline})",
                "—" if r.compile_ms is None else f"{r.compile_ms:.4f}",
                f"{r.speedup:.2f}x",
                f"`{r.status}`",
            ]
            for r in ROWS
        ],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("--update-benchmarks", action="store_true")
    args = parser.parse_args()
    warnings.filterwarnings("ignore", category=UserWarning)

    cores = torch.get_num_threads()  # PyTorch defaults to the physical core count
    set_threads(cores)
    torch.manual_seed(0)
    command = "python python/benchmarks/bench_phase1_cpu.py --update-benchmarks"
    header = machine(command, f", {cores} threads each, median ms per call")
    print(header)
    print(f"{'':57s} {'alrust':>10s} {'eager':>10s} {'compile':>10s}  speedup")
    bench_rnn(cores)
    bench_activations()
    bench_csr()

    REPORTS.mkdir(exist_ok=True)
    data = [{**asdict(r), "speedup": r.speedup, "status": r.status} for r in ROWS]
    payload = json.dumps({"header": header, "rows": data}, indent=2)
    (REPORTS / "phase1_cpu.json").write_text(payload, encoding="utf-8")
    if args.update_benchmarks:
        update_section("phase1-cpu", f"{header}\n\n{render_table()}")


if __name__ == "__main__":
    main()
