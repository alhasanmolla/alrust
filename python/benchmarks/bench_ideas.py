# SPDX-License-Identifier: MIT OR Apache-2.0
"""Tests the engineering ideas in DECISIONS.md, each stated as a hypothesis with a pass rule.

H1  Jagged input: running concatenated sequences directly beats every PyTorch way to pack them.
H2  Fused multi-hop sampling beats (a) PyTorch ops and (b) our own one-hop sampler + torch.unique.
    PyG's C++ sampler is included if ``pyg_lib`` is installed, also against one alrust thread,
    because PyG runs one thread per call and parallelizes over batches instead:
        pip install pyg_lib -f https://data.pyg.org/whl/torch-2.14.0+cu126.html
    (use your own PyTorch and CUDA versions in that address)
H3  Calibrated routing picks the faster engine: total time over random sizes is within 10% of
    always choosing the winner, and better than always using one library.

Run:
    python python/benchmarks/bench_ideas.py --update-benchmarks
"""

from __future__ import annotations

import argparse
import json
import math
import warnings
from collections.abc import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F
from _common import GATE, REPORTS, Fn, machine, set_threads, table, time_all, update_section
from bench_phase1_gpu import torch_subgraph
from torch.nn.utils.rnn import PackedSequence, pack_sequence, pad_packed_sequence

import alrust
from alrust import router
from alrust.nn import rust_activation

Row = list[str]
COLUMNS = ["Idea", "Case", "`alrust` (ms)", "Best alternative (ms)", "Speedup", "Status", "Others"]


def add(rows: list[Row], idea: str, case: str, fns: dict[str, Fn]) -> None:
    ms = time_all(fns)
    ours, *others = ms.items()
    best = min(others, key=lambda kv: kv[1])
    speedup = best[1] / ours[1]
    rest = ", ".join(f"{k} {v:.3f}" for k, v in others if k != best[0]) or "—"
    status = "`VERIFIED-PASS`" if speedup >= GATE else "`VERIFIED-FAIL/SLOWER`"
    rows.append(
        [idea, case, f"{ours[1]:.4f}", f"{best[1]:.4f} ({best[0]})", f"{speedup:.2f}x"]
        + [status, rest]
    )
    print(" | ".join(rows[-1]), flush=True)


# --------------------------------------------------------------------------------- H1: jagged RNN


def torch_vectorized_pack(
    rnn: nn.RNN, values: torch.Tensor, lengths: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """The fastest pure PyTorch route we know: compute the packing index, no padding at all."""
    sorted_len, order = lengths.sort(descending=True, stable=True)
    starts = (lengths.cumsum(0) - lengths)[order]
    steps = torch.arange(int(sorted_len[0])).unsqueeze(1)
    mask = steps < sorted_len
    gather = (starts + steps)[mask]
    inverse = torch.empty_like(order)
    inverse[order] = torch.arange(len(order))
    packed = PackedSequence(values[gather], mask.sum(1), order, inverse)
    out, h_n = rnn(packed)
    y = torch.empty_like(out.data)
    y[gather] = out.data
    return y, h_n


def torch_pack_sequence(
    rnn: nn.RNN, values: torch.Tensor, lengths: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """The documented route: split, ``pack_sequence``, ``pad_packed_sequence``."""
    packed = pack_sequence(list(torch.split(values, lengths.tolist())), enforce_sorted=False)
    out, h_n = rnn(packed)
    return pad_packed_sequence(out)[0], h_n


def bench_jagged(rows: list[Row]) -> None:
    gen = torch.Generator().manual_seed(0)
    cases = {
        "32 sequences, len 10-128, H=128": (torch.randint(10, 129, (32,), generator=gen), 128),
        "16 sequences, len 8 and one 128, H=64": (torch.tensor([8] * 15 + [128]), 64),
        "256 sequences, len 1-20, H=64": (torch.randint(1, 21, (256,), generator=gen), 64),
    }
    for case, (lengths, h) in cases.items():
        _bench_jagged_case(rows, case, lengths, h)


def _bench_jagged_case(rows: list[Row], case: str, lengths: torch.Tensor, h: int) -> None:
    ref = nn.RNN(h, h)
    ours = alrust.AlRustRNN.from_torch(ref)
    values = torch.randn(int(lengths.sum()), h)

    def packed_path() -> object:
        parts = list(torch.split(values, lengths.tolist()))
        out, h_n = ours(pack_sequence(parts, enforce_sorted=False))
        return pad_packed_sequence(out)[0], h_n

    with torch.no_grad():
        y, h_n = ours.forward_jagged(values, lengths)
        y_ref, h_n_ref = torch_vectorized_pack(ref, values, lengths)
        torch.testing.assert_close(y, y_ref, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(h_n, h_n_ref, atol=1e-4, rtol=1e-4)
        fns: dict[str, Fn] = {
            "alrust jagged": lambda: ours.forward_jagged(values, lengths),
            "torch index pack": lambda: torch_vectorized_pack(ref, values, lengths),
            "torch pack_sequence": lambda: torch_pack_sequence(ref, values, lengths),
        }
        add(rows, "H1 jagged RNN", f"{case}, inference", fns)
        fns = {
            "alrust jagged": lambda: ours.forward_jagged(values, lengths),
            "alrust with pack_sequence": packed_path,
        }
        add(rows, "H1 jagged RNN", f"{case}, gain over our packed path", fns)

    def step(
        run: Callable[[], tuple[torch.Tensor, torch.Tensor]], m: nn.Module
    ) -> Callable[[], None]:
        def go() -> None:
            m.zero_grad(set_to_none=True)
            y, h_n = run()
            (y.sum() + h_n.sum()).backward()  # type: ignore[no-untyped-call]

        return go

    fns = {
        "alrust jagged": step(lambda: ours.forward_jagged(values, lengths), ours),
        "torch index pack": step(lambda: torch_vectorized_pack(ref, values, lengths), ref),
        "torch pack_sequence": step(lambda: torch_pack_sequence(ref, values, lengths), ref),
    }
    add(rows, "H1 jagged RNN", f"{case}, training step", fns)


# ------------------------------------------------------------------------------- H2: subgraph


def unfused_subgraph(
    indptr: torch.Tensor, indices: torch.Tensor, seeds: torch.Tensor, fanouts: list[int]
) -> object:
    """What a user would write around our one-hop sampler, relabelling with torch.unique."""
    nodes, frontier, src, dst = seeds, seeds, [], []
    for fanout in fanouts:
        offsets, nbrs, _ = alrust.sample_neighbors(indptr, indices, frontier, fanout)
        src.append(nbrs)
        dst.append(frontier.repeat_interleave(offsets.diff()))
        fresh = torch.unique(nbrs)
        frontier = fresh[~torch.isin(fresh, nodes)]
        nodes = torch.cat([nodes, frontier])
    order = nodes.argsort()
    ends = torch.cat([torch.cat(src), torch.cat(dst)])
    return order[torch.searchsorted(nodes[order], ends)]


def pyg_sampler() -> tuple[Callable[..., object] | None, str]:
    """PyG's sampler, checked with one call, and a note for the report."""
    try:
        import pyg_lib
        from pyg_lib.sampler import neighbor_sample

        edges = torch.tensor([0, 1, 2]), torch.tensor([1, 0])
        neighbor_sample(*edges, torch.tensor([0]), [1])
    except ImportError:
        return None, "PyG: `UNVERIFIED`, `pyg_lib` is not installed."
    except Exception as exc:
        return None, f"PyG: `UNVERIFIED`, `pyg_lib` failed: {type(exc).__name__}: {exc}"
    return neighbor_sample, f"PyG: `pyg_lib` {pyg_lib.__version__}, default options."


def bench_subgraph(rows: list[Row]) -> str:
    neighbor_sample, note = pyg_sampler()
    gen = torch.Generator().manual_seed(1)
    for v, n_seeds, fanouts in [(100_000, 512, [10, 10]), (1_000_000, 1024, [15, 10, 5])]:
        degrees = torch.randint(0, 61, (v,), generator=gen)
        indptr = F.pad(degrees.cumsum(0), (1, 0))
        indices = torch.randint(0, v, (int(indptr[-1]),), generator=gen)
        seeds = torch.randperm(v, generator=gen)[:n_seeds]
        g = (indptr, indices, seeds, fanouts)
        fns: dict[str, Fn] = {
            "alrust fused": lambda g=g: alrust.sample_subgraph(*g),  # type: ignore[misc]
            "torch top-k + unique": lambda g=g: torch_subgraph(*g),  # type: ignore[misc]
        }
        if neighbor_sample is not None:
            fns["PyG pyg_lib"] = lambda g=g: neighbor_sample(*g)  # type: ignore[misc]
        case = f"V={v // 1000}k deg~30 seeds={n_seeds} fanouts={fanouts}"
        add(rows, "H2 multi-hop sampling", case, fns)
        if neighbor_sample is not None:
            threads = alrust.get_num_threads()
            alrust.set_num_threads(1)
            fns = {"alrust, 1 thread": fns["alrust fused"], "PyG pyg_lib": fns["PyG pyg_lib"]}
            add(rows, "H2 multi-hop sampling", f"{case}, one alrust thread against PyG", fns)
            alrust.set_num_threads(threads)
        fns = {
            "alrust fused": lambda g=g: alrust.sample_subgraph(*g),  # type: ignore[misc]
            "alrust one-hop + unique": lambda g=g: unfused_subgraph(*g),  # type: ignore[misc]
        }
        add(rows, "H2 multi-hop sampling", f"{case}, gain from fusing", fns)
    return note


# --------------------------------------------------------------------------------- H3: router


def bench_router() -> list[str]:
    """Compare policies on sizes the calibration never measured."""
    refs: dict[str, Callable[[torch.Tensor], torch.Tensor]] = {
        "silu": F.silu,
        "gelu_exact": F.gelu,
        "gelu_tanh": lambda t: F.gelu(t, approximate="tanh"),
        "mish": F.mish,
    }
    gen = torch.Generator().manual_seed(3)
    sizes = (2 ** (6 + 15 * torch.rand(12, generator=gen))).long().tolist()
    cells = []

    def timed(fn: Callable[[torch.Tensor], torch.Tensor], x: torch.Tensor) -> Callable[[], object]:
        if not x.requires_grad:
            return lambda: fn(x)
        g = torch.ones_like(x)
        return lambda: torch.autograd.grad(fn(x), x, g)

    for kind, ref in refs.items():
        for training in (False, True):
            for n in sizes:
                x = torch.randn(n, requires_grad=training)
                ours = timed(lambda t, k=kind: rust_activation(t, k), x)  # type: ignore[misc]
                # Alternating calls, as in calibration and in real programs.
                cells.append((kind, n, training, router._speedup(ours, timed(ref, x), 0.05)))

    def cost(choose: Callable[[str, int, bool], bool]) -> float:
        """Geometric mean of time relative to the faster engine (1.0 is perfect)."""
        # r = PyTorch time / Rust time, so in units of PyTorch's time Rust takes 1 / r.
        ratios = [(1 / r if choose(k, n, g) else 1.0) / min(1 / r, 1.0) for k, n, g, r in cells]
        return math.exp(sum(map(math.log, ratios)) / len(ratios))

    router.reset()
    builtin = cost(router.use_rust_activation)
    table_ = router.calibrate()
    router.save(REPORTS / "router_table.json")
    calibrated = cost(router.use_rust_activation)
    wrong = [
        f"{k} at {n}{', training' if g else ''} ({r:.2f}x)"
        for k, n, g, r in cells
        if router.use_rust_activation(k, n, g) and r < 1.0
    ]
    router.reset()
    steps = sorted({row[0] for row in table_.rnn})
    by_shape: dict[tuple[bool, int, int], list[str]] = {}
    for t, b, h, g, s in table_.rnn:
        chosen = "*" if router.use_rust_rnn(t, b, h, g) else ""
        by_shape.setdefault((g, h, b), []).append(f"{s:.2f}x{chosen}")
    rnn_rows = [["training" if g else "inference", str(h), str(b), *values]
                for (g, h, b), values in sorted(by_shape.items())]  # fmt: skip
    wrong_rnn = [f"T={t} B={b} H={h} {'training' if g else 'inference'}: {s:.2f}x"
                 for t, b, h, g, s in table_.rnn
                 if router.use_rust_rnn(t, b, h, g) and s < GATE]  # fmt: skip
    ok = calibrated <= 1.10 and calibrated <= min(cost(lambda *_: True), cost(lambda *_: False))
    return [
        f"Time relative to always picking the faster engine, {len(cells)} random activation cases:",
        "",
        table(
            ["Policy", "Relative time"],
            [
                ["Always PyTorch", f"{cost(lambda *_: False):.3f}"],
                ["Always Rust", f"{cost(lambda *_: True):.3f}"],
                ["Built-in table", f"{builtin:.3f}"],
                ["Calibrated router", f"{calibrated:.3f}"],
            ],
        ),
        "",
        f"H3 {'`VERIFIED-PASS`' if ok else '`VERIFIED-FAIL`'}: calibrated routing "
        f"{'is' if ok else 'is not'} within 10% of perfect and at least as good as either library.",
        f"Cases routed to Rust although PyTorch was faster: {', '.join(wrong) or 'none'}.",
        "",
        "Dense RNN, Rust speedup over `nn.RNN` in alternating calls, by number of steps `T`. "
        "`*` marks cells that the built-in rule gives to Rust:",
        "",
        table(["Mode", "H", "B", *(f"T={t}" for t in steps)], rnn_rows),
        "",
        "`BELOW GATE`, although that rule gives them to Rust (not a full gate pass): "
        f"{', '.join(wrong_rnn) or 'none'}.",
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--update-benchmarks", action="store_true")
    args = parser.parse_args()
    warnings.filterwarnings("ignore", category=UserWarning)
    REPORTS.mkdir(exist_ok=True)
    cores = torch.get_num_threads()
    set_threads(cores)
    torch.manual_seed(0)

    rows: list[Row] = []
    bench_jagged(rows)
    note = bench_subgraph(rows)
    note += " DGL: not applicable, its last release on PyPI (2.2.1) needs PyTorch 2.3 or older."
    routing = bench_router()
    command = "python python/benchmarks/bench_ideas.py --update-benchmarks"
    header = machine(command, f", {cores} threads each")
    body = "\n".join([header, "", table(COLUMNS, rows), "", note, "", *routing])
    print(body)
    payload = {"header": header, "columns": COLUMNS, "rows": rows, "routing": routing}
    (REPORTS / "ideas.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    if args.update_benchmarks:
        update_section("ideas", body)


if __name__ == "__main__":
    main()
