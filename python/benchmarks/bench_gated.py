# SPDX-License-Identifier: MIT OR Apache-2.0
"""Speed gate for AlRustLSTM and AlRustGRU on packed input, as shipped.

Run:
    python python/benchmarks/bench_gated.py --update-benchmarks

The gate, fixed on 2026-12-20 before the first run on the reference machine: every target row must
be at least 1.3x faster than PyTorch's packed route, which is what runs if alrust does not take the
batch. One miss and it is not passed. The targets go through the shipped router, and the script
stops if it would send one to PyTorch.

PyTorch's dense route on a padded batch (plain and with torch.compile) is measured as well. It does
not decide the gate, because it needs different input and, for the LSTM and GRU, returns the state
after the padding; but users who can pad should see it. Information rows do not count either.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import warnings
from collections.abc import Callable
from typing import Any
from unittest import mock

import torch
import torch.nn as nn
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
from torch.nn.utils.rnn import pack_padded_sequence

from alrust import router
from alrust.gru import AlRustGRU
from alrust.lstm import AlRustLSTM

KINDS: dict[str, tuple[Any, Any]] = {"LSTM": (nn.LSTM, AlRustLSTM), "GRU": (nn.GRU, AlRustGRU)}


def spread(count: int, low: int, high: int, seed: int, power: float = 1.0) -> torch.Tensor:
    """``count`` random lengths including ``low`` and ``high``; ``power > 1`` favours short ones."""
    u = torch.rand(count, generator=torch.Generator().manual_seed(seed))
    u[0], u[1] = 0, 1
    return (low + (high - low) * u**power).round().long()


# (name, lengths, input size or None for the hidden size, hidden sizes). None of these lengths was
# used in an earlier gate or while the rule was chosen.
TARGETS: list[tuple[str, torch.Tensor, int | None, tuple[int, ...]]] = [
    ("40 seq, len 44-48", spread(40, 44, 48, 1), None, (32, 64, 128, 256)),
    ("16 seq, len 99-100", spread(16, 99, 100, 2), None, (32, 128, 256)),
    ("56 seq, 55 of 30 and one of 29", torch.tensor([30] * 55 + [29]), None, (64, 128, 256)),
    ("20 seq, len 15-16", spread(20, 15, 16, 3), None, (32, 128, 256)),
    ("96 seq, len 21-23", spread(96, 21, 23, 4), None, (64, 256)),
    ("48 seq, len 25-75", spread(48, 25, 75, 5), None, (32, 64, 128, 256)),
    ("160 seq, len 37-120", spread(160, 37, 120, 6), None, (64, 256)),
    ("36 seq, len 22-70, I=300", spread(36, 22, 70, 7), 300, (100, 200)),
    ("80 seq, len 2-110, mostly short", spread(80, 2, 110, 8, 2.0), None, (64, 128, 256)),
    ("16 seq, one of 150 and 15 of 6", torch.tensor([150] + [6] * 15), None, (32, 256)),
    ("17 seq, one of 16 and 16 of 1", torch.tensor([16] + [1] * 16), None, (32, 256)),
]
# Outside the rule, measured with Rust forced.
OUTSIDE: list[tuple[str, torch.Tensor, int]] = [
    ("4 seq, len 35-45", spread(4, 35, 45, 9), 128),
    ("4 seq, len 35-45", spread(4, 35, 45, 9), 256),
    ("40 seq, len 7-8", spread(40, 7, 8, 10), 128),
    ("40 seq, len 7-8", spread(40, 7, 8, 10), 256),
    ("40 seq, all of 46", torch.full((40,), 46), 128),
]
COLUMNS = ["Shape", "Padding", "Mode", "`alrust` (ms)", "PyTorch packed (ms)"]
COLUMNS += ["PyTorch padded (ms)", "padded + `torch.compile` (ms)"]
COLUMNS += ["Over packed (gate)", "Over padded", "Status"]


def step(model: Callable[..., Any], params: list[nn.Parameter], x: Any) -> None:
    """Forward and backward; gradients are dropped so that every call does the same work."""
    y = model(x)[0]
    (y if isinstance(y, torch.Tensor) else y.data).sum().backward()
    for p in params:
        p.grad = None


def measure(
    kind: str,
    name: str,
    lengths: torch.Tensor,
    n_in: int,
    h: int,
    target: bool = True,
    compiled: bool = True,
    **options: Any,
) -> list[dict[str, Any]]:
    """``options`` go to the constructor of the model."""
    ref_cls, cls = KINDS[kind]
    ref = ref_cls(n_in, h, **options)
    ours = cls.from_torch(ref)
    params = [*ref.parameters(), *ours.parameters()]
    steps, batch, tokens = int(lengths.max()), len(lengths), int(lengths.sum())
    x = torch.randn(steps, batch, n_in)
    packed = pack_padded_sequence(x, lengths, enforce_sorted=False)
    if router.use_rust_gated(steps, batch, tokens, h, torch.float32) is not target:
        raise SystemExit(f"{name}, H={h}: the router does not do what this table says")
    rows = []
    for mode in ("inference", "training"):

        def call(model: Callable[..., Any], data: Any, mode: str = mode) -> Fn:
            if mode == "training":
                return lambda: step(model, params, data)
            return lambda: model(data)

        for model in (ref, ours):
            model.train(mode == "training")
        with torch.set_grad_enabled(mode == "training"):
            padded, _ = try_compile(ref, x) if compiled else (None, "")
            fns = {
                "alrust": call(ours, packed),
                "packed": call(ref, packed),
                "padded": call(ref, x),
            }
            if padded is not None:
                fns["compile"] = call(padded, x)
            forced = mock.patch.object(router, "use_rust_gated", lambda *_: True)
            with contextlib.nullcontext() if target else forced:
                ms = time_all(fns)
        rows.append(result(f"{name}, H={h}", steps * batch / tokens, mode, ms, target))
        print(kind, *cells(rows[-1]), sep=" | ", flush=True)
    return rows


def result(
    shape: str, padding: float, mode: str, ms: dict[str, float], target: bool
) -> dict[str, Any]:
    return {
        "shape": shape,
        "padding": padding,
        "mode": mode,
        "ms": ms,
        "speedup": ms["packed"] / ms["alrust"],
        "over_padded": min(ms[k] for k in ("padded", "compile") if k in ms) / ms["alrust"],
        "target": target,
    }


def packing_included(kind: str) -> dict[str, Any]:
    ref_cls, cls = KINDS[kind]
    ref = ref_cls(128, 128)
    ours = cls.from_torch(ref)
    lengths = spread(48, 25, 75, 5)
    x = torch.randn(75, 48, 128)
    with torch.no_grad():
        ms = time_all(
            {
                "alrust": lambda: ours(pack_padded_sequence(x, lengths, enforce_sorted=False)),
                "packed": lambda: ref(pack_padded_sequence(x, lengths, enforce_sorted=False)),
                "padded": lambda: ref(x),
            }
        )
    shape = "48 seq, len 25-75, H=128, packing included"
    return result(shape, 75 * 48 / int(lengths.sum()), "inference", ms, False)


def cells(row: dict[str, Any]) -> list[str]:
    ms = row["ms"]
    status = "`PASS`" if row["speedup"] >= GATE else "`BELOW GATE`"
    return [
        row["shape"],
        f"{row['padding']:.3f}x",
        row["mode"],
        f"{ms['alrust']:.4f}",
        f"{ms['packed']:.4f}",
        f"{ms['padded']:.4f}",
        f"{ms['compile']:.4f}" if "compile" in ms else "—",
        f"{row['speedup']:.2f}x",
        f"{row['over_padded']:.2f}x",
        status if row["target"] else "information",
    ]


def verdict(rows: list[dict[str, Any]]) -> list[str]:
    targets = [r for r in rows if r["target"]]
    missed = [r for r in targets if r["speedup"] < GATE]
    dense = [r["over_padded"] for r in targets]
    lines = [
        f"{'`GATE NOT PASSED`' if missed else '`GATE PASSED`'}: {len(targets) - len(missed)} of "
        f"{len(targets)} target rows reached 1.3x over PyTorch's packed route."
    ]
    lines += [f"- {r['shape']}, {r['mode']}: {r['speedup']:.2f}x" for r in missed]
    lines += [
        "",
        f"Against padded PyTorch, not part of the gate: {sum(v >= GATE for v in dense)} of "
        f"{len(dense)} rows reached 1.3x, and in {sum(v < 1 for v in dense)} padding was faster "
        f"than alrust. Range {min(dense):.2f}x to {max(dense):.2f}x.",
    ]
    return lines


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--update-benchmarks", action="store_true")
    args = parser.parse_args()
    warnings.filterwarnings("ignore", category=UserWarning)
    REPORTS.mkdir(exist_ok=True)
    cores = torch.get_num_threads()
    set_threads(cores)
    torch.manual_seed(0)

    command = "python python/benchmarks/bench_gated.py --update-benchmarks"
    results = {}
    for kind in KINDS:
        rows = []
        for name, lengths, n_in, sizes in TARGETS:
            for h in sizes:
                rows += measure(kind, name, lengths, n_in or h, h)
        for name, lengths, h in OUTSIDE:
            rows += measure(kind, f"outside the rule: {name}", lengths, h, h, target=False)
        rows.append(packing_included(kind))
        lines = verdict(rows)
        header = machine(command, f", {cores} threads each, median ms per call")
        body = "\n".join([header, "", table(COLUMNS, [cells(r) for r in rows]), "", *lines])
        print(kind, "\n".join(lines), flush=True)
        results[kind] = {"header": header, "rows": rows, "passed": lines[0].startswith("`GATE P")}
        if args.update_benchmarks:
            update_section(f"{kind.lower()}-packed", body)
    (REPORTS / "gated.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
