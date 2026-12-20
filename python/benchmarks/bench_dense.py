# SPDX-License-Identifier: MIT OR Apache-2.0
"""Speed gate for AlRustLSTM on dense input: inference on 1 to 4 sequences.

Run:
    python python/benchmarks/bench_dense.py --update-benchmarks

Second version of the gate, fixed on 2026-12-20 before its first run on the reference machine. The
first one was missed by 3 of 36 rows, all with a hidden size of 384 or 512. The router now stops at
256, and smaller calls are split over threads. Because that limit was chosen after seeing data, all
shapes are new.

1. Every target row must be at least 1.3x faster than the fastest of PyTorch's ``nn.LSTM`` and the
   same with ``torch.compile``, through the shipped router.
2. Right after a parallel PyTorch op, whose worker threads may still be busy-waiting on the cores,
   alrust must not be slower than PyTorch.

One miss and the gate is not passed. Rows outside the rule are measured with Rust forced.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
import warnings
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

from alrust import router
from alrust.lstm import AlRustLSTM

# (sequences, steps, input size or None for the hidden size, hidden sizes, model options).
# No combination of sequences, steps and hidden size was measured on the reference machine before.
BOTH = {"bidirectional": True}
TARGETS: list[tuple[int, int, int | None, tuple[int, ...], dict[str, Any]]] = [
    (1, 2, None, (128, 256), {}),
    (1, 10, None, (64, 96, 128, 192, 256), {}),
    (1, 30, None, (80, 128, 256), {}),
    (1, 200, None, (64, 128, 256), {}),
    (2, 1, None, (256,), {}),
    (2, 14, None, (64, 128, 224), {}),
    (2, 60, None, (128, 256), {}),
    (3, 8, None, (128, 256), {}),
    (3, 100, None, (64, 192, 256), {}),
    (4, 3, None, (128, 256), {}),
    (4, 25, None, (64, 128, 256), {}),
    (4, 120, None, (96, 256), {}),
    (1, 50, 40, (128,), {}),
    (2, 33, 512, (256,), {}),
    (1, 18, None, (64, 256), {"num_layers": 2, **BOTH}),
    (3, 22, None, (128,), {"num_layers": 3}),
    (4, 16, None, (256,), BOTH),
]
AFTER_OP = [(1, 10, 128), (1, 30, 256), (2, 14, 128), (4, 25, 256)]
OUTSIDE = [(6, 25, 128), (6, 25, 256), (1, 30, 384)]
# Smallest speedup that each kind of row needs
NEEDED = {"target": GATE, "after op": 1.0}
COLUMNS = ["Shape", "`alrust` (ms)", "`nn.LSTM` (ms)", "`torch.compile` (ms)", "Speedup", "Status"]


def label(batch: int, steps: int, n_in: int, h: int, options: dict[str, Any]) -> str:
    text = f"B={batch} T={steps} H={h}" + (f" I={n_in}" if n_in != h else "")
    if options.get("num_layers"):
        text += f", {options['num_layers']} layers"
    return text + (", both directions" if options.get("bidirectional") else "")


def measure(
    batch: int, steps: int, n_in: int, h: int, options: dict[str, Any], target: bool = True
) -> dict[str, Any]:
    ref = nn.LSTM(n_in, h, **options).eval()
    ours = AlRustLSTM.from_torch(ref).eval()
    if router.use_rust_dense_lstm(steps, batch, h, torch.float32) is not target:
        raise SystemExit(f"B={batch} T={steps} H={h}: the router does not do what this table says")
    x = torch.randn(steps, batch, n_in)
    fns: dict[str, Fn] = {"alrust": lambda: ours(x), "eager": lambda: ref(x)}
    compiled, _ = try_compile(ref, x)
    if compiled is not None:
        fns["compile"] = lambda: compiled(x)
    with mock.patch.object(router, "use_rust_dense_lstm", lambda *_: True):
        ms = time_all(fns)
    best = min(v for k, v in ms.items() if k != "alrust")
    status = "target" if target else "outside the rule"
    name = label(batch, steps, n_in, h, options)
    return {"shape": name, "ms": ms, "speedup": best / ms["alrust"], "status": status}


def after_torch_op(batch: int, steps: int, h: int) -> dict[str, Any]:
    """The time of the LSTM alone, when a parallel PyTorch op has just finished."""
    ref = nn.LSTM(h, h).eval()
    models = {"alrust": AlRustLSTM.from_torch(ref).eval(), "eager": ref}
    x, big = torch.randn(steps, batch, h), torch.randn(400_000)
    ms = {}
    for name, model in models.items():
        times = []
        for _ in range(300):
            torch.exp(big)
            start = time.perf_counter()
            model(x)
            times.append((time.perf_counter() - start) * 1e3)
        ms[name] = statistics.median(times[50:])
    shape = f"{label(batch, steps, h, h, {})}, right after a PyTorch op"
    speedup = ms["eager"] / ms["alrust"]
    return {"shape": shape, "ms": ms, "speedup": speedup, "status": "after op"}


def cells(row: dict[str, Any]) -> list[str]:
    ms, status = row["ms"], row["status"]
    if status in NEEDED:
        status = "`PASS`" if row["speedup"] >= NEEDED[status] else "`BELOW GATE`"
        status += f" (needs {NEEDED[row['status']]:.1f}x)"
    compiled = f"{ms['compile']:.4f}" if "compile" in ms else "—"
    times = [f"{ms['alrust']:.4f}", f"{ms['eager']:.4f}", compiled]
    return [row["shape"], *times, f"{row['speedup']:.2f}x", status]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--update-benchmarks", action="store_true")
    args = parser.parse_args()
    warnings.filterwarnings("ignore", category=UserWarning)
    REPORTS.mkdir(exist_ok=True)
    cores = torch.get_num_threads()
    set_threads(cores)
    torch.manual_seed(0)

    rows = []
    with torch.no_grad():
        for batch, steps, n_in, sizes, options in TARGETS:
            rows += [measure(batch, steps, n_in or h, h, options) for h in sizes]
        rows += [measure(*shape[:2], shape[2], shape[2], {}, target=False) for shape in OUTSIDE]
        rows += [after_torch_op(*shape) for shape in AFTER_OP]
    targets = [r for r in rows if r["status"] in NEEDED]
    missed = [r for r in targets if r["speedup"] < NEEDED[r["status"]]]
    lines = [
        f"{'`GATE NOT PASSED`' if missed else '`GATE PASSED`'}: {len(targets) - len(missed)} of "
        f"{len(targets)} rows reached what they need."
    ]
    lines += [f"- {r['shape']}: {r['speedup']:.2f}x" for r in missed]
    command = "python python/benchmarks/bench_dense.py --update-benchmarks"
    header = machine(command, f", {cores} threads each, inference, median ms per call")
    body = table(COLUMNS, [cells(r) for r in rows])
    print(body, "\n".join(lines), sep="\n\n")
    payload = {"header": header, "rows": rows, "passed": not missed}
    (REPORTS / "dense.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    if args.update_benchmarks:
        update_section("lstm-dense", "\n".join([header, "", body, "", *lines]))


if __name__ == "__main__":
    main()
