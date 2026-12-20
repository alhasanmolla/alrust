# SPDX-License-Identifier: MIT OR Apache-2.0
"""First LSTM gate of Phase 2, kept to repeat it: all shapes, with Rust forced everywhere.

It was not passed. ``bench_gated.py`` is the gate for what is shipped.

Run:
    python python/benchmarks/bench_phase2_lstm.py --update-benchmarks

The rule, fixed before the first measurement: the targets are variable-length input and small
batches, hidden sizes 64 to 256, inference and training. The gate is passed only if EVERY target
row is at least 1.3x faster than the fastest PyTorch variant that ran. Large dense batches are
measured for information and do not count.
"""

from __future__ import annotations

import argparse
import json
import warnings
from collections.abc import Callable
from typing import Any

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
from alrust.lstm import AlRustLSTM

COLUMNS = ["Group", "Shape", "Mode", "`alrust` (ms)", "PyTorch eager (ms)"]
COLUMNS += ["`torch.compile` (ms)", "Speedup", "Status"]


def train(model: Callable[..., Any], params: list[nn.Parameter], x: Any) -> None:
    """Forward and backward; gradients are dropped so that every call does the same work."""
    y = model(x)[0]
    (y if isinstance(y, torch.Tensor) else y.data).sum().backward()
    for p in params:
        p.grad = None


def measure(group: str, shape: str, hidden: int, x: Any, padded: Any) -> list[dict[str, Any]]:
    ref = nn.LSTM(hidden, hidden)
    ours = AlRustLSTM.from_torch(ref)
    rows = []
    for mode in ("inference", "training"):
        def call(model: Callable[..., Any], data: Any = x, mode: str = mode) -> Fn:
            params = list(ours.parameters()) + list(ref.parameters())
            if mode == "training":
                return lambda: train(model, params, data)
            return lambda: model(data)

        with torch.set_grad_enabled(mode == "training"):
            compiled, note = try_compile(ref, x)
            fns = {"alrust": call(ours), "eager": call(ref)}
            if padded is not None:
                fns["padded"] = call(ref, padded)
            if compiled is not None:
                fns["compile"] = call(compiled)
            ms = time_all(fns)
        eager = min(ms["eager"], ms.get("padded", ms["eager"]))
        route = "packed" if eager == ms["eager"] else "padded"
        speedup = min(eager, ms.get("compile", eager)) / ms["alrust"]
        row: dict[str, Any] = {"group": group, "shape": shape, "mode": mode, "ms": ms}
        row |= {"speedup": speedup, "note": note, "route": route if padded is not None else ""}
        rows.append(row)
        print(f"{group:16s} {shape:34s} {mode:10s} {speedup:6.2f}x  {ms}", flush=True)
    return rows


def cells(row: dict[str, Any]) -> list[str]:
    ms, info = row["ms"], row["group"] == "large dense"
    eager = min(ms["eager"], ms.get("padded", ms["eager"]))
    status = "`PASS`" if row["speedup"] >= GATE else "`BELOW GATE`"
    return [
        row["group"],
        row["shape"],
        row["mode"],
        f"{ms['alrust']:.4f}",
        f"{eager:.4f}" + (f" ({row['route']})" if row["route"] else ""),
        f"{ms['compile']:.4f}" if "compile" in ms else "did not run",
        f"{row['speedup']:.2f}x",
        status + (" (information only)" if info else ""),
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--update-benchmarks", action="store_true")
    args = parser.parse_args()
    warnings.filterwarnings("ignore", category=UserWarning)
    REPORTS.mkdir(exist_ok=True)
    vars(router)["use_rust_gated"] = lambda *_: True
    cores = torch.get_num_threads()
    set_threads(cores)
    torch.manual_seed(0)

    rows: list[dict[str, Any]] = []
    even = torch.randint(10, 65, (32,))
    skewed = torch.tensor([128] + [8] * 15)
    short = torch.randint(1, 21, (256,))
    for name, lengths, sizes in (
        ("32 sequences, len 10-64", even, (64, 128, 256)),
        ("16 sequences, len 8 and one 128", skewed, (64, 128)),
        ("256 sequences, len 1-20", short, (64,)),
    ):
        for h in sizes:
            x = torch.randn(int(lengths.max()), len(lengths), h)
            packed = pack_padded_sequence(x, lengths, enforce_sorted=False)
            rows += measure("variable length", f"{name}, H={h}", h, packed, x)
    for batch, steps in ((1, 1), (1, 32), (4, 32)):
        for h in (64, 128, 256):
            x = torch.randn(steps, batch, h)
            rows += measure("small batch", f"B={batch} T={steps} H={h}", h, x, None)
    for batch, steps, h in ((32, 64, 128), (64, 64, 256)):
        x = torch.randn(steps, batch, h)
        rows += measure("large dense", f"B={batch} T={steps} H={h}", h, x, None)

    targets = [r for r in rows if r["group"] != "large dense"]
    missed = [r for r in targets if r["speedup"] < GATE]
    verdict = "`GATE PASSED`" if not missed else "`GATE NOT PASSED`"
    lines = [f"{verdict}: {len(targets) - len(missed)} of {len(targets)} target rows reached 1.3x."]
    lines += [f"- {r['shape']}, {r['mode']}: {r['speedup']:.2f}x" for r in missed]
    command = "python python/benchmarks/bench_phase2_lstm.py --update-benchmarks"
    header = machine(command, f", {cores} threads each, median ms per call")
    body = "\n".join([header, "", table(COLUMNS, [cells(r) for r in rows]), "", *lines])
    print("\n".join(lines))
    payload = {"header": header, "rows": rows, "passed": not missed}
    (REPORTS / "phase2_lstm.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    if args.update_benchmarks:
        update_section("phase2-lstm", body)


if __name__ == "__main__":
    main()
