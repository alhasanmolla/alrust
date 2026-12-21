# SPDX-License-Identifier: MIT OR Apache-2.0
"""Speed gate of batch B1: the layers of alrust.cells against their own PyTorch loop.

Run on the reference machine:
    python python/benchmarks/bench_b1_scan.py --update-benchmarks

The rule was fixed on 2026-12-22 before the first measurement (DECISIONS.md, "Batch B1"):

1. 60 rows per layer: dense T in {16, 128, 512} x B in {1, 8, 64} x H in {64, 256}; packed
   T in {16, 128, 512} x B in {8, 64} x H in {64, 256}, lengths from T/4 to T; inference and
   training.
2. Each row must be at least 1.3x faster than the fastest of the PyTorch loop and, for dense input
   with at most 128 steps, the compiled PyTorch loop.
3. A layer passes only if all 60 rows pass.

The Rust path is always measured directly, because the shipped rule uses it only after this gate
has passed. Only a run on a CPU where PyTorch reports AVX2 counts as the gate. ``--layers``,
``--shapes`` and ``--no-compile`` shorten trial runs; a gate run uses none of them.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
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
from torch.nn.utils.rnn import PackedSequence, pack_padded_sequence

from alrust import router
from alrust.cells import LRU, QRNN, RGLRU, SRU, IndRNN, MinGRU, MinLSTM

LAYERS: dict[str, Callable[[int], nn.Module]] = {
    "MinGRU": lambda h: MinGRU(h, h),
    "MinLSTM": lambda h: MinLSTM(h, h),
    "QRNN": lambda h: QRNN(h, h, window=2),
    "RGLRU": lambda h: RGLRU(h),
    "LRU": lambda h: LRU(h, h),
    "IndRNN": lambda h: IndRNN(h, h),
    "SRU": lambda h: SRU(h, h),
}
DENSE = [(t, b, h) for t in (16, 128, 512) for b in (1, 8, 64) for h in (64, 256)]
PACKED = [(t, b, h) for t in (16, 128, 512) for b in (8, 64) for h in (64, 256)]
COMPILE_MAX_STEPS = 128

_shipped = router.use_rust_scan
ROUTE: dict[str, bool | None] = {"rust": None}  # None: the shipped rule


def _route(kind: str, tokens: int, width: int, dtype: torch.dtype) -> bool:
    forced = ROUTE["rust"]
    return _shipped(kind, tokens, width, dtype) if forced is None else forced


router.use_rust_scan = _route


def lengths(steps: int, batch: int, seed: int) -> list[int]:
    rng = random.Random(seed)
    out = [steps] + [rng.randint(max(1, steps // 4), steps) for _ in range(batch - 1)]
    return sorted(out, reverse=True)


def inputs(packed: bool, steps: int, batch: int, hidden: int) -> torch.Tensor | PackedSequence:
    x = torch.randn(steps, batch, hidden)
    if not packed:
        return x
    return pack_padded_sequence(x, lengths(steps, batch, seed=steps * 1000 + batch * 10 + hidden))


def call(layer: nn.Module, x: Any, training: bool) -> Fn:
    if not training:

        def infer() -> None:
            with torch.no_grad():
                layer(x)

        return infer

    def train() -> None:
        y, h_n = layer(x)
        y = y.data if isinstance(y, PackedSequence) else y
        h = torch.view_as_real(h_n) if h_n.is_complex() else h_n
        (y.sum() + h.sum()).backward()

    return train


def with_route(fn: Fn, rust: bool | None) -> Fn:
    def run() -> object:
        ROUTE["rust"] = rust
        return fn()

    return run


def measure(
    name: str, packed: bool, steps: int, batch: int, hidden: int, compile_ok: bool
) -> list[dict[str, Any]]:
    torch.manual_seed(0)
    layer = LAYERS[name](hidden)
    x = inputs(packed, steps, batch, hidden)
    rows = []
    compiled = None
    if compile_ok and not packed and steps <= COMPILE_MAX_STEPS:
        ROUTE["rust"] = False
        compiled, _ = try_compile(lambda t: layer(t), x)
    for training in (False, True):
        contenders: dict[str, Fn] = {
            "alrust": with_route(call(layer, x, training), True),
            "loop": with_route(call(layer, x, training), False),
        }
        if compiled is not None:
            contenders["compile"] = with_route(call(compiled, x, training), False)  # type: ignore[arg-type]
        ms = time_all(contenders)
        best = min(v for k, v in ms.items() if k != "alrust")
        speedup = best / ms["alrust"]
        rows.append(
            {
                "layer": name,
                "layout": "packed" if packed else "dense",
                "steps": steps,
                "batch": batch,
                "hidden": hidden,
                "mode": "training" if training else "inference",
                "ms": ms,
                "speedup": speedup,
                "pass": speedup >= GATE,
            }
        )
        print(
            f"  {name:7} {rows[-1]['layout']:6} T={steps:3} B={batch:2} H={hidden:3} "
            f"{rows[-1]['mode']:9} {ms['alrust']:.4f} ms, best PyTorch {best:.4f} ms: "
            f"{speedup:.2f}x",
            flush=True,
        )
    return rows


def report(rows: list[dict[str, Any]], header: str) -> str:
    parts = [header, ""]
    summary = []
    for name in dict.fromkeys(r["layer"] for r in rows):
        mine = [r for r in rows if r["layer"] == name]
        passed = sum(r["pass"] for r in mine)
        lo, hi = min(r["speedup"] for r in mine), max(r["speedup"] for r in mine)
        median = sorted(r["speedup"] for r in mine)[len(mine) // 2]
        verdict = (
            "`VERIFIED-PASS`"
            if passed == len(mine) == 60
            else "`NOT ADOPTED`"
            if passed < len(mine)
            else "partial run"
        )
        summary.append(
            [name, f"{passed} of {len(mine)}", f"{lo:.2f}x to {hi:.2f}x", f"{median:.2f}x", verdict]
        )
    parts.append(table(["Layer", "Rows passed", "Speedup", "Median", "Result"], summary))
    for name in dict.fromkeys(r["layer"] for r in rows):
        parts += ["", f"#### {name}", ""]
        body = []
        for r in (r for r in rows if r["layer"] == name):
            ms = r["ms"]
            body.append(
                [
                    f"{r['layout']} T={r['steps']} B={r['batch']} H={r['hidden']}",
                    r["mode"],
                    f"{ms['alrust']:.4f}",
                    f"{ms['loop']:.4f}",
                    f"{ms['compile']:.4f}" if "compile" in ms else "—",
                    f"{r['speedup']:.2f}x",
                    "`PASS`" if r["pass"] else "`BELOW GATE`",
                ]
            )
        parts.append(
            table(
                [
                    "Shape",
                    "Mode",
                    "`alrust` (ms)",
                    "PyTorch loop (ms)",
                    "`torch.compile` (ms)",
                    "Speedup",
                    "Status",
                ],
                body,
            )
        )
    return "\n".join(parts)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--update-benchmarks", action="store_true")
    parser.add_argument("--no-compile", action="store_true")
    parser.add_argument("--layers", default=",".join(LAYERS))
    parser.add_argument(
        "--shapes", type=int, default=0, help="only the first N dense and N packed shapes"
    )
    args = parser.parse_args()
    warnings.filterwarnings("ignore", category=UserWarning)
    REPORTS.mkdir(exist_ok=True)
    cores = torch.get_num_threads()
    set_threads(cores)
    capability = torch.backends.cpu.get_cpu_capability()
    full = capability == "AVX2" and not (
        args.no_compile or args.shapes or args.layers != ",".join(LAYERS)
    )
    dense = DENSE[: args.shapes] if args.shapes else DENSE
    packed = PACKED[: args.shapes] if args.shapes else PACKED
    rows: list[dict[str, Any]] = []
    t0 = time.perf_counter()
    for name in args.layers.split(","):
        print(f"{name}:", flush=True)
        for is_packed, shapes in ((False, dense), (True, packed)):
            for steps, batch, hidden in shapes:
                rows += measure(name, is_packed, steps, batch, hidden, not args.no_compile)
    minutes = (time.perf_counter() - t0) / 60
    kind = "Gate run" if full else "**Information only, not the gate**"
    extra = f", {cores} threads, CPU capability {capability}, {minutes:.0f} minutes"
    header = f"{kind}. " + machine(
        "python python/benchmarks/bench_b1_scan.py " + " ".join(sys.argv[1:]), extra
    )
    text = report(rows, header)
    out = REPORTS / ("b1_scan.json" if full else "b1_scan_trial.json")
    out.write_text(
        json.dumps({"full": full, "capability": capability, "rows": rows}, indent=1),
        encoding="utf-8",
    )
    print(text)
    if args.update_benchmarks:
        update_section("b1-scan" if full else "b1-scan-trial", text)


if __name__ == "__main__":
    main()
