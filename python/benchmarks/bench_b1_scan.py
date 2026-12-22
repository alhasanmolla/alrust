# SPDX-License-Identifier: MIT OR Apache-2.0
"""Speed gate of batch B1: the layers of alrust.cells against their own PyTorch loop.

Run on the reference machine:
    python python/benchmarks/bench_b1_scan.py --update-benchmarks

The rows were fixed on 2026-12-22 before the first measurement (DECISIONS.md, "Batch B1"); the
tiers were added the same day, after a server trial and before the gate run ("Batch B1, tiered
gate"):

1. 60 rows per layer: dense T in {16, 128, 512} x B in {1, 8, 64} x H in {64, 256}; packed
   T in {16, 128, 512} x B in {8, 64} x H in {64, 256}, lengths from T/4 to T; inference and
   training.
2. Each contender is timed in 50 runs. The baseline is the fastest of the PyTorch loop and, for
   dense input with at most 128 steps, the compiled loop, taken separately for p50 and p95.
3. Each row gets a tier from s = min(p50 speedup, p95 speedup), if the win is significant
   (one-sided bootstrap, 5th percentile of both speedups above 1.00): HERO s >= 1.30,
   ADOPT 1.15 <= s < 1.30, CANDIDATE_LOW_MARGIN 1.02 <= s < 1.15, otherwise DELEGATE. A layer whose
   gradcheck or parity check fails has every row DELEGATE.
4. The original rule (1.30x on p50 in all 60 rows) is reported beside the tiers.

The Rust path is always measured directly, because the shipped rule uses it only after this gate
has passed. Only a run on a CPU where PyTorch reports AVX2 counts as the gate. ``--layers``,
``--shapes`` and ``--no-compile`` shorten trial runs; a gate run uses none of them.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
import warnings
from collections.abc import Callable
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from _common import (
    GATE,
    REPORTS,
    SPIN_S,
    Fn,
    machine,
    set_threads,
    table,
    try_compile,
    update_section,
)
from torch.nn.utils.rnn import PackedSequence, pack_padded_sequence

from alrust import router
from alrust.cells import LRU, QRNN, RGLRU, SRU, IndRNN, MinGRU, MinLSTM

LAYERS: dict[str, Callable[..., nn.Module]] = {
    "MinGRU": lambda h, **k: MinGRU(h, h, **k),
    "MinLSTM": lambda h, **k: MinLSTM(h, h, **k),
    "QRNN": lambda h, **k: QRNN(h, h, window=2, **k),
    "RGLRU": lambda h, **k: RGLRU(h, **k),
    "LRU": lambda h, **k: LRU(h, h, **k),
    "IndRNN": lambda h, **k: IndRNN(h, h, **k),
    "SRU": lambda h, **k: SRU(h, h, **k),
}
DENSE = [(t, b, h) for t in (16, 128, 512) for b in (1, 8, 64) for h in (64, 256)]
PACKED = [(t, b, h) for t in (16, 128, 512) for b in (8, 64) for h in (64, 256)]
COMPILE_MAX_STEPS = 128

# The tiered gate (DECISIONS.md, "Batch B1, tiered gate"). Fixed before the gate run.
RUNS = 50  # timed runs per contender and row
ROUNDS = 5  # the runs are split into rounds so that drift hits every contender
RUN_MIN_S = 0.002  # one run repeats the call until it lasts at least this long
BOOTSTRAP = 2000  # resamples for the one-sided test
HERO, ADOPT, LOW = 1.30, 1.15, 1.02
TIERS = ("HERO", "ADOPT", "CANDIDATE_LOW_MARGIN", "DELEGATE")
COMPILED = {"tried": 0, "ok": 0}  # whether the torch.compile baseline really ran

_shipped = router.use_rust_scan
ROUTE: dict[str, bool | None] = {"rust": None}  # None: the shipped rule


def _route(
    kind: str,
    tokens: int,
    width: int,
    dtype: torch.dtype,
    steps: tuple[int, int] | torch.Tensor | None = None,
    training: bool | None = None,
) -> bool:
    forced = ROUTE["rust"]
    return _shipped(kind, tokens, width, dtype, steps, training) if forced is None else forced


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


def time_runs(fns: dict[str, Fn]) -> dict[str, list[float]]:
    """``RUNS`` timings (ms per call) for each contender; the first contender is ours.

    The runs are interleaved in ``ROUNDS`` rounds. Before each of our rounds we wait until
    PyTorch's workers have gone to sleep, as ``time_all`` does.
    """
    inner: dict[str, int] = {}
    for name, fn in fns.items():
        for _ in range(5):
            fn()
        t0 = time.perf_counter()
        fn()
        once = max(time.perf_counter() - t0, 1e-7)
        inner[name] = max(1, math.ceil(RUN_MIN_S / once))
    samples: dict[str, list[float]] = {name: [] for name in fns}
    ours = next(iter(fns))
    for _ in range(ROUNDS):
        for name, fn in fns.items():
            if name == ours:
                time.sleep(SPIN_S)
            fn()
            for _ in range(RUNS // ROUNDS):
                t0 = time.perf_counter()
                for _ in range(inner[name]):
                    fn()
                samples[name].append((time.perf_counter() - t0) * 1e3 / inner[name])
    return samples


def speedups(samples: dict[str, list[float]], seed: int) -> dict[str, float]:
    """p50 and p95 speedups over the fastest baseline, and their one-sided 95 % lower bounds."""
    ours = np.asarray(samples["alrust"])
    others = [np.asarray(v) for k, v in samples.items() if k != "alrust"]
    out: dict[str, float] = {}
    rng = np.random.default_rng(seed)
    for q in (50, 95):
        out[f"p{q}x"] = min(float(np.percentile(o, q)) for o in others) / float(
            np.percentile(ours, q)
        )
        mine = np.percentile(rng.choice(ours, (BOOTSTRAP, ours.size)), q, axis=1)
        best = np.min(
            [np.percentile(rng.choice(o, (BOOTSTRAP, o.size)), q, axis=1) for o in others], axis=0
        )
        out[f"p{q}x_low"] = float(np.percentile(best / mine, 5))
    return out


def tier(stats: dict[str, float], checks_ok: bool) -> str:
    """The row's tier under the tiered gate."""
    s = min(stats["p50x"], stats["p95x"])
    significant = stats["p50x_low"] > 1.0 and stats["p95x_low"] > 1.0
    if not checks_ok or not significant or s < LOW:
        return "DELEGATE"
    return "HERO" if s >= HERO else "ADOPT" if s >= ADOPT else "CANDIDATE_LOW_MARGIN"


def checks(name: str) -> tuple[bool, str]:
    """gradcheck in float64 through Rust, and Rust against the PyTorch loop in float32."""
    notes = []
    ok = True
    for packed in (False, True):
        torch.manual_seed(1)
        layer = LAYERS[name](3, dtype=torch.float64)
        x = torch.randn(5, 3, 3, dtype=torch.float64)
        params = list(layer.parameters())

        def fn(
            data: torch.Tensor, *p: torch.Tensor, layer: nn.Module = layer, packed: bool = packed
        ) -> torch.Tensor:
            arg: Any = pack_padded_sequence(data, [5, 4, 2]) if packed else data
            y = torch.func.functional_call(
                layer, dict(zip(dict(layer.named_parameters()), p, strict=True)), (arg,)
            )[0]
            out: torch.Tensor = y.data if isinstance(y, PackedSequence) else y
            return torch.view_as_real(out) if out.is_complex() else out

        ROUTE["rust"] = True
        try:
            passed = torch.autograd.gradcheck(
                fn, (x.requires_grad_(), *params), raise_exception=False
            )
        finally:
            ROUTE["rust"] = None
        ok &= bool(passed)
        notes.append(f"gradcheck {'packed' if packed else 'dense'} {'ok' if passed else 'FAILED'}")
    torch.manual_seed(2)
    layer = LAYERS[name](16)
    x = torch.randn(12, 4, 16, requires_grad=True)
    results: list[list[torch.Tensor]] = []
    for rust in (True, False):
        ROUTE["rust"] = rust
        x.grad = None
        layer.zero_grad()
        y, h_n = layer(x)
        h = torch.view_as_real(h_n) if h_n.is_complex() else h_n
        (y.sum() + h.sum()).backward()
        assert x.grad is not None
        results.append([y.detach(), x.grad.clone()] + [p.grad.clone() for p in layer.parameters()])
    ROUTE["rust"] = None
    worst = max(
        float((a - b).abs().max() / (b.abs().max() + 1e-12)) for a, b in zip(*results, strict=True)
    )
    same = worst <= 1e-4
    ok &= same
    notes.append(f"parity {worst:.1e} {'ok' if same else 'FAILED'}")
    return ok, ", ".join(notes)


def measure(
    name: str, packed: bool, steps: int, batch: int, hidden: int, compile_ok: bool, checks_ok: bool
) -> list[dict[str, Any]]:
    torch.manual_seed(0)
    layer = LAYERS[name](hidden)
    x = inputs(packed, steps, batch, hidden)
    rows = []
    compiled = None
    if compile_ok and not packed and steps <= COMPILE_MAX_STEPS:
        ROUTE["rust"] = False
        compiled, _ = try_compile(lambda t: layer(t), x)
        COMPILED["tried"] += 1
        COMPILED["ok"] += compiled is not None
    for training in (False, True):
        contenders: dict[str, Fn] = {
            "alrust": with_route(call(layer, x, training), True),
            "loop": with_route(call(layer, x, training), False),
        }
        if compiled is not None:
            contenders["compile"] = with_route(call(compiled, x, training), False)  # type: ignore[arg-type]
        samples = time_runs(contenders)
        seed = steps * 100_000 + batch * 1000 + hidden * 2 + int(training) + int(packed) * 7
        stats = speedups(samples, seed)
        p50 = {k: float(np.percentile(v, 50)) for k, v in samples.items()}
        p95 = {k: float(np.percentile(v, 95)) for k, v in samples.items()}
        rows.append(
            {
                "layer": name,
                "layout": "packed" if packed else "dense",
                "steps": steps,
                "batch": batch,
                "hidden": hidden,
                "mode": "training" if training else "inference",
                "ms": p50,
                "p95_ms": p95,
                "samples_ms": samples,
                **stats,
                "speedup": stats["p50x"],
                "pass": stats["p50x"] >= GATE,
                "tier": tier(stats, checks_ok),
            }
        )
        r = rows[-1]
        print(
            f"  {name:7} {r['layout']:6} T={steps:3} B={batch:2} H={hidden:3} {r['mode']:9} "
            f"p50 {stats['p50x']:.2f}x p95 {stats['p95x']:.2f}x {r['tier']}",
            flush=True,
        )
    return rows


def short(r: dict[str, Any]) -> str:
    return f"{r['layout']} T={r['steps']} B={r['batch']} H={r['hidden']}"


def layer_summary(rows: list[dict[str, Any]], name: str) -> dict[str, Any]:
    mine = [r for r in rows if r["layer"] == name]
    s = sorted(min(r["p50x"], r["p95x"]) for r in mine)
    passed = sum(r["pass"] for r in mine)
    original = (
        "VERIFIED-PASS"
        if passed == len(mine) == 60
        else "NOT ADOPTED"
        if passed < len(mine)
        else "partial run"
    )
    return {
        "rows": len(mine),
        **{t: sum(r["tier"] == t for r in mine) for t in TIERS},
        "min": s[0],
        "median": s[len(s) // 2],
        "max": s[-1],
        "original": f"{passed}/{len(mine)} {original}",
    }


def report(rows: list[dict[str, Any]], header: str, checked: dict[str, str]) -> str:
    parts = [
        header,
        "",
        "s = min(p50 speedup, p95 speedup) over the fastest PyTorch baseline, 50 runs each. "
        "Tiers: HERO s >= 1.30, ADOPT 1.15 to 1.29, CANDIDATE_LOW_MARGIN 1.02 to 1.14 (all three "
        "need a significant win), DELEGATE otherwise. Original rule: 1.30x on p50 in all 60 rows.",
        "",
    ]
    summary = []
    for name in dict.fromkeys(r["layer"] for r in rows):
        m = layer_summary(rows, name)
        summary.append(
            [
                name,
                checked[name],
                *(str(m[t]) for t in TIERS),
                f"{m['min']:.2f}x to {m['max']:.2f}x",
                f"{m['median']:.2f}x",
                m["original"],
            ]
        )
    parts.append(
        table(
            [
                "Layer",
                "Checks",
                "HERO",
                "ADOPT",
                "LOW_MARGIN",
                "DELEGATE",
                "s",
                "Median s",
                "Original rule",
            ],
            summary,
        )
    )
    for name in dict.fromkeys(r["layer"] for r in rows):
        parts += ["", f"#### {name}", ""]
        body = []
        for r in (r for r in rows if r["layer"] == name):
            ms, p95 = r["ms"], r["p95_ms"]
            body.append(
                [
                    short(r),
                    r["mode"],
                    f"{ms['alrust']:.4f} / {p95['alrust']:.4f}",
                    f"{ms['loop']:.4f} / {p95['loop']:.4f}",
                    f"{ms['compile']:.4f} / {p95['compile']:.4f}" if "compile" in ms else "—",
                    f"{r['p50x']:.2f}x (>= {r['p50x_low']:.2f})",
                    f"{r['p95x']:.2f}x (>= {r['p95x_low']:.2f})",
                    f"`{r['tier']}`",
                ]
            )
        parts.append(
            table(
                [
                    "Shape",
                    "Mode",
                    "`alrust` p50 / p95 (ms)",
                    "PyTorch loop p50 / p95 (ms)",
                    "`torch.compile` p50 / p95 (ms)",
                    "p50 speedup (95 % bound)",
                    "p95 speedup (95 % bound)",
                    "Tier",
                ],
                body,
            )
        )
    return "\n".join(parts)


def paste_summary(rows: list[dict[str, Any]], head: list[str], checked: dict[str, str]) -> str:
    """The short text the user pastes back: fixed layout, version 1."""
    lines = ["ALRUST B1 GATE SUMMARY v1", *head, ""]
    lines.append(
        "layer    | checks | HERO | ADOPT | LOW | DELEGATE | s min | s median | original rule"
    )
    for name in dict.fromkeys(r["layer"] for r in rows):
        m = layer_summary(rows, name)
        ok = "ok" if "FAILED" not in checked[name] else "FAILED"
        lines.append(
            f"{name:8} | {ok:6} | {m['HERO']:4} | {m['ADOPT']:5} | {m['CANDIDATE_LOW_MARGIN']:3} | "
            f"{m['DELEGATE']:8} | {m['min']:5.2f} | {m['median']:8.2f} | {m['original']}"
        )
    for mode in ("training", "inference"):
        mine = [r for r in rows if r["mode"] == mode]
        counts = " ".join(f"{t}={sum(r['tier'] == t for r in mine)}" for t in TIERS)
        lines.append(f"{mode}: {len(mine)} rows, {counts}")
    lines += ["", "rows below ADOPT (layer layout T B H mode p50x p95x p50_low p95_low tier):"]
    below = [r for r in rows if r["tier"] in ("CANDIDATE_LOW_MARGIN", "DELEGATE")]
    for r in below[:150]:
        lines.append(
            f"{r['layer']} {r['layout']} {r['steps']} {r['batch']} {r['hidden']} {r['mode']} "
            f"{r['p50x']:.2f} {r['p95x']:.2f} {r['p50x_low']:.2f} {r['p95x_low']:.2f} {r['tier']}"
        )
    if len(below) > 150:
        lines.append(f"... {len(below) - 150} more rows in reports/b1_scan.json")
    if not below:
        lines.append("none")
    lines.append("END")
    return "\n".join(lines)


def compile_line(skipped: bool) -> str:
    """What the summary says about the ``torch.compile`` baseline: what happened, not the flag."""
    if skipped:
        return "compile baseline: no (--no-compile)"
    tried, ok = COMPILED["tried"], COMPILED["ok"]
    if tried and ok == tried:
        return f"compile baseline: yes ({ok} of {tried} shapes compiled)"
    return (
        f"compile baseline: FAILED for {tried - ok} of {tried} shapes; those dense rows with "
        f"at most {COMPILE_MAX_STEPS} steps were compared with the loop only "
        "(reports/torch_compile_error.txt)"
    )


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
    checked: dict[str, str] = {}
    t0 = time.perf_counter()
    for name in args.layers.split(","):
        ok, notes = checks(name)
        checked[name] = notes
        print(f"{name}: {notes}", flush=True)
        for is_packed, shapes in ((False, dense), (True, packed)):
            for steps, batch, hidden in shapes:
                rows += measure(name, is_packed, steps, batch, hidden, not args.no_compile, ok)
    minutes = (time.perf_counter() - t0) / 60
    kind = "Gate run" if full else "**Information only, not the gate**"
    command = "python python/benchmarks/bench_b1_scan.py " + " ".join(sys.argv[1:])
    extra = f", {cores} threads, CPU capability {capability}, {minutes:.0f} minutes"
    text = report(rows, f"{kind}. " + machine(command, extra), checked)
    stem = "b1_scan" if full else "b1_scan_trial"
    (REPORTS / f"{stem}.json").write_text(
        json.dumps(
            {
                "full": full,
                "capability": capability,
                "checks": checked,
                "compiled": COMPILED,
                "rows": rows,
            }
        ),
        encoding="utf-8",
    )
    head = [
        f"gate run: {'yes' if full else 'NO (information only)'}",
        machine(command, extra).replace("**", ""),
        compile_line(args.no_compile),
        *(f"checks {k}: {v}" for k, v in checked.items()),
    ]
    summary = paste_summary(rows, head, checked)
    (REPORTS / f"{stem}_summary.txt").write_text(summary + "\n", encoding="utf-8")
    print(text)
    print()
    print(summary)
    print(
        f"\nPaste back everything from 'ALRUST B1 GATE SUMMARY v1' to 'END' "
        f"(also in reports/{stem}_summary.txt)."
    )
    if args.update_benchmarks:
        update_section("b1-scan" if full else "b1-scan-trial", text)


if __name__ == "__main__":
    main()
