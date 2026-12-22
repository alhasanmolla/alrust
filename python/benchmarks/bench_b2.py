# SPDX-License-Identifier: MIT OR Apache-2.0
"""Batch B2 speed gate: gated linear units and sparsemax, Rust against PyTorch.

    python python/benchmarks/bench_b2.py [--update-benchmarks] [--no-compile] [--ops ...]
                                          [--shapes N]

The rule was written down before the first measurement (DECISIONS.md, "Batch B2"):

1. Operations: GLU, SwiGLU, GeGLU (exact GELU), ReGLU, Sparsemax and RMSNorm (with a weight),
   ``float32``.
2. Rows: rows in {1, 16, 256, 4096} x (output) width in {256, 1024, 4096} for the gated linear
   units and RMSNorm; rows in {1, 64, 1024, 8192} x width in {16, 128, 1024} for Sparsemax;
   inference (``torch.no_grad``) and training (forward and backward, the RMSNorm weight a
   learnable parameter). 24 rows per operation, 144 in all.
3. Baseline: the faster of PyTorch eager (``F.glu``, ``a * act(b)``, the sort-based sparsemax,
   ``F.rms_norm``) and ``torch.compile`` of it, for every row. A row whose compile failed is
   ``INCOMPLETE``: it is not a pass, whatever its speed.
4. Tiered gate, as for B1: 50 runs per contender, s = min(p50 speedup, p95 speedup), one-sided
   bootstrap significance, then HERO / ADOPT / CANDIDATE_LOW_MARGIN / DELEGATE. A failed gradcheck
   or Rust-against-PyTorch check makes every row of that operation DELEGATE.

Writes ``reports/b2_gate.json`` and ``reports/b2_gate_summary.txt`` (``b2_trial*`` unless this is
a full gate run: AVX2, compile allowed, all operations and shapes).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from collections.abc import Callable
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from _common import REPORTS, Fn, machine, set_threads, table, try_compile, update_section
from _tiered import TIERS, speedups, tier, time_runs

from alrust import glu as alrust_glu
from alrust import router
from alrust.rms_norm import rms_norm
from alrust.sparsemax import sparsemax, sparsemax_torch

GLU_ROWS, GLU_WIDTHS = (1, 16, 256, 4096), (256, 1024, 4096)
SPX_ROWS, SPX_WIDTHS = (1, 64, 1024, 8192), (16, 128, 1024)

ROUTE: dict[str, bool | None] = {"rust": None}  # None: the shipped rule
_shipped = router.use_rust_b2


def _route(kind: str, rows: int, width: int, dtype: torch.dtype, training: bool) -> bool:
    forced = ROUTE["rust"]
    return _shipped(kind, rows, width, dtype, training) if forced is None else forced


router.use_rust_b2 = _route


def _torch_gated(kind: str) -> Callable[[torch.Tensor], torch.Tensor]:
    if kind == "glu":
        return lambda x: F.glu(x, -1)
    acts: dict[str, Callable[[torch.Tensor], torch.Tensor]] = {
        "swiglu": F.silu,
        "geglu": F.gelu,
        "reglu": F.relu,
    }
    act = acts[kind]

    def fn(x: torch.Tensor) -> torch.Tensor:
        a, b = x.chunk(2, -1)
        return a * act(b)

    return fn


# name: (router kind, maker of (x, *parameters), PyTorch version, alrust version, shapes).
# Both versions take (x, *parameters); parameters get gradients in training rows.
Op = tuple[
    str,
    Callable[[int, int], tuple[torch.Tensor, ...]],
    Callable[..., torch.Tensor],
    Callable[..., torch.Tensor],
    list[tuple[int, int]],
]
GLU_SHAPES = [(r, w) for r in GLU_ROWS for w in GLU_WIDTHS]
SPX_SHAPES = [(r, w) for r in SPX_ROWS for w in SPX_WIDTHS]


def _gated_op(kind: str) -> Op:
    return (
        kind,
        lambda r, w: (torch.randn(r, 2 * w),),
        _torch_gated(kind),
        lambda x, k=kind: alrust_glu.gated(k, x),
        GLU_SHAPES,
    )


OPS: dict[str, Op] = {
    "GLU": _gated_op("glu"),
    "SwiGLU": _gated_op("swiglu"),
    "GeGLU": _gated_op("geglu"),
    "ReGLU": _gated_op("reglu"),
    "Sparsemax": (
        "sparsemax",
        lambda r, w: (torch.randn(r, w) * 2,),
        sparsemax_torch,
        sparsemax,
        SPX_SHAPES,
    ),
    "RMSNorm": (
        "rms_norm",
        lambda r, w: (torch.randn(r, w), torch.rand(w) + 0.5),
        lambda x, g: F.rms_norm(x, (x.shape[-1],), g),
        lambda x, g: rms_norm(x, x.shape[-1], g),
        GLU_SHAPES,
    ),
}


def with_route(fn: Fn, rust: bool | None) -> Fn:
    def run() -> object:
        ROUTE["rust"] = rust
        return fn()

    return run


def call(fn: Callable[..., torch.Tensor], args: tuple[torch.Tensor, ...], training: bool) -> Fn:
    if not training:

        def infer() -> None:
            with torch.no_grad():
                fn(*args)

        return infer
    leaves = tuple(a.detach().requires_grad_() for a in args)

    def train() -> None:
        y = fn(*leaves)
        torch.autograd.backward(y, torch.ones_like(y))
        for leaf in leaves:
            leaf.grad = None

    return train


def checks(name: str) -> tuple[bool, str]:
    """gradcheck in float64 through Rust, and Rust against PyTorch in float32."""
    _, make, ref, ours, _ = OPS[name]
    torch.manual_seed(1)
    args64 = [a.double() for a in make(4, 6)]
    args64[0] = torch.where(args64[0].abs() < 1e-2, args64[0] + 0.05, args64[0])  # ReLU's kink
    args64 = [a.requires_grad_() for a in args64]
    ROUTE["rust"] = True
    try:
        passed = bool(torch.autograd.gradcheck(ours, tuple(args64), raise_exception=False))
        args = [a.requires_grad_() for a in make(37, 40)]
        y = ours(*args)
        g = torch.randn_like(y)
        grads = torch.autograd.grad(y, args, g)
    finally:
        ROUTE["rust"] = None
    args2 = [a.detach().clone().requires_grad_() for a in args]
    y2 = ref(*args2)
    grads2 = torch.autograd.grad(y2, args2, g)
    pairs = [(y, y2), *zip(grads, grads2, strict=True)]
    worst = max(float((a - b).abs().max() / (b.abs().max() + 1e-12)) for a, b in pairs)
    same = worst <= 1e-4
    note = (
        f"gradcheck {'ok' if passed else 'FAILED'}, parity {worst:.1e} {'ok' if same else 'FAILED'}"
    )
    return passed and same, note


def measure(
    name: str,
    rows: int,
    width: int,
    compile_ok: bool,
    checks_ok: bool,
    compiled_log: dict[str, int],
) -> list[dict[str, Any]]:
    _, make, ref, ours, _ = OPS[name]
    torch.manual_seed(0)
    args = make(rows, width)
    compiled = None
    if compile_ok:
        compiled, _ = try_compile(ref, *args)
        compiled_log["tried"] += 1
        compiled_log["ok"] += compiled is not None
    out = []
    for training in (False, True):
        contenders: dict[str, Fn] = {
            "alrust": with_route(call(ours, args, training), True),
            "pytorch": call(ref, args, training),
        }
        if compiled is not None:
            contenders["compile"] = call(compiled, args, training)
        samples = time_runs(contenders)
        seed = rows * 100_003 + width * 7 + int(training) + sum(map(ord, name))
        stats = speedups(samples, seed)
        p50 = {k: float(np.percentile(v, 50)) for k, v in samples.items()}
        p95 = {k: float(np.percentile(v, 95)) for k, v in samples.items()}
        row = {
            "op": name,
            "rows": rows,
            "width": width,
            "mode": "training" if training else "inference",
            "ms": p50,
            "p95_ms": p95,
            "samples_ms": samples,
            **stats,
            "tier": tier(
                stats, checks_ok, baseline_complete=compiled is not None or not compile_ok
            ),
        }
        out.append(row)
        print(
            f"  {name:9} rows={rows:5} width={width:5} {row['mode']:9} "
            f"p50 {stats['p50x']:.2f}x p95 {stats['p95x']:.2f}x {row['tier']}",
            flush=True,
        )
    return out


def counts(rows: list[dict[str, Any]]) -> dict[str, int]:
    return {t: sum(r["tier"] == t for r in rows) for t in TIERS}


def report(rows: list[dict[str, Any]], header: str, checked: dict[str, str]) -> str:
    parts = [
        header,
        "",
        "s = min(p50 speedup, p95 speedup) over the faster of PyTorch eager and `torch.compile`, "
        "50 runs each. Tiers as in DECISIONS.md; `INCOMPLETE`: the `torch.compile` baseline did "
        "not run.",
        "",
    ]
    body = []
    for name in dict.fromkeys(r["op"] for r in rows):
        mine = [r for r in rows if r["op"] == name]
        c = counts(mine)
        s = sorted(min(r["p50x"], r["p95x"]) for r in mine)
        body.append(
            [name, checked[name], *(str(c[t]) for t in TIERS), f"{s[0]:.2f}x to {s[-1]:.2f}x"]
        )
    parts.append(table(["Operation", "Checks", *TIERS, "s"], body))
    for name in dict.fromkeys(r["op"] for r in rows):
        parts += ["", f"#### {name}", ""]
        lines = []
        for r in (r for r in rows if r["op"] == name):
            ms, p95 = r["ms"], r["p95_ms"]
            lines.append(
                [
                    f"{r['rows']} x {r['width']}",
                    r["mode"],
                    f"{ms['alrust']:.4f} / {p95['alrust']:.4f}",
                    f"{ms['pytorch']:.4f} / {p95['pytorch']:.4f}",
                    f"{ms['compile']:.4f} / {p95['compile']:.4f}" if "compile" in ms else "—",
                    f"{r['p50x']:.2f}x (>= {r['p50x_low']:.2f})",
                    f"{r['p95x']:.2f}x (>= {r['p95x_low']:.2f})",
                    f"`{r['tier']}`",
                ]
            )
        parts.append(
            table(
                [
                    "Rows x width",
                    "Mode",
                    "`alrust` p50 / p95 (ms)",
                    "PyTorch p50 / p95 (ms)",
                    "`torch.compile` p50 / p95 (ms)",
                    "p50 speedup (95 % bound)",
                    "p95 speedup (95 % bound)",
                    "Tier",
                ],
                lines,
            )
        )
    return "\n".join(parts)


def summary(rows: list[dict[str, Any]], head: list[str], checked: dict[str, str]) -> str:
    """The short text to paste back: fixed layout, version 1."""
    lines = ["ALRUST B2 GATE SUMMARY v1", *head, ""]
    lines.append("op        | checks | HERO | ADOPT | LOW | DELEGATE | INCOMPLETE | s min")
    for name in dict.fromkeys(r["op"] for r in rows):
        mine = [r for r in rows if r["op"] == name]
        c = counts(mine)
        s = min(min(r["p50x"], r["p95x"]) for r in mine)
        ok = "ok" if "FAILED" not in checked[name] else "FAILED"
        lines.append(
            f"{name:9} | {ok:6} | {c['HERO']:4} | {c['ADOPT']:5} | {c['CANDIDATE_LOW_MARGIN']:3} | "
            f"{c['DELEGATE']:8} | {c['INCOMPLETE']:10} | {s:5.2f}"
        )
    for mode in ("training", "inference"):
        mine = [r for r in rows if r["mode"] == mode]
        lines.append(
            f"{mode}: {len(mine)} rows, " + " ".join(f"{t}={v}" for t, v in counts(mine).items())
        )
    lines += ["", "rows below ADOPT (op rows width mode p50x p95x p50_low p95_low tier):"]
    below = [r for r in rows if r["tier"] not in ("HERO", "ADOPT")]
    for r in below[:150]:
        lines.append(
            f"{r['op']} {r['rows']} {r['width']} {r['mode']} {r['p50x']:.2f} {r['p95x']:.2f} "
            f"{r['p50x_low']:.2f} {r['p95x_low']:.2f} {r['tier']}"
        )
    if len(below) > 150:
        lines.append(f"... {len(below) - 150} more rows in the JSON file")
    if not below:
        lines.append("none")
    lines.append("END")
    return "\n".join(lines)


def compile_line(skipped: bool, log: dict[str, int]) -> str:
    if skipped:
        return "compile baseline: no (--no-compile)"
    if log["tried"] and log["ok"] == log["tried"]:
        return f"compile baseline: yes ({log['ok']} of {log['tried']} shapes compiled)"
    return (
        f"compile baseline: FAILED for {log['tried'] - log['ok']} of {log['tried']} shapes; "
        "those rows are INCOMPLETE (reports/torch_compile_error.txt)"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--update-benchmarks", action="store_true")
    parser.add_argument("--no-compile", action="store_true")
    parser.add_argument("--ops", default=",".join(OPS))
    parser.add_argument("--shapes", type=int, default=0, help="only the first N shapes per op")
    args = parser.parse_args()
    warnings.filterwarnings("ignore", category=UserWarning)
    REPORTS.mkdir(exist_ok=True)
    threads = torch.get_num_threads()
    set_threads(threads)
    capability = torch.backends.cpu.get_cpu_capability()
    full = capability == "AVX2" and not (
        args.no_compile or args.shapes or args.ops != ",".join(OPS)
    )
    rows: list[dict[str, Any]] = []
    checked: dict[str, str] = {}
    log = {"tried": 0, "ok": 0}
    t0 = time.perf_counter()
    for name in args.ops.split(","):
        ok, note = checks(name)
        checked[name] = note
        print(f"{name}: {note}", flush=True)
        shapes = OPS[name][4][: args.shapes] if args.shapes else OPS[name][4]
        for r, w in shapes:
            rows += measure(name, r, w, not args.no_compile, ok, log)
    minutes = (time.perf_counter() - t0) / 60
    kind = "Gate run" if full else "**Information only, not the gate**"
    command = "python python/benchmarks/bench_b2.py " + " ".join(sys.argv[1:])
    extra = f", {threads} threads, CPU capability {capability}, {minutes:.0f} minutes"
    text = report(rows, f"{kind}. " + machine(command, extra), checked)
    stem = "b2_gate" if full else "b2_trial"
    (REPORTS / f"{stem}.json").write_text(
        json.dumps(
            {
                "full": full,
                "capability": capability,
                "checks": checked,
                "compiled": log,
                "rows": rows,
            }
        ),
        encoding="utf-8",
    )
    head = [
        f"gate run: {'yes' if full else 'NO (information only)'}",
        machine(command, extra).replace("**", ""),
        compile_line(args.no_compile, log),
        *(f"checks {k}: {v}" for k, v in checked.items()),
    ]
    text_summary = summary(rows, head, checked)
    (REPORTS / f"{stem}_summary.txt").write_text(text_summary + "\n", encoding="utf-8")
    print(text)
    print()
    print(text_summary)
    print(
        "\nPaste back everything from 'ALRUST B2 GATE SUMMARY v1' to 'END' "
        f"(also in reports/{stem}_summary.txt)."
    )
    if args.update_benchmarks:
        update_section("b2-gate" if full else "b2-trial", text)


if __name__ == "__main__":
    main()
