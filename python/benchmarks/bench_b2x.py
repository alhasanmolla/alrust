# SPDX-License-Identifier: MIT OR Apache-2.0
"""B2 backfill speed gate: the rest of section 2.13, Rust against PyTorch.

    python python/benchmarks/bench_b2x.py [--update-benchmarks] [--no-compile] [--ops A,B]
                                           [--shapes N]

The rule was written down before the first measurement (DECISIONS.md, "B2 backfill, gate"):

1. Items: every operation of ``OPS`` below (the B2 backfill), ``float32``.
2. Shapes: rows in {1, 256, 4096} x width in {256, 4096} (each item's input as in
   ``probe_b2_backfill.py``); inference (``torch.no_grad``) and training (forward and backward).
   12 rows per item.
3. Baseline: the faster of PyTorch's operation in eager mode and ``torch.compile`` of it, for every
   row. A row whose compile failed is ``INCOMPLETE``: it is not a pass, whatever its speed.
4. Tiered gate, as for B1 and B2: 50 runs per contender, s = min(p50 speedup, p95 speedup), one-
   sided bootstrap significance, then HERO / ADOPT / CANDIDATE_LOW_MARGIN / DELEGATE. A failed
   gradcheck or Rust-against-PyTorch check makes every row of that item DELEGATE.

Writes ``reports/b2x_gate.json`` and ``reports/b2x_gate_summary.txt`` (``b2x_trial*`` unless this
is a full gate run: AVX2, compile allowed, all items and shapes).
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
import probe_b2_backfill as probe
import torch
from _common import REPORTS, Fn, machine, set_threads, table, try_compile, update_section
from _tiered import TIERS, speedups, tier, time_runs

from alrust import activation as A
from alrust import loss as L
from alrust import norm as N
from alrust import router

ROUTE: dict[str, bool | None] = {"rust": None}  # None: the shipped rule
_shipped = router.use_rust_b2


def _route(kind: str, rows: int, width: int, dtype: torch.dtype, training: bool) -> bool:
    forced = ROUTE["rust"]
    return _shipped(kind, rows, width, dtype, training) if forced is None else forced


router.use_rust_b2 = _route

SHAPES = [(r, w) for r in probe.ROWS for w in probe.WIDTHS]

# alrust's function for each probe item, with the same arguments as the probe's PyTorch operation.
OURS: dict[str, Callable[..., torch.Tensor]] = {
    "ReLU": A.relu,
    "LeakyReLU": A.leaky_relu,
    "PReLU": A.prelu,
    "ELU": A.elu,
    "SELU": A.selu,
    "CELU": A.celu,
    "Hardswish": A.hardswish,
    "Hardsigmoid": A.hardsigmoid,
    "Softplus": A.softplus,
    "Softsign": A.softsign,
    "Tanh": A.tanh,
    "Sigmoid": A.sigmoid,
    "LogSigmoid": A.logsigmoid,
    "Softmax": lambda x: A.softmax(x, -1),
    "LogSoftmax": lambda x: A.log_softmax(x, -1),
    "Gumbel-Softmax": lambda x, g: A.gumbel_softmax(x, 1.0, False, -1, g),
    "LayerNorm": lambda x, g, b: N.layer_norm(x, (x.shape[-1],), g, b),
    "BatchNorm": lambda x, g, b: N.batch_norm(x, None, None, g, b, True),
    "GroupNorm": lambda x, g, b: N.group_norm(x, 8, g, b),
    "InstanceNorm": lambda x: N.instance_norm(x),
    "WeightNorm": lambda v, g: N.weight_norm_weight(v, g, 0),
    "SpectralNorm": lambda w, v: N.spectral_norm_weight(w, w.new_zeros(w.shape[0]), v.clone()),
    "LocalResponseNorm": lambda x: N.local_response_norm(x, 5),
    "Dropout": lambda x: N.dropout(x, 0.1, True),
    "DropPath": lambda x: N.drop_path(x, 0.1, True),
    "Stochastic Depth": lambda x: N.stochastic_depth(x, 0.1, "batch"),
    "CrossEntropy": L.cross_entropy,
    "NLL": L.nll_loss,
    "KL": lambda x, t: L.kl_div(x, t, "batchmean"),
    "BCE": L.binary_cross_entropy,
    "BCEWithLogits": L.binary_cross_entropy_with_logits,
    "MSE": L.mse_loss,
    "L1": L.l1_loss,
    "SmoothL1/Huber": L.smooth_l1_loss,
    "Focal": L.focal_loss,
    "SigmoidFocal": lambda x, y: L.sigmoid_focal_loss(x, y, reduction="mean"),
    "Dice/IoU/Tversky": lambda p, t: L.tversky_loss(p, t, 0.5, 0.5, 1.0),
    "InfoNCE": L.info_nce_loss,
    "Triplet": L.triplet_margin_loss,
    "Margin": L.margin_ranking_loss,
    "CosineEmbedding": L.cosine_embedding_loss,
    "CTC": L.ctc_loss,
    "Quantile/Pinball": lambda p, y: L.quantile_loss(p, y, 0.9),
    "Hinge": L.hinge_embedding_loss,
    "MultiMargin": L.multi_margin_loss,
    "MultiLabelSoftMargin": L.multilabel_soft_margin_loss,
    "PoissonNLL": L.poisson_nll_loss,
    "GaussianNLL": L.gaussian_nll_loss,
    "VICReg": L.vicreg_loss,
    "Barlow Twins": L.barlow_twins_loss,
    "DINO": lambda s, t, c: L.dino_loss(s, t, c),
}
OPS = {k: v for k, v in OURS.items() if k in probe.OPS}
RANDOM = {
    "Dropout",
    "DropPath",
    "Stochastic Depth",
}  # masks differ by design: checked statistically


def with_route(fn: Fn, rust: bool | None) -> Fn:
    def run() -> object:
        ROUTE["rust"] = rust
        return fn()

    return run


def call(fn: Callable[..., torch.Tensor], args: tuple[Any, ...], training: bool) -> Fn:
    if not training:

        def infer() -> None:
            with torch.no_grad():
                fn(*args)

        return infer
    leaves = tuple(a.detach().requires_grad_() if a.is_floating_point() else a for a in args)

    def train() -> None:
        y = fn(*leaves)
        torch.autograd.backward(y, None if y.dim() == 0 else torch.ones_like(y))
        for leaf in leaves:
            leaf.grad = None

    return train


def checks(name: str) -> tuple[bool, str]:
    """gradcheck in float64 through Rust (deterministic items), Rust against PyTorch in float32."""
    make, ref = probe.OPS[name][0], probe.OPS[name][1]
    ours = OPS[name]
    torch.manual_seed(1)
    if name in RANDOM:
        x = torch.randn(4096, 64, requires_grad=True)
        ROUTE["rust"] = True
        try:
            y = ours(x)
            (g,) = torch.autograd.grad(y.sum(), x)
        finally:
            ROUTE["rust"] = None
        kept = y != 0
        frac = float(kept.float().mean())
        exact = bool(torch.allclose(y[kept], x.detach()[kept] / 0.9))
        grad_ok = bool(torch.allclose(g, kept.float() / 0.9))
        # stochastic depth in "batch" mode keeps or drops the whole batch at once
        frac_ok = name == "Stochastic Depth" or abs(frac - 0.9) < 0.02
        ok = exact and grad_ok and frac_ok
        return ok, f"keep fraction {frac:.3f}, values and gradient {'ok' if ok else 'FAILED'}"
    # Gradients with respect to the first input (the one every item differentiates); the other
    # inputs (targets, weights, labels) stay constant, so that no step leaves their valid range.
    small = make(4, 64) if name not in ("CTC",) else make(2, 128)
    args64 = [a.double().detach() if a.is_floating_point() else a for a in small]
    args64[0] = args64[0].requires_grad_()
    floats = [args64[0]]
    passed = True
    ROUTE["rust"] = True
    try:
        # SpectralNorm: u and v carry no gradient (as in PyTorch), so finite differences, which
        # move them, cannot agree; parity with PyTorch's form is the check.
        if name not in (
            "SpectralNorm",
            "ReLU",
            "LeakyReLU",
            "PReLU",
            "Hardswish",
            "Hardsigmoid",
            "L1",
            "SmoothL1/Huber",
            "Quantile/Pinball",
            "Margin",
            "Hinge",
            "MultiMargin",
            "Triplet",
        ):

            def f(t: torch.Tensor) -> torch.Tensor:
                # CTC's gradient (PyTorch's and alrust's) is the one through log_softmax
                return ours(t.log_softmax(-1) if name == "CTC" else t, *args64[1:])

            passed = bool(torch.autograd.gradcheck(f, tuple(floats), raise_exception=False))
        args = list(make(37, 256))
        args[0] = args[0].detach().requires_grad_()
        y = ours(*args)
        g = torch.randn_like(y)
        grads = torch.autograd.grad(y, [args[0]], g)
    finally:
        ROUTE["rust"] = None
    args2 = list(args)
    args2[0] = args[0].detach().clone().requires_grad_()
    y2 = ref(*args2)
    grads2 = torch.autograd.grad(y2, [args2[0]], g)
    pairs = [(y, y2), (grads[0], grads2[0])]
    worst = max(float((a - b).abs().max() / (b.abs().max() + 1e-12)) for a, b in pairs)
    same = worst <= 1e-4
    note = (
        f"gradcheck {'ok' if passed else 'FAILED'}, parity {worst:.1e} {'ok' if same else 'FAILED'}"
    )
    return passed and same, note


def measure(
    name: str, rows: int, width: int, compile_ok: bool, checks_ok: bool, log: dict[str, int]
) -> list[dict[str, Any]]:
    make, ref = probe.OPS[name][0], probe.OPS[name][1]
    ours = OPS[name]
    torch.manual_seed(0)
    args = make(rows, width)
    compiled = None
    if compile_ok:
        compiled, _ = try_compile(ref, *args)
        log["tried"] += 1
        log["ok"] += compiled is not None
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
        row = {
            "op": name,
            "rows": rows,
            "width": width,
            "mode": "training" if training else "inference",
            "ms": {k: float(np.percentile(v, 50)) for k, v in samples.items()},
            "p95_ms": {k: float(np.percentile(v, 95)) for k, v in samples.items()},
            "samples_ms": samples,
            **stats,
            "tier": tier(
                stats, checks_ok, baseline_complete=compiled is not None or not compile_ok
            ),
        }
        out.append(row)
        print(
            f"  {name:20} {rows:5}x{width:<5} {row['mode']:9} p50 {stats['p50x']:.2f}x "
            f"p95 {stats['p95x']:.2f}x {row['tier']}",
            flush=True,
        )
    return out


def counts(rows: list[dict[str, Any]]) -> dict[str, int]:
    return {t: sum(r["tier"] == t for r in rows) for t in TIERS}


def report(rows: list[dict[str, Any]], header: str, checked: dict[str, str]) -> str:
    body = []
    for name in dict.fromkeys(r["op"] for r in rows):
        mine = [r for r in rows if r["op"] == name]
        c = counts(mine)
        s = sorted(min(r["p50x"], r["p95x"]) for r in mine)
        body.append(
            [name, checked[name], *(str(c[t]) for t in TIERS), f"{s[0]:.2f}x to {s[-1]:.2f}x"]
        )
    return "\n".join(
        [
            header,
            "",
            "s = min(p50 speedup, p95 speedup) over the faster of PyTorch eager and "
            "`torch.compile`, "
            "50 runs each. Tiers as in DECISIONS.md; per-row numbers in the JSON file.",
            "",
            table(["Item", "Checks", *TIERS, "s"], body),
        ]
    )


def summary(rows: list[dict[str, Any]], head: list[str], checked: dict[str, str]) -> str:
    lines = ["ALRUST B2X GATE SUMMARY v1", *head, ""]
    lines.append(
        "item                 | checks | HERO | ADOPT | LOW | DELEGATE | INCOMPLETE | s min"
    )
    for name in dict.fromkeys(r["op"] for r in rows):
        mine = [r for r in rows if r["op"] == name]
        c = counts(mine)
        s = min(min(r["p50x"], r["p95x"]) for r in mine)
        ok = "ok" if "FAILED" not in checked[name] else "FAILED"
        lines.append(
            f"{name:20} | {ok:6} | {c['HERO']:4} | {c['ADOPT']:5} | "
            f"{c['CANDIDATE_LOW_MARGIN']:3} | {c['DELEGATE']:8} | {c['INCOMPLETE']:10} | {s:5.2f}"
        )
    for mode in ("training", "inference"):
        mine = [r for r in rows if r["mode"] == mode]
        lines.append(
            f"{mode}: {len(mine)} rows, " + " ".join(f"{t}={v}" for t, v in counts(mine).items())
        )
    lines.append("END")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--update-benchmarks", action="store_true")
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--ops", default=",".join(OPS))
    ap.add_argument("--shapes", type=int, default=0, help="only the first N shapes per item")
    a = ap.parse_args()
    warnings.filterwarnings("ignore", category=UserWarning)
    REPORTS.mkdir(exist_ok=True)
    threads = torch.get_num_threads()
    set_threads(threads)
    capability = torch.backends.cpu.get_cpu_capability()
    full = capability == "AVX2" and not (a.no_compile or a.shapes or a.ops != ",".join(OPS))
    rows: list[dict[str, Any]] = []
    checked: dict[str, str] = {}
    log = {"tried": 0, "ok": 0}
    t0 = time.perf_counter()
    for name in a.ops.split(","):
        ok, note = checks(name)
        checked[name] = note
        print(f"{name}: {note}", flush=True)
        for r, w in SHAPES[: a.shapes] if a.shapes else SHAPES:
            rows += measure(name, r, w, not a.no_compile, ok, log)
    minutes = (time.perf_counter() - t0) / 60
    kind = "Gate run" if full else "**Information only, not the gate**"
    command = "python python/benchmarks/bench_b2x.py " + " ".join(sys.argv[1:])
    extra = f", {threads} threads, CPU capability {capability}, {minutes:.0f} minutes"
    text = report(rows, f"{kind}. " + machine(command, extra), checked)
    stem = "b2x_gate" if full else "b2x_trial"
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
    if a.no_compile:
        compiled = "compile baseline: no (--no-compile)"
    elif log["tried"] and log["ok"] == log["tried"]:
        compiled = f"compile baseline: yes ({log['ok']} of {log['tried']} shapes compiled)"
    else:
        compiled = (
            f"compile baseline: FAILED for {log['tried'] - log['ok']} of {log['tried']} shapes; "
            "those rows are INCOMPLETE (reports/torch_compile_error.txt)"
        )
    head = [
        f"gate run: {'yes' if full else 'NO (information only)'}",
        machine(command, extra).replace("**", ""),
        compiled,
        *(f"checks {k}: {v}" for k, v in checked.items()),
    ]
    text_summary = summary(rows, head, checked)
    (REPORTS / f"{stem}_summary.txt").write_text(text_summary + "\n", encoding="utf-8")
    print(text)
    print()
    print(text_summary)
    print(
        "\nPaste back everything from 'ALRUST B2X GATE SUMMARY v1' to 'END' "
        f"(also in reports/{stem}_summary.txt)."
    )
    if a.update_benchmarks:
        update_section("b2x-gate" if full else "b2x-trial", text)


if __name__ == "__main__":
    main()
