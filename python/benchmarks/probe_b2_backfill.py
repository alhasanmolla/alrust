# SPDX-License-Identifier: MIT OR Apache-2.0
"""Batch B2 backfill: headroom of every section 2.13 item that B2 did not build.

    python python/benchmarks/probe_b2_backfill.py [--no-compile] [--ops A,B] [--update-benchmarks]

Same method as ``probe_b2_headroom.py``: the best PyTorch time (eager, and ``torch.compile`` where
it works) against a floor that no kernel called from Python can beat. The floor is the larger of
alrust's call cost and the memory traffic, plus, for the losses built on matrix products
(InfoNCE, VICReg, Barlow Twins), the time of those products in PyTorch, which no element-wise
kernel can avoid.

The build rule of DECISIONS.md ("B2 backfill, build rule") was fixed before this probe first ran:
a Rust kernel is built for an item whose headroom is at least 1.30 on at least two of its six
shapes in one mode. Items whose headroom stays below 1.15 on every shape in both modes are
``DELEGATE`` by proof: no kernel can be 1.15x faster than PyTorch there. Results go to
``reports/b2_backfill.json`` and, with ``--update-benchmarks``, to BENCHMARKS.md.
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from collections.abc import Callable
from typing import Any

import torch
import torch.nn.functional as F
from _common import REPORTS, machine, set_threads, table, time_all, try_compile, update_section
from probe_b2_headroom import Traffic, memory_floor, overheads, runner

ROWS = (1, 256, 4096)
WIDTHS = (256, 4096)
BUILD, ADOPT = 1.30, 1.15

ELEM: Traffic = (1.0, 1.0, 1.0, 2.0)  # out = f(x); dx from x and g
ROW: Traffic = (1.0, 1.0, 1.0, 2.0)
LOSS1: Traffic = (0.0, 1.0, 1.0, 1.0)  # scalar loss of x (and integer targets)
LOSS2: Traffic = (0.0, 2.0, 1.0, 2.0)  # scalar loss of x and a dense target
LOSS3: Traffic = (0.0, 3.0, 2.0, 3.0)
DROP: Traffic = (2.0, 1.0, 1.0, 2.0)  # output and mask


def _x(r: int, w: int) -> torch.Tensor:
    return torch.randn(r, w)


def _p(r: int, w: int) -> torch.Tensor:
    return torch.rand(r, w) * 0.98 + 0.01


def _ints(r: int, w: int) -> torch.Tensor:
    return torch.randint(0, w, (r,))


def _sign(n: int) -> torch.Tensor:
    return torch.randint(0, 2, (n,)).float() * 2 - 1


def _spectral(w: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """One training step of PyTorch's spectral-norm parametrization (u from v, then v from u,
    without gradient, as PyTorch does)."""
    with torch.no_grad():
        u = F.normalize(w @ v, dim=0)
        v2 = F.normalize(w.T @ u, dim=0)
    return w / torch.dot(u, w @ v2)


def _gumbel(x: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
    return F.softmax(x + noise, -1)


def _tversky(p: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    tp = (p * t).sum(1)
    fp = (p * (1 - t)).sum(1)
    fn = ((1 - p) * t).sum(1)
    return (1 - (tp + 1) / (tp + 0.5 * fp + 0.5 * fn + 1)).mean()


def _focal(x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    logp = F.log_softmax(x, -1).gather(-1, t.unsqueeze(-1)).squeeze(-1)
    return (-((1 - logp.exp()) ** 2) * logp).mean()


def _sigmoid_focal(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    p = torch.sigmoid(x)
    ce = F.binary_cross_entropy_with_logits(x, y, reduction="none")
    p_t = p * y + (1 - p) * (1 - y)
    return ((0.25 * y + 0.75 * (1 - y)) * ce * (1 - p_t) ** 2).mean()


def _quantile(p: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    d = y - p
    return torch.maximum(0.9 * d, -0.1 * d).mean()


def _info_nce(q: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    q, k = F.normalize(q, dim=1), F.normalize(k, dim=1)
    return F.cross_entropy(q @ k.T / 0.1, torch.arange(q.shape[0], device=q.device))


def _offdiag(m: torch.Tensor) -> torch.Tensor:
    n = m.shape[0]
    return m.flatten()[:-1].view(n - 1, n + 1)[:, 1:].flatten()


def _vicreg(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    n, d = a.shape
    inv = F.mse_loss(a, b)
    a, b = a - a.mean(0), b - b.mean(0)
    sa, sb = torch.sqrt(a.var(0) + 1e-4), torch.sqrt(b.var(0) + 1e-4)
    var = F.relu(1 - sa).mean() / 2 + F.relu(1 - sb).mean() / 2
    cov = (
        _offdiag(a.T @ a / (n - 1)).pow(2).sum() / d + _offdiag(b.T @ b / (n - 1)).pow(2).sum() / d
    )
    return 25 * inv + 25 * var + cov


def _barlow(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    n = a.shape[0]

    def bn(z: torch.Tensor) -> torch.Tensor:
        return (z - z.mean(0)) / torch.sqrt(z.var(0, unbiased=False) + 1e-5)

    c = bn(a).T @ bn(b) / n
    return (torch.diagonal(c) - 1).pow(2).sum() + 0.0051 * _offdiag(c).pow(2).sum()


def _dino(s: torch.Tensor, t: torch.Tensor, center: torch.Tensor) -> torch.Tensor:
    tp = F.softmax((t.detach() - center) / 0.04, -1)
    lp = F.log_softmax(s / 0.1, -1)
    return (-(tp[0] * lp[1]).sum(-1).mean() - (tp[1] * lp[0]).sum(-1).mean()) / 2


def _ctc_args(r: int, w: int) -> tuple[Any, ...]:
    t_len, c = max(w // 16, 8), 32
    lp = torch.randn(t_len, r, c).log_softmax(-1)
    s = t_len // 4
    return (lp, torch.randint(1, c, (r, s)), torch.full((r,), t_len), torch.full((r,), s))


def _two(r: int, w: int) -> tuple[torch.Tensor, ...]:
    return (_x(max(r, 2), w), _x(max(r, 2), w))


# (make args, operation, traffic, matrix products the floor must include or None)
Gemm = Callable[..., tuple[list[Callable[[], object]], list[Callable[[], object]]]]
Op = tuple[Callable[[int, int], tuple[Any, ...]], Callable[..., torch.Tensor], Traffic, Gemm | None]


def _gemm_info_nce(q: torch.Tensor, k: torch.Tensor) -> Any:
    g = torch.randn(q.shape[0], k.shape[0], device=q.device)
    return [lambda: q @ k.T], [lambda: g @ k, lambda: g.T @ q]


def _gemm_cov(a: torch.Tensor, b: torch.Tensor) -> Any:
    g = torch.randn(a.shape[1], a.shape[1], device=a.device)
    return [lambda: a.T @ a, lambda: b.T @ b], [lambda: a @ g, lambda: b @ g]


def _gemm_cross(a: torch.Tensor, b: torch.Tensor) -> Any:
    g = torch.randn(a.shape[1], a.shape[1], device=a.device)
    return [lambda: a.T @ b], [lambda: b @ g.T, lambda: a @ g]


OPS: dict[str, Op] = {
    # activations
    "ReLU": (lambda r, w: (_x(r, w),), F.relu, ELEM, None),
    "LeakyReLU": (lambda r, w: (_x(r, w),), F.leaky_relu, ELEM, None),
    "PReLU": (lambda r, w: (_x(r, w), torch.full((w,), 0.25)), F.prelu, ELEM, None),
    "ELU": (lambda r, w: (_x(r, w),), F.elu, ELEM, None),
    "SELU": (lambda r, w: (_x(r, w),), F.selu, ELEM, None),
    "CELU": (lambda r, w: (_x(r, w),), F.celu, ELEM, None),
    "Hardswish": (lambda r, w: (_x(r, w),), F.hardswish, ELEM, None),
    "Hardsigmoid": (lambda r, w: (_x(r, w),), F.hardsigmoid, ELEM, None),
    "Softplus": (lambda r, w: (_x(r, w),), F.softplus, ELEM, None),
    "Softsign": (lambda r, w: (_x(r, w),), F.softsign, ELEM, None),
    "Tanh": (lambda r, w: (_x(r, w),), torch.tanh, ELEM, None),
    "Sigmoid": (lambda r, w: (_x(r, w),), torch.sigmoid, ELEM, None),
    "LogSigmoid": (lambda r, w: (_x(r, w),), F.logsigmoid, ELEM, None),
    "Softmax": (lambda r, w: (_x(r, w),), lambda x: F.softmax(x, -1), ROW, None),
    "LogSoftmax": (lambda r, w: (_x(r, w),), lambda x: F.log_softmax(x, -1), ROW, None),
    "Gumbel-Softmax": (
        lambda r, w: (_x(r, w), -torch.empty(r, w).exponential_().log()),
        _gumbel,
        (1.0, 2.0, 1.0, 2.0),
        None,
    ),
    # norms
    "LayerNorm": (
        lambda r, w: (_x(r, w), torch.randn(w), torch.randn(w)),
        lambda x, g, b: F.layer_norm(x, (x.shape[-1],), g, b),
        ROW,
        None,
    ),
    "BatchNorm": (
        lambda r, w: (_x(max(r, 2), w), torch.randn(w), torch.randn(w)),
        lambda x, g, b: F.batch_norm(x, None, None, g, b, True),
        ROW,
        None,
    ),
    "GroupNorm": (
        lambda r, w: (torch.randn(r, 32, w // 32), torch.randn(32), torch.randn(32)),
        lambda x, g, b: F.group_norm(x, 8, g, b),
        ROW,
        None,
    ),
    "InstanceNorm": (
        lambda r, w: (torch.randn(r, 16, w // 16),),
        lambda x: F.instance_norm(x),
        ROW,
        None,
    ),
    "WeightNorm": (
        lambda r, w: (_x(r, w), torch.rand(r, 1) + 0.5),
        lambda v, g: torch._weight_norm(v, g, 0),
        ELEM,
        None,
    ),
    "SpectralNorm": (
        lambda r, w: (_x(r, w), F.normalize(torch.randn(w), dim=0)),
        _spectral,
        (1.0, 3.0, 1.0, 4.0),
        None,
    ),
    "LocalResponseNorm": (
        lambda r, w: (torch.randn(r, 16, w // 16),),
        lambda x: F.local_response_norm(x, 5),
        ELEM,
        None,
    ),
    "Dropout": (lambda r, w: (_x(r, w),), lambda x: F.dropout(x, 0.1, True), DROP, None),
    "DropPath": (
        lambda r, w: (_x(r, w),),
        lambda x: x * (torch.empty(x.shape[0], 1, device=x.device).bernoulli_(0.9) / 0.9),
        ELEM,
        None,
    ),
    "Stochastic Depth": (
        lambda r, w: (_x(r, w),),
        lambda x: x * (torch.empty(1, 1, device=x.device).bernoulli_(0.9) / 0.9),
        ELEM,
        None,
    ),
    # losses
    "CrossEntropy": (lambda r, w: (_x(r, w), _ints(r, w)), F.cross_entropy, LOSS1, None),
    "NLL": (lambda r, w: (_x(r, w).log_softmax(-1), _ints(r, w)), F.nll_loss, LOSS1, None),
    "KL": (
        lambda r, w: (_x(r, w).log_softmax(-1), _x(r, w).softmax(-1)),
        lambda x, t: F.kl_div(x, t, reduction="batchmean"),
        LOSS2,
        None,
    ),
    "BCE": (lambda r, w: (_p(r, w), _p(r, w).round()), F.binary_cross_entropy, LOSS2, None),
    "BCEWithLogits": (
        lambda r, w: (_x(r, w), _p(r, w).round()),
        F.binary_cross_entropy_with_logits,
        LOSS2,
        None,
    ),
    "MSE": (lambda r, w: (_x(r, w), _x(r, w)), F.mse_loss, LOSS2, None),
    "L1": (lambda r, w: (_x(r, w), _x(r, w)), F.l1_loss, LOSS2, None),
    "SmoothL1/Huber": (lambda r, w: (_x(r, w), _x(r, w)), F.smooth_l1_loss, LOSS2, None),
    "Focal": (lambda r, w: (_x(r, w), _ints(r, w)), _focal, LOSS1, None),
    "SigmoidFocal": (lambda r, w: (_x(r, w), _p(r, w).round()), _sigmoid_focal, LOSS2, None),
    "Dice/IoU/Tversky": (lambda r, w: (_p(r, w), _p(r, w).round()), _tversky, LOSS2, None),
    "InfoNCE": (lambda r, w: _two(r, w), _info_nce, LOSS2, _gemm_info_nce),
    "Triplet": (
        lambda r, w: (_x(r, w), _x(r, w), _x(r, w)),
        F.triplet_margin_loss,
        LOSS3,
        None,
    ),
    "Margin": (
        lambda r, w: (_x(r, w).flatten(), _x(r, w).flatten(), _sign(r * w)),
        F.margin_ranking_loss,
        LOSS3,
        None,
    ),
    "CosineEmbedding": (
        lambda r, w: (_x(r, w), _x(r, w), _sign(r)),
        F.cosine_embedding_loss,
        LOSS2,
        None,
    ),
    "CTC": (_ctc_args, F.ctc_loss, LOSS1, None),
    "Quantile/Pinball": (lambda r, w: (_x(r, w), _x(r, w)), _quantile, LOSS2, None),
    "Hinge": (
        lambda r, w: (_x(r, w).flatten(), _sign(r * w)),
        F.hinge_embedding_loss,
        LOSS2,
        None,
    ),
    "MultiMargin": (lambda r, w: (_x(r, w), _ints(r, w)), F.multi_margin_loss, LOSS1, None),
    "MultiLabelSoftMargin": (
        lambda r, w: (_x(r, w), _p(r, w).round()),
        F.multilabel_soft_margin_loss,
        LOSS2,
        None,
    ),
    "PoissonNLL": (lambda r, w: (_x(r, w), _p(r, w) * 5), F.poisson_nll_loss, LOSS2, None),
    "GaussianNLL": (
        lambda r, w: (_x(r, w), _x(r, w), _p(r, w)),
        F.gaussian_nll_loss,
        LOSS3,
        None,
    ),
    "VICReg": (lambda r, w: _two(r, w), _vicreg, LOSS2, _gemm_cov),
    "Barlow Twins": (lambda r, w: _two(r, w), _barlow, LOSS2, _gemm_cross),
    "DINO": (
        lambda r, w: (torch.randn(2, r, w), torch.randn(2, r, w), torch.zeros(1, w)),
        _dino,
        (0.0, 2.0, 1.0, 2.0),
        None,
    ),
}


def gemm_floor(gemm: Gemm | None, args: tuple[Any, ...]) -> tuple[float, float]:
    if gemm is None:
        return 0.0, 0.0
    fwd, bwd = gemm(*args)
    ms = time_all({f"f{i}": f for i, f in enumerate(fwd)} | {f"b{i}": f for i, f in enumerate(bwd)})
    return (
        sum(v for k, v in ms.items() if k.startswith("f")),
        sum(v for k, v in ms.items() if k.startswith("b")),
    )


def probe(
    name: str, r: int, w: int, compile_ok: bool, ovh: dict[str, float]
) -> list[dict[str, Any]]:
    make, fn, traffic, gemm = OPS[name]
    torch.manual_seed(0)
    args = make(r, w)
    first = next(a for a in args if a.is_floating_point())
    fwd_mem, bwd_mem = memory_floor(first, traffic)
    g_fwd, g_bwd = gemm_floor(gemm, args)
    compiled = try_compile(fn, *args)[0] if compile_ok else None
    out = []
    for training in (False, True):
        mode = "training" if training else "inference"
        fns = {"eager": runner(fn, args, training)}
        if compiled is not None:
            fns["compile"] = runner(compiled, args, training)
        ms = time_all(fns)
        best = min(ms.values())
        work = fwd_mem + g_fwd + ((bwd_mem + g_bwd) if training else 0.0)
        floor = max(ovh[mode], work)
        out.append(
            {
                "op": name,
                "rows": r,
                "width": w,
                "mode": mode,
                "eager_ms": ms["eager"],
                "compile_ms": ms.get("compile"),
                "floor_ms": floor,
                "headroom": best / floor,
            }
        )
        print(
            f"  {name:20} {r:5}x{w:<5} {mode:9} best {best:.4f} floor {floor:.4f} "
            f"headroom {best / floor:.2f}",
            flush=True,
        )
    return out


def verdict(rows: list[dict[str, Any]]) -> str:
    """BUILD, DELEGATE (proof) or BELOW BUILD RULE, from the rule fixed in DECISIONS.md."""
    for mode in ("inference", "training"):
        if sum(r["headroom"] >= BUILD for r in rows if r["mode"] == mode) >= 2:
            return "BUILD"
    if all(r["headroom"] < ADOPT for r in rows):
        return "DELEGATE (proof)"
    return "BELOW BUILD RULE"


def report(rows: list[dict[str, Any]], header: str) -> str:
    body = []
    for name in dict.fromkeys(r["op"] for r in rows):
        mine = [r for r in rows if r["op"] == name]
        cells = [name]
        for mode in ("inference", "training"):
            h = sorted(r["headroom"] for r in mine if r["mode"] == mode)
            n_build = sum(x >= BUILD for x in h)
            cells.append(f"{h[0]:.2f} to {h[-1]:.2f} ({n_build} of {len(h)} at 1.30+)")
        cells.append(verdict(mine))
        body.append(cells)
    return "\n".join(
        [
            header,
            "",
            "Headroom = best PyTorch time (eager or `torch.compile`) / floor (alrust's call cost, "
            "or "
            "memory traffic plus the matrix products PyTorch must also do; not arithmetic). Rule "
            '(DECISIONS.md, "B2 backfill, build rule"): BUILD at 1.30 or more on two shapes of one '
            "mode; DELEGATE (proof) below 1.15 everywhere.",
            "",
            table(["Item", "Inference headroom", "Training headroom", "Verdict"], body),
        ]
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--ops", default=",".join(OPS))
    ap.add_argument("--update-benchmarks", action="store_true")
    a = ap.parse_args()
    warnings.filterwarnings("ignore")
    REPORTS.mkdir(exist_ok=True)
    set_threads(torch.get_num_threads())
    ovh = overheads()
    print(f"alrust call: inference {ovh['inference']:.4f} ms, training {ovh['training']:.4f} ms")
    rows: list[dict[str, Any]] = []
    for name in a.ops.split(","):
        for r in ROWS:
            for w in WIDTHS:
                rows += probe(name, r, w, not a.no_compile, ovh)
    compiled = sum(r["compile_ms"] is not None for r in rows)
    command = "python python/benchmarks/probe_b2_backfill.py " + " ".join(sys.argv[1:])
    extra = (
        f", {torch.get_num_threads()} threads, CPU capability "
        f"{torch.backends.cpu.get_cpu_capability()}, "
        f"torch.compile in {compiled} of {len(rows)} rows"
    )
    text = report(rows, "Information. " + machine(command, extra))
    (REPORTS / "b2_backfill.json").write_text(
        json.dumps({"overhead_ms": ovh, "rows": rows}), encoding="utf-8"
    )
    print(text)
    if a.update_benchmarks:
        update_section("b2-backfill-headroom", text)


if __name__ == "__main__":
    main()
