# SPDX-License-Identifier: MIT OR Apache-2.0
"""Batch B2 backfill: the losses of section 2.13.

The functions that PyTorch has keep its arguments, defaults and reductions. The others follow the
paper or library that defined them, named in each docstring. Where the B2 headroom probe found room
(BENCHMARKS.md, "B2 backfill headroom"), a fused Rust kernel computes the loss and its gradient in
one pass when :func:`alrust.router.use_rust_b2` allows it; everywhere else the PyTorch form below
runs. Module classes say which with ``backend``.
"""

from __future__ import annotations

from typing import Any, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd.function import once_differentiable

from . import _raw
from .glu import route

Reduction = Literal["none", "mean", "sum"]


def _reduce(v: torch.Tensor, reduction: str) -> torch.Tensor:
    if reduction == "mean":
        return v.mean()
    if reduction == "sum":
        return v.sum()
    if reduction == "none":
        return v
    raise ValueError(f"reduction must be 'none', 'mean' or 'sum', got {reduction!r}")


# --- point-wise losses: one fused Rust kernel (loss and gradient in one pass each) -------------

# Point-wise kinds whose kernel also gives the gradient of the second and third input.
_GRAD_B = frozenset(
    {"mse", "l1", "smooth_l1", "huber", "quantile", "margin_ranking", "gaussian_nll"}
)
_GRAD_C = frozenset({"gaussian_nll"})


class _PointFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        a: torch.Tensor,
        b: torch.Tensor,
        c: torch.Tensor | None,
        kind: str,
        p0: float,
        p1: float,
        divisor: float,
    ) -> torch.Tensor:
        a, b = _raw.plain(a), _raw.plain(b)
        c = None if c is None else _raw.plain(c)
        ctx.save_for_backward(a, b, c)
        ctx.kind, ctx.p0, ctx.p1, ctx.divisor = kind, p0, p1, divisor
        return a.new_tensor(_raw.point_loss_forward(kind, a, b, c, p0, p1, divisor))

    @staticmethod
    @once_differentiable
    def backward(ctx: Any, g: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
        a, b, c = ctx.saved_tensors
        need = ctx.needs_input_grad
        want = (need[0], need[1] and ctx.kind in _GRAD_B, need[2] and ctx.kind in _GRAD_C)
        ga, gb, gc = _raw.point_loss_backward(
            ctx.kind, a, b, c, ctx.p0, ctx.p1, float(g) / ctx.divisor, want
        )
        return ga, gb, gc, None, None, None, None


def _divisor(reduction: str, x: torch.Tensor) -> float | None:
    if reduction == "mean":
        return float(max(x.numel(), 1))
    if reduction == "sum":
        return 1.0
    return None


def _point(
    kind: str,
    a: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor | None,
    p0: float,
    p1: float,
    divisor: float | None,
) -> torch.Tensor | None:
    """The fused Rust loss, or ``None`` where PyTorch should run (other reductions, broadcasting,
    mixed dtypes or devices, or a gradient the kernel does not give)."""
    if divisor is None or a.numel() == 0:
        return None
    tensors = [t for t in (a, b, c) if t is not None]
    if any(t.shape != a.shape or t.dtype != a.dtype or t.device != a.device for t in tensors):
        return None
    if any(type(t) not in (torch.Tensor, nn.Parameter) for t in tensors):
        return None
    if (
        b.requires_grad
        and kind not in _GRAD_B
        or (c is not None and c.requires_grad and kind not in _GRAD_C)
    ):
        return None
    if route(kind, a, 1, a.numel(), b, c) != "rust":
        return None
    if torch.is_grad_enabled() and any(t.requires_grad for t in tensors):
        out: torch.Tensor = _PointFn.apply(a, b, c, kind, p0, p1, divisor)
        return out
    pc = None if c is None else _raw.plain(c)
    return a.new_tensor(
        _raw.point_loss_forward(kind, _raw.plain(a), _raw.plain(b), pc, p0, p1, divisor)
    )


def mse_loss(x: torch.Tensor, y: torch.Tensor, reduction: Reduction = "mean") -> torch.Tensor:
    out = _point("mse", x, y, None, 0.0, 0.0, _divisor(reduction, x))
    return F.mse_loss(x, y, reduction=reduction) if out is None else out


def l1_loss(x: torch.Tensor, y: torch.Tensor, reduction: Reduction = "mean") -> torch.Tensor:
    out = _point("l1", x, y, None, 0.0, 0.0, _divisor(reduction, x))
    return F.l1_loss(x, y, reduction=reduction) if out is None else out


def smooth_l1_loss(
    x: torch.Tensor, y: torch.Tensor, reduction: Reduction = "mean", beta: float = 1.0
) -> torch.Tensor:
    out = _point("smooth_l1", x, y, None, beta, 0.0, _divisor(reduction, x)) if beta > 0 else None
    return F.smooth_l1_loss(x, y, reduction=reduction, beta=beta) if out is None else out


def huber_loss(
    x: torch.Tensor, y: torch.Tensor, reduction: Reduction = "mean", delta: float = 1.0
) -> torch.Tensor:
    out = _point("huber", x, y, None, delta, 0.0, _divisor(reduction, x)) if delta > 0 else None
    return F.huber_loss(x, y, reduction=reduction, delta=delta) if out is None else out


def binary_cross_entropy(
    p: torch.Tensor,
    y: torch.Tensor,
    weight: torch.Tensor | None = None,
    reduction: Reduction = "mean",
) -> torch.Tensor:
    out = (
        None if weight is not None else _point("bce", p, y, None, 0.0, 0.0, _divisor(reduction, p))
    )
    return F.binary_cross_entropy(p, y, weight, reduction=reduction) if out is None else out


def binary_cross_entropy_with_logits(
    x: torch.Tensor,
    y: torch.Tensor,
    weight: torch.Tensor | None = None,
    reduction: Reduction = "mean",
    pos_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    out = None
    if weight is None and pos_weight is None:
        out = _point("bce_logits", x, y, None, 0.0, 0.0, _divisor(reduction, x))
    if out is None:
        return F.binary_cross_entropy_with_logits(
            x, y, weight, reduction=reduction, pos_weight=pos_weight
        )
    return out


def multilabel_soft_margin_loss(
    x: torch.Tensor,
    y: torch.Tensor,
    weight: torch.Tensor | None = None,
    reduction: Reduction = "mean",
) -> torch.Tensor:
    """Same as :func:`torch.nn.functional.multilabel_soft_margin_loss`. With ``mean`` it equals the
    mean of the binary cross-entropy of the logits over all elements, which the kernel computes."""
    out = None
    if weight is None and reduction == "mean" and x.dim() == 2:
        out = _point("bce_logits", x, y, None, 0.0, 0.0, _divisor("mean", x))
    return F.multilabel_soft_margin_loss(x, y, weight, reduction=reduction) if out is None else out


def quantile_loss(
    pred: torch.Tensor, target: torch.Tensor, q: float = 0.5, reduction: Reduction = "mean"
) -> torch.Tensor:
    """Pinball loss ``max(q (y - p), (q - 1) (y - p))`` (Koenker and Bassett, 1978)."""
    if not 0.0 <= q <= 1.0:
        raise ValueError("q must be in [0, 1]")
    out = _point("quantile", pred, target, None, q, 0.0, _divisor(reduction, pred))
    if out is not None:
        return out
    d = target - pred
    return _reduce(torch.maximum(q * d, (q - 1) * d), reduction)


pinball_loss = quantile_loss


def kl_div(
    x: torch.Tensor, target: torch.Tensor, reduction: str = "mean", log_target: bool = False
) -> torch.Tensor:
    """Same as :func:`torch.nn.functional.kl_div` (``x`` holds log-probabilities)."""
    divisor = (
        float(max(x.shape[0], 1))
        if reduction == "batchmean" and x.dim() > 0
        else _divisor(reduction, x)
    )
    out = _point("kl", x, target, None, 1.0 if log_target else 0.0, 0.0, divisor)
    return F.kl_div(x, target, reduction=reduction, log_target=log_target) if out is None else out


def poisson_nll_loss(
    x: torch.Tensor,
    target: torch.Tensor,
    log_input: bool = True,
    full: bool = False,
    eps: float = 1e-8,
    reduction: Reduction = "mean",
) -> torch.Tensor:
    out = None
    if not full:
        out = _point(
            "poisson_nll", x, target, None, 1.0 if log_input else 0.0, eps, _divisor(reduction, x)
        )
    if out is None:
        return F.poisson_nll_loss(x, target, log_input, full, eps=eps, reduction=reduction)
    return out


def gaussian_nll_loss(
    x: torch.Tensor,
    target: torch.Tensor,
    var: torch.Tensor,
    full: bool = False,
    eps: float = 1e-6,
    reduction: Reduction = "mean",
) -> torch.Tensor:
    out = _point("gaussian_nll", x, target, var, 1.0 if full else 0.0, eps, _divisor(reduction, x))
    return F.gaussian_nll_loss(x, target, var, full, eps, reduction) if out is None else out


def margin_ranking_loss(
    x1: torch.Tensor,
    x2: torch.Tensor,
    y: torch.Tensor,
    margin: float = 0.0,
    reduction: Reduction = "mean",
) -> torch.Tensor:
    out = _point("margin_ranking", x1, x2, y, margin, 0.0, _divisor(reduction, x1))
    return F.margin_ranking_loss(x1, x2, y, margin, reduction=reduction) if out is None else out


def hinge_embedding_loss(
    x: torch.Tensor, y: torch.Tensor, margin: float = 1.0, reduction: Reduction = "mean"
) -> torch.Tensor:
    out = _point("hinge_embedding", x, y, None, margin, 0.0, _divisor(reduction, x))
    return F.hinge_embedding_loss(x, y, margin, reduction=reduction) if out is None else out


def sigmoid_focal_loss(
    x: torch.Tensor,
    y: torch.Tensor,
    alpha: float = 0.25,
    gamma: float = 2.0,
    reduction: Reduction = "none",
) -> torch.Tensor:
    """Binary focal loss on logits, as ``torchvision.ops.sigmoid_focal_loss`` (same defaults)."""
    out = _point("sigmoid_focal", x, y, None, alpha, gamma, _divisor(reduction, x))
    if out is not None:
        return out
    p = torch.sigmoid(x)
    ce = F.binary_cross_entropy_with_logits(x, y, reduction="none")
    p_t = p * y + (1 - p) * (1 - y)
    loss = ce * (1 - p_t) ** gamma
    if alpha >= 0:
        loss = (alpha * y + (1 - alpha) * (1 - y)) * loss
    return _reduce(loss, reduction)


# --- class losses over rows of logits ------------------------------------------------------------


class _ClassFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any, x: torch.Tensor, t: torch.Tensor, kind: str, p0: float, p1: float, divisor: float
    ) -> torch.Tensor:
        x = _raw.plain(x)
        ctx.save_for_backward(x, t)
        ctx.kind, ctx.p0, ctx.p1, ctx.divisor = kind, p0, p1, divisor
        return x.new_tensor(_raw.class_loss_forward(kind, x, t, p0, p1, divisor))

    @staticmethod
    @once_differentiable
    def backward(ctx: Any, g: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
        x, t = ctx.saved_tensors
        gx = _raw.class_loss_backward(ctx.kind, x, t, ctx.p0, ctx.p1, float(g) / ctx.divisor)
        return gx, None, None, None, None, None


def _class(
    kind: str, x: torch.Tensor, target: torch.Tensor, p0: float, p1: float, reduction: str
) -> torch.Tensor | None:
    if reduction not in ("mean", "sum") or x.dim() != 2 or target.dim() != 1:
        return None
    if (
        target.dtype != torch.int64
        or target.shape[0] != x.shape[0]
        or x.shape[0] == 0
        or x.shape[1] == 0
    ):
        return None
    if not target.is_cpu or bool(((target < 0) | (target >= x.shape[1])).any()):
        return None  # PyTorch raises its own error (or skips ignore_index)
    if route(kind, x, x.shape[0], x.shape[1]) != "rust":
        return None
    divisor = float(x.shape[0]) if reduction == "mean" else 1.0
    pt = target.contiguous()
    if torch.is_grad_enabled() and x.requires_grad:
        out: torch.Tensor = _ClassFn.apply(x, pt, kind, p0, p1, divisor)
        return out
    return x.new_tensor(_raw.class_loss_forward(kind, _raw.plain(x), pt, p0, p1, divisor))


def cross_entropy(
    x: torch.Tensor,
    target: torch.Tensor,
    weight: torch.Tensor | None = None,
    ignore_index: int = -100,
    reduction: Reduction = "mean",
    label_smoothing: float = 0.0,
) -> torch.Tensor:
    """Same as :func:`torch.nn.functional.cross_entropy`. Rust for (N, C) logits with class
    indices, no ``weight``, and every target a valid class."""
    out = None
    if weight is None and 0.0 <= label_smoothing <= 1.0:
        out = _class("cross_entropy", x, target, label_smoothing, 0.0, reduction)
    if out is None:
        return F.cross_entropy(
            x,
            target,
            weight,
            ignore_index=ignore_index,
            reduction=reduction,
            label_smoothing=label_smoothing,
        )
    return out


def nll_loss(
    logp: torch.Tensor,
    target: torch.Tensor,
    weight: torch.Tensor | None = None,
    ignore_index: int = -100,
    reduction: Reduction = "mean",
) -> torch.Tensor:
    out = None if weight is not None else _class("nll", logp, target, 0.0, 0.0, reduction)
    if out is None:
        return F.nll_loss(logp, target, weight, ignore_index=ignore_index, reduction=reduction)
    return out


def focal_loss(
    x: torch.Tensor, target: torch.Tensor, gamma: float = 2.0, reduction: Reduction = "mean"
) -> torch.Tensor:
    """Multi-class focal loss (Lin et al., 2017): ``-(1 - p_t)^gamma log p_t``, softmax ``p``."""
    if gamma < 0:
        raise ValueError("gamma must be non-negative")
    out = _class("focal", x, target, gamma, 0.0, reduction)
    if out is not None:
        return out
    logp = F.log_softmax(x, -1).gather(-1, target.unsqueeze(-1)).squeeze(-1)
    return _reduce(-((1 - logp.exp()) ** gamma) * logp, reduction)


def multi_margin_loss(
    x: torch.Tensor,
    target: torch.Tensor,
    p: int = 1,
    margin: float = 1.0,
    weight: torch.Tensor | None = None,
    reduction: Reduction = "mean",
) -> torch.Tensor:
    out = None
    if weight is None and p in (1, 2):
        out = _class("multi_margin", x, target, float(p), margin, reduction)
    if out is None:
        return F.multi_margin_loss(x, target, p, margin, weight, reduction=reduction)
    return out


# --- pair losses per row -------------------------------------------------------------------


class _CosineFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any, x1: torch.Tensor, x2: torch.Tensor, y: torch.Tensor, margin: float
    ) -> torch.Tensor:
        x1, x2, y = _raw.plain(x1), _raw.plain(x2), _raw.plain(y)
        ctx.save_for_backward(x1, x2, y)
        ctx.margin = margin
        return _raw.cosine_embedding(x1, x2, y, margin)[0]

    @staticmethod
    @once_differentiable
    def backward(ctx: Any, g: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
        x1, x2, y = ctx.saved_tensors
        g1, g2 = _raw.cosine_embedding(x1, x2, y, ctx.margin, _raw.plain(g))
        return g1, g2, None, None


def cosine_embedding_loss(
    x1: torch.Tensor,
    x2: torch.Tensor,
    y: torch.Tensor,
    margin: float = 0.0,
    reduction: Reduction = "mean",
) -> torch.Tensor:
    ok = (
        x1.dim() == 2
        and x1.shape == x2.shape
        and y.dim() == 1
        and y.shape[0] == x1.shape[0]
        and x1.numel() > 0
        and x1.dtype == x2.dtype == y.dtype
        and route("cosine_embedding", x1, x1.shape[0], x1.shape[1], x2) == "rust"
        and x2.is_cpu
        and y.is_cpu
        and not y.requires_grad
    )
    if not ok:
        return F.cosine_embedding_loss(x1, x2, y, margin, reduction=reduction)
    a, b, yy = _raw.plain(x1), _raw.plain(x2), _raw.plain(y)
    if torch.is_grad_enabled() and (x1.requires_grad or x2.requires_grad):
        rows: torch.Tensor = _CosineFn.apply(x1, x2, y, margin)
    else:
        rows = _raw.cosine_embedding(a, b, yy, margin)[0]
    return _reduce(rows, reduction)


class _TripletFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        a: torch.Tensor,
        p: torch.Tensor,
        n: torch.Tensor,
        margin: float,
        eps: float,
        swap: bool,
    ) -> torch.Tensor:
        a, p, n = _raw.plain(a), _raw.plain(p), _raw.plain(n)
        ctx.save_for_backward(a, p, n)
        ctx.args = (margin, eps, swap)
        return _raw.triplet(a, p, n, margin, eps, swap)[0]

    @staticmethod
    @once_differentiable
    def backward(ctx: Any, g: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
        a, p, n = ctx.saved_tensors
        margin, eps, swap = ctx.args
        ga, gp, gn = _raw.triplet(a, p, n, margin, eps, swap, g=_raw.plain(g))
        return ga, gp, gn, None, None, None


def triplet_margin_loss(
    anchor: torch.Tensor,
    positive: torch.Tensor,
    negative: torch.Tensor,
    margin: float = 1.0,
    p: float = 2.0,
    eps: float = 1e-6,
    swap: bool = False,
    reduction: Reduction = "mean",
) -> torch.Tensor:
    ok = (
        p == 2.0
        and anchor.dim() == 2
        and anchor.shape == positive.shape == negative.shape
        and anchor.numel() > 0
        and anchor.dtype == positive.dtype == negative.dtype
        and positive.is_cpu
        and negative.is_cpu
        and route("triplet", anchor, anchor.shape[0], anchor.shape[1], positive, negative) == "rust"
    )
    if not ok:
        return F.triplet_margin_loss(
            anchor, positive, negative, margin, p, eps, swap, reduction=reduction
        )
    a, pp, n = (_raw.plain(t) for t in (anchor, positive, negative))
    if torch.is_grad_enabled() and any(t.requires_grad for t in (anchor, positive, negative)):
        rows: torch.Tensor = _TripletFn.apply(anchor, positive, negative, margin, eps, swap)
    else:
        rows = _raw.triplet(a, pp, n, margin, eps, swap)[0]
    return _reduce(rows, reduction)


# --- CTC -----------------------------------------------------------------------------------


class _CTCFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        lp: torch.Tensor,
        targets: torch.Tensor,
        il: torch.Tensor,
        tl: torch.Tensor,
        blank: int,
        zero_inf: bool,
    ) -> torch.Tensor:
        lp = _raw.plain(lp)
        nll, _ = _raw.ctc(lp, targets, il, tl, blank, zero_inf, None)
        ctx.save_for_backward(lp, targets, il, tl)
        ctx.blank, ctx.zero_inf = blank, zero_inf
        if zero_inf:
            nll = torch.where(torch.isinf(nll), torch.zeros_like(nll), nll)
        return nll.to(lp.dtype)

    @staticmethod
    @once_differentiable
    def backward(ctx: Any, g: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
        lp, targets, il, tl = ctx.saved_tensors
        weights = g.to(torch.float64).contiguous()
        _, grad = _raw.ctc(lp, targets, il, tl, ctx.blank, ctx.zero_inf, weights)
        return grad, None, None, None, None, None


def ctc_loss(
    log_probs: torch.Tensor,
    targets: torch.Tensor,
    input_lengths: torch.Tensor | list[int] | tuple[int, ...],
    target_lengths: torch.Tensor | list[int] | tuple[int, ...],
    blank: int = 0,
    reduction: Reduction = "mean",
    zero_infinity: bool = False,
) -> torch.Tensor:
    """Same as :func:`torch.nn.functional.ctc_loss`; Rust for batched ``(T, N, C)`` input."""
    il = torch.as_tensor(input_lengths, dtype=torch.int64)
    tl = torch.as_tensor(target_lengths, dtype=torch.int64)
    ok = (
        log_probs.dim() == 3
        and il.dim() == 1
        and tl.dim() == 1
        and il.shape[0] == log_probs.shape[1] == tl.shape[0]
        and targets.dtype in (torch.int32, torch.int64)
        and targets.is_cpu
        and log_probs.numel() > 0
        and route("ctc", log_probs, log_probs.shape[1], log_probs.shape[0] * log_probs.shape[2])
        == "rust"
    )
    if not ok:
        return F.ctc_loss(log_probs, targets, il, tl, blank, reduction, zero_infinity)
    if targets.dim() == 2:  # padded (N, S): keep each sample's first target_lengths labels
        flat = torch.cat([targets[i, : int(tl[i])] for i in range(targets.shape[0])])
    else:
        flat = targets
    flat = flat.to(torch.int64).contiguous()
    lp = _raw.plain(log_probs)
    if torch.is_grad_enabled() and log_probs.requires_grad:
        nll: torch.Tensor = _CTCFn.apply(
            log_probs, flat, il.contiguous(), tl.contiguous(), blank, zero_infinity
        )
    else:
        nll, _ = _raw.ctc(lp, flat, il.contiguous(), tl.contiguous(), blank, zero_infinity, None)
        if zero_infinity:
            nll = torch.where(torch.isinf(nll), torch.zeros_like(nll), nll)
        nll = nll.to(log_probs.dtype)
    if reduction == "mean":
        return (nll / tl.clamp(min=1).to(nll.dtype)).mean()
    return _reduce(nll, reduction)


# --- overlap losses for segmentation (fused Rust row reduction where allowed) ------------------


class _OverlapFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any, p: torch.Tensor, t: torch.Tensor, alpha: float, beta: float, eps: float
    ) -> torch.Tensor:
        p, t = _raw.plain(p), _raw.plain(t)
        loss = _raw.tversky(p, t, alpha, beta, eps)
        ctx.save_for_backward(p, t)
        ctx.alpha, ctx.beta, ctx.eps = alpha, beta, eps
        return loss

    @staticmethod
    @once_differentiable
    def backward(ctx: Any, g: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
        p, t = ctx.saved_tensors
        gp = _raw.tversky(p, t, ctx.alpha, ctx.beta, ctx.eps, _raw.plain(g))
        return gp, None, None, None, None


def _tversky_torch(
    p: torch.Tensor, t: torch.Tensor, alpha: float, beta: float, eps: float
) -> torch.Tensor:
    pf, tf = p.reshape(p.shape[0], -1), t.reshape(t.shape[0], -1)
    tp = (pf * tf).sum(1)
    fp = (pf * (1 - tf)).sum(1)
    fn = ((1 - pf) * tf).sum(1)
    return 1 - (tp + eps) / (tp + alpha * fp + beta * fn + eps)


def tversky_loss(
    p: torch.Tensor,
    t: torch.Tensor,
    alpha: float = 0.5,
    beta: float = 0.5,
    eps: float = 1.0,
    reduction: Reduction = "mean",
) -> torch.Tensor:
    """Tversky loss (Salehi et al., 2017) per sample: ``1 - (TP + eps) / (TP + a FP + b FN + eps)``,
    with soft counts summed over every dimension after the first. ``alpha = beta = 0.5`` is the
    Dice loss, ``alpha = beta = 1`` the Jaccard (IoU) loss."""
    if p.shape != t.shape or p.dim() < 2:
        raise ValueError("p and t must have the same shape (N, ...) with N samples")
    loss: torch.Tensor | None = None
    if p.dtype == t.dtype and p.numel() > 0 and t.device == p.device and not t.requires_grad:
        n = p.shape[0]
        if route("tversky", p, n, p.numel() // n) == "rust":
            pf, tf = p.reshape(n, -1), t.reshape(n, -1)
            if torch.is_grad_enabled() and p.requires_grad:
                loss = _OverlapFn.apply(pf, tf, alpha, beta, eps)
            else:
                loss = _raw.tversky(_raw.plain(pf), _raw.plain(tf), alpha, beta, eps)
    if loss is None:
        loss = _tversky_torch(p, t, alpha, beta, eps)
    return _reduce(loss, reduction)


def dice_loss(
    p: torch.Tensor, t: torch.Tensor, eps: float = 1.0, reduction: Reduction = "mean"
) -> torch.Tensor:
    """Soft Dice loss (Milletari et al., 2016): ``1 - (2 TP + 2 eps') / (sum p + sum t + ...)``,
    computed as Tversky with ``alpha = beta = 0.5``."""
    return tversky_loss(p, t, 0.5, 0.5, eps, reduction)


def jaccard_loss(
    p: torch.Tensor, t: torch.Tensor, eps: float = 1.0, reduction: Reduction = "mean"
) -> torch.Tensor:
    """Soft Jaccard (IoU) loss: ``1 - (TP + eps) / (sum p + sum t - TP + eps)``."""
    return tversky_loss(p, t, 1.0, 1.0, eps, reduction)


iou_loss = jaccard_loss


# --- self-supervised and contrastive losses ------------------------------------------------------


def info_nce_loss(
    query: torch.Tensor, key: torch.Tensor, temperature: float = 0.1, normalize: bool = True
) -> torch.Tensor:
    """InfoNCE (van den Oord et al., 2018) with in-batch negatives: row ``i`` of ``key`` is the
    positive of row ``i`` of ``query``; cross-entropy over ``query @ key.T / temperature``."""
    if query.dim() != 2 or query.shape != key.shape:
        raise ValueError("query and key must both be (N, D)")
    if normalize:
        query, key = F.normalize(query, dim=1), F.normalize(key, dim=1)
    logits = query @ key.T / temperature
    return cross_entropy(logits, torch.arange(query.shape[0], device=query.device))


def _off_diagonal(m: torch.Tensor) -> torch.Tensor:
    n = m.shape[0]
    return m.flatten()[:-1].view(n - 1, n + 1)[:, 1:].flatten()


class _SslFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any, za: torch.Tensor, zb: torch.Tensor, kind: str, params: tuple[float, ...]
    ) -> torch.Tensor:
        za, zb = _raw.plain(za), _raw.plain(zb)
        want = ctx.needs_input_grad[0] or ctx.needs_input_grad[1]
        if kind == "vicreg":
            loss, ga, gb = _raw.vicreg(za, zb, params, want)  # type: ignore[arg-type]
        else:
            loss, ga, gb = _raw.barlow_twins(za, zb, params[0], params[1], want)
        ctx.grads = (ga, gb)
        return za.new_tensor(loss)

    @staticmethod
    @once_differentiable
    def backward(ctx: Any, g: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
        ga, gb = ctx.grads
        scale = float(g)
        return (
            None if ga is None else ga * scale,
            None if gb is None else gb * scale,
            None,
            None,
        )


def _ssl(
    za: torch.Tensor, zb: torch.Tensor, kind: str, params: tuple[float, ...]
) -> torch.Tensor | None:
    if za.dtype != zb.dtype or za.device != zb.device or za.numel() == 0:
        return None
    if route(kind, za, za.shape[0], za.shape[1], zb) != "rust":
        return None
    a, b = _raw.plain(za), _raw.plain(zb)
    if torch.is_grad_enabled() and (za.requires_grad or zb.requires_grad):
        out: torch.Tensor = _SslFn.apply(za, zb, kind, params)
        return out
    if kind == "vicreg":
        return za.new_tensor(_raw.vicreg(a, b, params, False)[0])  # type: ignore[arg-type]
    return za.new_tensor(_raw.barlow_twins(a, b, params[0], params[1], False)[0])


class _DinoFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any, s: torch.Tensor, t: torch.Tensor, c: torch.Tensor, st: float, tt: float
    ) -> torch.Tensor:
        loss, gs = _raw.dino(_raw.plain(s), t, c, st, tt, True)
        ctx.gs = gs
        return s.new_tensor(loss)

    @staticmethod
    @once_differentiable
    def backward(ctx: Any, g: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
        return ctx.gs * float(g), None, None, None, None


def _dino_rust(
    student: torch.Tensor, teacher: torch.Tensor, center: torch.Tensor, st: float, tt: float
) -> torch.Tensor | None:
    k = student.shape[-1]
    ok = (
        student.dtype == teacher.dtype == center.dtype
        and center.numel() == k
        and student.numel() > 0
        and teacher.is_cpu
        and center.is_cpu
        and route("dino", student, student.shape[0] * student.shape[1], k) == "rust"
    )
    if not ok:
        return None
    s, t = _raw.plain(student), _raw.plain(teacher.detach())
    c = _raw.plain(center.detach().reshape(k))
    if torch.is_grad_enabled() and student.requires_grad:
        out: torch.Tensor = _DinoFn.apply(student, t, c, st, tt)
        return out
    return student.new_tensor(_raw.dino(s, t, c, st, tt, False)[0])


def vicreg_loss(
    za: torch.Tensor,
    zb: torch.Tensor,
    sim_coeff: float = 25.0,
    std_coeff: float = 25.0,
    cov_coeff: float = 1.0,
    gamma: float = 1.0,
    eps: float = 1e-4,
) -> torch.Tensor:
    """VICReg (Bardes et al., 2022), as the authors' code: invariance (MSE), variance (hinge on the
    standard deviation of each feature, halved per branch) and covariance (squared off-diagonal
    covariances divided by the feature count, summed over both branches)."""
    if za.dim() != 2 or za.shape != zb.shape or za.shape[0] < 2:
        raise ValueError("za and zb must both be (N, D) with N >= 2")
    rust = _ssl(za, zb, "vicreg", (sim_coeff, std_coeff, cov_coeff, gamma, eps))
    if rust is not None:
        return rust
    n, d = za.shape
    inv = F.mse_loss(za, zb)
    a, b = za - za.mean(0), zb - zb.mean(0)
    std_a, std_b = torch.sqrt(a.var(0) + eps), torch.sqrt(b.var(0) + eps)
    var = F.relu(gamma - std_a).mean() / 2 + F.relu(gamma - std_b).mean() / 2
    cov_a, cov_b = (a.T @ a) / (n - 1), (b.T @ b) / (n - 1)
    cov = _off_diagonal(cov_a).pow(2).sum() / d + _off_diagonal(cov_b).pow(2).sum() / d
    return sim_coeff * inv + std_coeff * var + cov_coeff * cov


def barlow_twins_loss(
    za: torch.Tensor, zb: torch.Tensor, lambd: float = 0.0051, eps: float = 1e-5
) -> torch.Tensor:
    """Barlow Twins (Zbontar et al., 2021): standardize each feature over the batch (biased
    variance, as ``BatchNorm1d(affine=False)``), cross-correlation ``c = a.T @ b / N``, then
    ``sum (1 - diag c)^2 + lambd * sum offdiag(c)^2``."""
    if za.dim() != 2 or za.shape != zb.shape:
        raise ValueError("za and zb must both be (N, D)")
    rust = _ssl(za, zb, "barlow", (lambd, eps))
    if rust is not None:
        return rust
    n = za.shape[0]

    def bn(z: torch.Tensor) -> torch.Tensor:
        return (z - z.mean(0)) / torch.sqrt(z.var(0, unbiased=False) + eps)

    c = bn(za).T @ bn(zb) / n
    return (torch.diagonal(c) - 1).pow(2).sum() + lambd * _off_diagonal(c).pow(2).sum()


def dino_loss(
    student: torch.Tensor,
    teacher: torch.Tensor,
    center: torch.Tensor,
    student_temp: float = 0.1,
    teacher_temp: float = 0.04,
) -> torch.Tensor:
    """DINO (Caron et al., 2021): cross-entropy between the teacher's centred, sharpened softmax
    and the student's softmax, for every pair of different views, averaged over pairs and samples.

    ``student`` is (Vs, N, K) and ``teacher`` (Vt, N, K) logits; teacher view ``i`` and student view
    ``i`` are the same crop and are not paired. The teacher gets no gradient. Update the centre
    after each step with :func:`dino_center_update`.
    """
    if student.dim() != 3 or teacher.dim() != 3 or student.shape[1:] != teacher.shape[1:]:
        raise ValueError("student (Vs, N, K) and teacher (Vt, N, K) must share N and K")
    rust = _dino_rust(student, teacher, center, student_temp, teacher_temp)
    if rust is not None:
        return rust
    t = F.softmax((teacher.detach() - center) / teacher_temp, -1)
    logp = F.log_softmax(student / student_temp, -1)
    total, pairs = student.new_zeros(()), 0
    for i in range(t.shape[0]):
        for j in range(logp.shape[0]):
            if i == j:
                continue
            total = total + (-(t[i] * logp[j]).sum(-1)).mean()
            pairs += 1
    if pairs == 0:
        raise ValueError("DINO needs at least two views")
    return total / pairs


def dino_center_update(
    center: torch.Tensor, teacher: torch.Tensor, momentum: float = 0.9
) -> torch.Tensor:
    """New centre: ``momentum * center + (1 - momentum) * mean of the teacher logits``."""
    with torch.no_grad():
        return center * momentum + teacher.reshape(-1, teacher.shape[-1]).mean(0) * (1 - momentum)


# --- modules -------------------------------------------------------------------------------------


class _Loss(nn.Module):
    backend = "rust+torch"

    def __init__(self, reduction: Reduction = "mean") -> None:
        super().__init__()
        self.reduction = reduction

    def extra_repr(self) -> str:
        return f"reduction={self.reduction!r}"


class MSELoss(_Loss):
    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return mse_loss(x, y, self.reduction)


class L1Loss(_Loss):
    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return l1_loss(x, y, self.reduction)


class SmoothL1Loss(_Loss):
    backend = "rust+torch"

    def __init__(self, reduction: Reduction = "mean", beta: float = 1.0) -> None:
        super().__init__(reduction)
        self.beta = beta

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return smooth_l1_loss(x, y, self.reduction, self.beta)


class HuberLoss(_Loss):
    backend = "rust+torch"

    def __init__(self, reduction: Reduction = "mean", delta: float = 1.0) -> None:
        super().__init__(reduction)
        self.delta = delta

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return huber_loss(x, y, self.reduction, self.delta)


class BCELoss(_Loss):
    def forward(self, p: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return binary_cross_entropy(p, y, reduction=self.reduction)


class BCEWithLogitsLoss(_Loss):
    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return binary_cross_entropy_with_logits(x, y, reduction=self.reduction)


class MultiLabelSoftMarginLoss(_Loss):
    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return multilabel_soft_margin_loss(x, y, reduction=self.reduction)


class QuantileLoss(_Loss):
    backend = "rust+torch"

    def __init__(self, q: float = 0.5, reduction: Reduction = "mean") -> None:
        super().__init__(reduction)
        self.q = q

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return quantile_loss(pred, target, self.q, self.reduction)


class CrossEntropyLoss(_Loss):
    backend = "rust+torch"

    def __init__(
        self, ignore_index: int = -100, reduction: Reduction = "mean", label_smoothing: float = 0.0
    ) -> None:
        super().__init__(reduction)
        self.ignore_index, self.label_smoothing = ignore_index, label_smoothing

    def forward(self, x: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return cross_entropy(
            x, target, None, self.ignore_index, self.reduction, self.label_smoothing
        )


class NLLLoss(_Loss):
    def __init__(self, ignore_index: int = -100, reduction: Reduction = "mean") -> None:
        super().__init__(reduction)
        self.ignore_index = ignore_index

    def forward(self, logp: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return nll_loss(logp, target, None, self.ignore_index, self.reduction)


class FocalLoss(_Loss):
    backend = "rust+torch"

    def __init__(self, gamma: float = 2.0, reduction: Reduction = "mean") -> None:
        super().__init__(reduction)
        self.gamma = gamma

    def forward(self, x: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return focal_loss(x, target, self.gamma, self.reduction)


class KLDivLoss(_Loss):
    def __init__(self, reduction: str = "mean", log_target: bool = False) -> None:
        super().__init__(reduction)  # type: ignore[arg-type]
        self.log_target = log_target

    def forward(self, x: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return kl_div(x, target, self.reduction, self.log_target)


class PoissonNLLLoss(_Loss):
    def __init__(
        self, log_input: bool = True, full: bool = False, reduction: Reduction = "mean"
    ) -> None:
        super().__init__(reduction)
        self.log_input, self.full = log_input, full

    def forward(self, x: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return poisson_nll_loss(x, target, self.log_input, self.full, reduction=self.reduction)


class GaussianNLLLoss(_Loss):
    def __init__(
        self, full: bool = False, eps: float = 1e-6, reduction: Reduction = "mean"
    ) -> None:
        super().__init__(reduction)
        self.full, self.eps = full, eps

    def forward(self, x: torch.Tensor, target: torch.Tensor, var: torch.Tensor) -> torch.Tensor:
        return gaussian_nll_loss(x, target, var, self.full, self.eps, self.reduction)


class MarginRankingLoss(_Loss):
    def __init__(self, margin: float = 0.0, reduction: Reduction = "mean") -> None:
        super().__init__(reduction)
        self.margin = margin

    def forward(self, x1: torch.Tensor, x2: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return margin_ranking_loss(x1, x2, y, self.margin, self.reduction)


class HingeEmbeddingLoss(_Loss):
    def __init__(self, margin: float = 1.0, reduction: Reduction = "mean") -> None:
        super().__init__(reduction)
        self.margin = margin

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return hinge_embedding_loss(x, y, self.margin, self.reduction)


class MultiMarginLoss(_Loss):
    def __init__(self, p: int = 1, margin: float = 1.0, reduction: Reduction = "mean") -> None:
        super().__init__(reduction)
        self.p, self.margin = p, margin

    def forward(self, x: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return multi_margin_loss(x, target, self.p, self.margin, None, self.reduction)


class CosineEmbeddingLoss(_Loss):
    def __init__(self, margin: float = 0.0, reduction: Reduction = "mean") -> None:
        super().__init__(reduction)
        self.margin = margin

    def forward(self, x1: torch.Tensor, x2: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return cosine_embedding_loss(x1, x2, y, self.margin, self.reduction)


class TripletMarginLoss(_Loss):
    def __init__(
        self, margin: float = 1.0, p: float = 2.0, swap: bool = False, reduction: Reduction = "mean"
    ) -> None:
        super().__init__(reduction)
        self.margin, self.p, self.swap = margin, p, swap

    def forward(self, a: torch.Tensor, pos: torch.Tensor, neg: torch.Tensor) -> torch.Tensor:
        return triplet_margin_loss(
            a, pos, neg, self.margin, self.p, swap=self.swap, reduction=self.reduction
        )


class CTCLoss(_Loss):
    def __init__(
        self, blank: int = 0, reduction: Reduction = "mean", zero_infinity: bool = False
    ) -> None:
        super().__init__(reduction)
        self.blank, self.zero_infinity = blank, zero_infinity

    def forward(
        self,
        log_probs: torch.Tensor,
        targets: torch.Tensor,
        input_lengths: torch.Tensor,
        target_lengths: torch.Tensor,
    ) -> torch.Tensor:
        return ctc_loss(
            log_probs,
            targets,
            input_lengths,
            target_lengths,
            self.blank,
            self.reduction,
            self.zero_infinity,
        )


class TverskyLoss(_Loss):
    backend = "rust+torch"

    def __init__(
        self, alpha: float = 0.5, beta: float = 0.5, eps: float = 1.0, reduction: Reduction = "mean"
    ) -> None:
        super().__init__(reduction)
        self.alpha, self.beta, self.eps = alpha, beta, eps

    def forward(self, p: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return tversky_loss(p, t, self.alpha, self.beta, self.eps, self.reduction)


class DiceLoss(TverskyLoss):
    def __init__(self, eps: float = 1.0, reduction: Reduction = "mean") -> None:
        super().__init__(0.5, 0.5, eps, reduction)


class JaccardLoss(TverskyLoss):
    def __init__(self, eps: float = 1.0, reduction: Reduction = "mean") -> None:
        super().__init__(1.0, 1.0, eps, reduction)


IoULoss = JaccardLoss


class InfoNCELoss(nn.Module):
    backend = "rust+torch"

    def __init__(self, temperature: float = 0.1, normalize: bool = True) -> None:
        super().__init__()
        self.temperature, self.normalize = temperature, normalize

    def forward(self, query: torch.Tensor, key: torch.Tensor) -> torch.Tensor:
        return info_nce_loss(query, key, self.temperature, self.normalize)


class VICRegLoss(nn.Module):
    backend = "rust+torch"

    def __init__(
        self, sim_coeff: float = 25.0, std_coeff: float = 25.0, cov_coeff: float = 1.0
    ) -> None:
        super().__init__()
        self.sim_coeff, self.std_coeff, self.cov_coeff = sim_coeff, std_coeff, cov_coeff

    def forward(self, za: torch.Tensor, zb: torch.Tensor) -> torch.Tensor:
        return vicreg_loss(za, zb, self.sim_coeff, self.std_coeff, self.cov_coeff)


class BarlowTwinsLoss(nn.Module):
    backend = "rust+torch"

    def __init__(self, lambd: float = 0.0051) -> None:
        super().__init__()
        self.lambd = lambd

    def forward(self, za: torch.Tensor, zb: torch.Tensor) -> torch.Tensor:
        return barlow_twins_loss(za, zb, self.lambd)


class DINOLoss(nn.Module):
    """DINO loss with its centre as a buffer, updated after every forward pass in training mode."""

    backend = "rust+torch"
    center: torch.Tensor

    def __init__(
        self,
        out_dim: int,
        student_temp: float = 0.1,
        teacher_temp: float = 0.04,
        center_momentum: float = 0.9,
    ) -> None:
        super().__init__()
        self.student_temp, self.teacher_temp = student_temp, teacher_temp
        self.center_momentum = center_momentum
        self.register_buffer("center", torch.zeros(1, out_dim))

    def forward(self, student: torch.Tensor, teacher: torch.Tensor) -> torch.Tensor:
        loss = dino_loss(student, teacher, self.center, self.student_temp, self.teacher_temp)
        if self.training:
            self.center = dino_center_update(self.center, teacher, self.center_momentum)
        return loss
