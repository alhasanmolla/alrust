# SPDX-License-Identifier: MIT OR Apache-2.0
"""B2 backfill: every remaining item of section 2.13, Rust against PyTorch.

Each case runs the alrust function twice: once with the Rust kernel forced on, once with it forced
off (PyTorch), and compares values and gradients with PyTorch's own operation or, for items
PyTorch does not have, an independent formula written here. ``gradcheck`` runs on the Rust path in
float64. A counter checks that the Rust kernel really ran.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

import alrust
from alrust import _b2x_routes, _raw, router
from alrust import activation as A
from alrust import loss as L
from alrust import norm as N

KERNELS = (
    "unary_forward",
    "unary_backward_from_output",
    "prelu_forward",
    "softmax_forward",
    "layer_norm_forward",
    "group_norm_forward",
    "batch_norm_train",
    "batch_norm_eval",
    "lrn",
    "weight_norm_forward",
    "spectral_norm_forward",
    "dropout_forward",
    "scale_rows",
    "point_loss_forward",
    "class_loss_forward",
    "tversky",
    "cosine_embedding",
    "triplet",
    "vicreg",
    "barlow_twins",
    "dino",
    "ctc",
)


class _Calls:
    count = 0


@pytest.fixture
def rust(monkeypatch: pytest.MonkeyPatch) -> Any:
    """``rust(True)`` forces the Rust kernels, ``rust(False)`` PyTorch; counts kernel calls."""
    for name in KERNELS:
        real = getattr(_raw, name)

        def counted(*args: Any, _real: Any = real, **kwargs: Any) -> Any:
            _Calls.count += 1
            return _real(*args, **kwargs)

        monkeypatch.setattr(_raw, name, counted)

    def force(on: bool) -> None:
        monkeypatch.setattr(router, "use_rust_b2", lambda *_: on)
        _Calls.count = 0

    return force


def _r(*shape: int, dtype: torch.dtype = torch.float64, scale: float = 1.0) -> torch.Tensor:
    return (torch.randn(*shape, dtype=dtype) * scale).requires_grad_()


def _p(*shape: int, dtype: torch.dtype = torch.float64) -> torch.Tensor:
    return (torch.rand(*shape, dtype=dtype) * 0.9 + 0.05).requires_grad_()


def _bits(*shape: int, dtype: torch.dtype = torch.float64) -> torch.Tensor:
    return torch.randint(0, 2, shape).to(dtype)


def _sign(n: int, dtype: torch.dtype = torch.float64) -> torch.Tensor:
    return torch.randint(0, 2, (n,)).to(dtype) * 2 - 1


def _focal_ref(x: torch.Tensor, t: torch.Tensor, gamma: float) -> torch.Tensor:
    logp = torch.log_softmax(x, -1).gather(-1, t.unsqueeze(-1)).squeeze(-1)
    return (-((1 - logp.exp()) ** gamma) * logp).mean()


def _sigmoid_focal_ref(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    p = torch.sigmoid(x)
    ce = F.binary_cross_entropy_with_logits(x, y, reduction="none")
    pt = p * y + (1 - p) * (1 - y)
    return ((0.25 * y + 0.75 * (1 - y)) * ce * (1 - pt) ** 2).sum()


def _tversky_ref(p: torch.Tensor, t: torch.Tensor, a: float, b: float, eps: float) -> torch.Tensor:
    pf, tf = p.reshape(p.shape[0], -1), t.reshape(t.shape[0], -1)
    tp = (pf * tf).sum(1)
    return (
        1 - (tp + eps) / (tp + a * (pf * (1 - tf)).sum(1) + b * ((1 - pf) * tf).sum(1) + eps)
    ).mean()


def _offdiag(m: torch.Tensor) -> torch.Tensor:
    return m - torch.diag(torch.diagonal(m))


def _vicreg_ref(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    n, d = a.shape
    inv = ((a - b) ** 2).mean()
    total = 25 * inv
    for z in (a, b):
        c = z - z.mean(0)
        std = torch.sqrt(c.var(0) + 1e-4)
        total = total + 25 * torch.relu(1 - std).mean() / 2
        cov = c.T @ c / (n - 1)
        total = total + (_offdiag(cov) ** 2).sum() / d
    return total


def _barlow_ref(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    za = (a - a.mean(0)) / torch.sqrt(a.var(0, unbiased=False) + 1e-5)
    zb = (b - b.mean(0)) / torch.sqrt(b.var(0, unbiased=False) + 1e-5)
    c = za.T @ zb / a.shape[0]
    return ((torch.diagonal(c) - 1) ** 2).sum() + 0.0051 * (_offdiag(c) ** 2).sum()


def _dino_ref(s: torch.Tensor, t: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    tp = torch.softmax((t - c) / 0.04, -1)
    lp = torch.log_softmax(s / 0.1, -1)
    total, pairs = s.new_zeros(()), 0
    for i in range(t.shape[0]):
        for j in range(s.shape[0]):
            if i != j:
                total = total - (tp[i] * lp[j]).sum(-1).mean()
                pairs += 1
    return total / pairs


def _ctc_inputs(dtype: torch.dtype) -> tuple[Any, ...]:
    t, n, c = 12, 3, 5
    lp = torch.randn(t, n, c, dtype=dtype).log_softmax(-1).detach().requires_grad_()
    targets = torch.tensor([[1, 2, 2, 0], [3, 1, 0, 0], [4, 4, 1, 3]])
    return lp, targets, torch.tensor([12, 9, 11]), torch.tensor([3, 2, 4])


# name: (inputs for a dtype, alrust function, independent reference)
Case = tuple[
    Callable[[torch.dtype], tuple[Any, ...]],
    Callable[..., torch.Tensor],
    Callable[..., torch.Tensor],
]


def _act(fn: Callable[..., torch.Tensor], ref: Callable[..., torch.Tensor]) -> Case:
    return (lambda d: (_r(6, 37, dtype=d, scale=3.0),), fn, ref)


CASES: dict[str, Case] = {
    "ReLU": _act(A.relu, F.relu),
    "LeakyReLU": _act(lambda x: A.leaky_relu(x, 0.2), lambda x: F.leaky_relu(x, 0.2)),
    "ELU": _act(lambda x: A.elu(x, 1.3), lambda x: F.elu(x, 1.3)),
    "SELU": _act(A.selu, F.selu),
    "CELU": _act(lambda x: A.celu(x, 0.7), lambda x: F.celu(x, 0.7)),
    "Hardswish": _act(A.hardswish, F.hardswish),
    "Hardsigmoid": _act(A.hardsigmoid, F.hardsigmoid),
    "Softplus": _act(lambda x: A.softplus(x, 2.0, 5.0), lambda x: F.softplus(x, 2.0, 5.0)),
    "Softsign": _act(A.softsign, F.softsign),
    "Tanh": _act(A.tanh, torch.tanh),
    "Sigmoid": _act(A.sigmoid, torch.sigmoid),
    "LogSigmoid": _act(A.logsigmoid, F.logsigmoid),
    "PReLU": (lambda d: (_r(4, 5, 6, dtype=d), _r(5, dtype=d, scale=0.3)), A.prelu, F.prelu),
    "PReLU one slope": (lambda d: (_r(4, 5, 6, dtype=d), _r(1, dtype=d)), A.prelu, F.prelu),
    "Softmax": (
        lambda d: (_r(3, 4, 9, dtype=d, scale=2.0),),
        A.softmax,
        lambda x: torch.softmax(x, -1),
    ),
    "Softmax dim 1": (
        lambda d: (_r(3, 4, 9, dtype=d),),
        lambda x: A.softmax(x, 1),
        lambda x: torch.softmax(x, 1),
    ),
    "LogSoftmax": (
        lambda d: (_r(5, 11, dtype=d, scale=2.0),),
        A.log_softmax,
        lambda x: torch.log_softmax(x, -1),
    ),
    "Gumbel-Softmax": (
        lambda d: (_r(5, 7, dtype=d), -torch.empty(5, 7, dtype=d).exponential_().log()),
        lambda x, g: A.gumbel_softmax(x, 0.5, False, -1, g),
        lambda x, g: torch.softmax((x + g) / 0.5, -1),
    ),
    "LayerNorm": (
        lambda d: (_r(6, 10, dtype=d, scale=2.0), _r(10, dtype=d), _r(10, dtype=d)),
        lambda x, w, b: N.layer_norm(x, 10, w, b),
        lambda x, w, b: F.layer_norm(x, (10,), w, b),
    ),
    "LayerNorm 2-D shape": (
        lambda d: (_r(3, 4, 5, dtype=d), _r(4, 5, dtype=d)),
        lambda x, w: N.layer_norm(x, (4, 5), w),
        lambda x, w: F.layer_norm(x, (4, 5), w),
    ),
    "GroupNorm": (
        lambda d: (_r(3, 6, 7, dtype=d), _r(6, dtype=d), _r(6, dtype=d)),
        lambda x, w, b: N.group_norm(x, 3, w, b),
        lambda x, w, b: F.group_norm(x, 3, w, b),
    ),
    "InstanceNorm": (
        lambda d: (_r(3, 4, 5, 2, dtype=d), _r(4, dtype=d), _r(4, dtype=d)),
        lambda x, w, b: N.instance_norm(x, weight=w, bias=b),
        lambda x, w, b: F.instance_norm(x, weight=w, bias=b),
    ),
    "BatchNorm train": (
        lambda d: (_r(8, 4, 5, dtype=d, scale=2.0), _r(4, dtype=d), _r(4, dtype=d)),
        lambda x, w, b: N.batch_norm(x, None, None, w, b, True),
        lambda x, w, b: F.batch_norm(x, None, None, w, b, True),
    ),
    "BatchNorm eval": (
        lambda d: (_r(8, 4, dtype=d), _r(4, dtype=d), _r(4, dtype=d)),
        lambda x, w, b: N.batch_norm(
            x, torch.arange(4.0, dtype=x.dtype), torch.arange(1.0, 5.0, dtype=x.dtype), w, b, False
        ),
        lambda x, w, b: F.batch_norm(
            x, torch.arange(4.0, dtype=x.dtype), torch.arange(1.0, 5.0, dtype=x.dtype), w, b, False
        ),
    ),
    "BatchNorm train 1-D": (
        lambda d: (_r(19, 5, dtype=d, scale=2.0) + 3, _r(5, dtype=d), _r(5, dtype=d)),
        lambda x, w, b: N.batch_norm(x, None, None, w, b, True),
        lambda x, w, b: F.batch_norm(x, None, None, w, b, True),
    ),
    "LocalResponseNorm": (
        lambda d: (_r(2, 7, 5, dtype=d, scale=3.0),),
        lambda x: N.local_response_norm(x, 3, 0.1, 0.75, 1.0),
        lambda x: F.local_response_norm(x, 3, 0.1, 0.75, 1.0),
    ),
    "LocalResponseNorm even size": (
        lambda d: (_r(2, 6, 3, 2, dtype=d, scale=3.0),),
        lambda x: N.local_response_norm(x, 4, 0.2, 0.5, 2.0),
        lambda x: F.local_response_norm(x, 4, 0.2, 0.5, 2.0),
    ),
    "WeightNorm": (
        lambda d: (_r(5, 3, 4, dtype=d), _p(5, 1, 1, dtype=d)),
        lambda v, g: N.weight_norm_weight(v, g, 0),
        lambda v, g: torch._weight_norm(v, g, 0),
    ),
    "MSE": (lambda d: (_r(7, 9, dtype=d), _r(7, 9, dtype=d)), L.mse_loss, F.mse_loss),
    "MSE sum": (
        lambda d: (_r(7, 9, dtype=d), _r(7, 9, dtype=d)),
        lambda x, y: L.mse_loss(x, y, "sum"),
        lambda x, y: F.mse_loss(x, y, reduction="sum"),
    ),
    "L1": (lambda d: (_r(7, 9, dtype=d), _r(7, 9, dtype=d)), L.l1_loss, F.l1_loss),
    "SmoothL1": (
        lambda d: (_r(7, 9, dtype=d), _r(7, 9, dtype=d)),
        lambda x, y: L.smooth_l1_loss(x, y, beta=0.5),
        lambda x, y: F.smooth_l1_loss(x, y, beta=0.5),
    ),
    "Huber": (
        lambda d: (_r(7, 9, dtype=d), _r(7, 9, dtype=d)),
        lambda x, y: L.huber_loss(x, y, delta=0.7),
        lambda x, y: F.huber_loss(x, y, delta=0.7),
    ),
    "BCE": (
        lambda d: (_p(6, 8, dtype=d), _bits(6, 8, dtype=d)),
        L.binary_cross_entropy,
        F.binary_cross_entropy,
    ),
    "BCEWithLogits": (
        lambda d: (_r(6, 8, dtype=d, scale=3.0), _bits(6, 8, dtype=d)),
        L.binary_cross_entropy_with_logits,
        F.binary_cross_entropy_with_logits,
    ),
    "MultiLabelSoftMargin": (
        lambda d: (_r(6, 8, dtype=d), _bits(6, 8, dtype=d)),
        L.multilabel_soft_margin_loss,
        F.multilabel_soft_margin_loss,
    ),
    "Quantile/Pinball": (
        lambda d: (_r(7, 9, dtype=d), _r(7, 9, dtype=d)),
        lambda p, y: L.quantile_loss(p, y, 0.3),
        lambda p, y: torch.maximum(0.3 * (y - p), -0.7 * (y - p)).mean(),
    ),
    "KL": (
        lambda d: (
            _r(5, 6, dtype=d).log_softmax(-1).detach().requires_grad_(),
            torch.rand(5, 6, dtype=d).softmax(-1),
        ),
        lambda x, t: L.kl_div(x, t, "batchmean"),
        lambda x, t: F.kl_div(x, t, reduction="batchmean"),
    ),
    "KL log target": (
        lambda d: (_r(5, 6, dtype=d), torch.rand(5, 6, dtype=d).log_softmax(-1)),
        lambda x, t: L.kl_div(x, t, "sum", True),
        lambda x, t: F.kl_div(x, t, reduction="sum", log_target=True),
    ),
    "PoissonNLL": (
        lambda d: (_r(6, 5, dtype=d), torch.rand(6, 5, dtype=d) * 4),
        L.poisson_nll_loss,
        F.poisson_nll_loss,
    ),
    "PoissonNLL rate input": (
        lambda d: (_p(6, 5, dtype=d), torch.rand(6, 5, dtype=d) * 4),
        lambda x, t: L.poisson_nll_loss(x, t, log_input=False),
        lambda x, t: F.poisson_nll_loss(x, t, log_input=False),
    ),
    "GaussianNLL": (
        lambda d: (_r(6, 5, dtype=d), _r(6, 5, dtype=d), _p(6, 5, dtype=d)),
        L.gaussian_nll_loss,
        F.gaussian_nll_loss,
    ),
    "GaussianNLL full": (
        lambda d: (_r(6, 5, dtype=d), _r(6, 5, dtype=d), _p(6, 5, dtype=d)),
        lambda x, t, v: L.gaussian_nll_loss(x, t, v, full=True, reduction="sum"),
        lambda x, t, v: F.gaussian_nll_loss(x, t, v, full=True, reduction="sum"),
    ),
    "Margin": (
        lambda d: (_r(30, dtype=d), _r(30, dtype=d), _sign(30, d)),
        lambda a, b, y: L.margin_ranking_loss(a, b, y, 0.3),
        lambda a, b, y: F.margin_ranking_loss(a, b, y, 0.3),
    ),
    "Hinge": (
        lambda d: (_r(30, dtype=d), _sign(30, d)),
        lambda x, y: L.hinge_embedding_loss(x, y, 0.8),
        lambda x, y: F.hinge_embedding_loss(x, y, 0.8),
    ),
    "SigmoidFocal": (
        lambda d: (_r(6, 7, dtype=d, scale=2.0), _bits(6, 7, dtype=d)),
        lambda x, y: L.sigmoid_focal_loss(x, y, reduction="sum"),
        _sigmoid_focal_ref,
    ),
    "CrossEntropy": (
        lambda d: (_r(9, 6, dtype=d, scale=2.0), torch.randint(0, 6, (9,))),
        L.cross_entropy,
        F.cross_entropy,
    ),
    "CrossEntropy smoothing sum": (
        lambda d: (_r(9, 6, dtype=d, scale=2.0), torch.randint(0, 6, (9,))),
        lambda x, t: L.cross_entropy(x, t, reduction="sum", label_smoothing=0.1),
        lambda x, t: F.cross_entropy(x, t, reduction="sum", label_smoothing=0.1),
    ),
    "NLL": (
        lambda d: (
            _r(9, 6, dtype=d).log_softmax(-1).detach().requires_grad_(),
            torch.randint(0, 6, (9,)),
        ),
        L.nll_loss,
        F.nll_loss,
    ),
    "Focal": (
        lambda d: (_r(9, 6, dtype=d, scale=2.0), torch.randint(0, 6, (9,))),
        lambda x, t: L.focal_loss(x, t, 2.0),
        lambda x, t: _focal_ref(x, t, 2.0),
    ),
    "MultiMargin": (
        lambda d: (_r(9, 6, dtype=d), torch.randint(0, 6, (9,))),
        lambda x, t: L.multi_margin_loss(x, t, 1, 0.5),
        lambda x, t: F.multi_margin_loss(x, t, 1, 0.5),
    ),
    "MultiMargin p=2": (
        lambda d: (_r(9, 6, dtype=d), torch.randint(0, 6, (9,))),
        lambda x, t: L.multi_margin_loss(x, t, 2, 1.0, reduction="sum"),
        lambda x, t: F.multi_margin_loss(x, t, 2, 1.0, reduction="sum"),
    ),
    "CosineEmbedding": (
        lambda d: (_r(8, 5, dtype=d), _r(8, 5, dtype=d), _sign(8, d)),
        lambda a, b, y: L.cosine_embedding_loss(a, b, y, 0.1),
        lambda a, b, y: F.cosine_embedding_loss(a, b, y, 0.1),
    ),
    "Triplet": (
        lambda d: (_r(8, 5, dtype=d), _r(8, 5, dtype=d), _r(8, 5, dtype=d)),
        lambda a, p, n: L.triplet_margin_loss(a, p, n, 1.0),
        lambda a, p, n: F.triplet_margin_loss(a, p, n, 1.0),
    ),
    "Triplet swap": (
        lambda d: (_r(8, 5, dtype=d), _r(8, 5, dtype=d), _r(8, 5, dtype=d)),
        lambda a, p, n: L.triplet_margin_loss(a, p, n, 2.0, swap=True, reduction="sum"),
        lambda a, p, n: F.triplet_margin_loss(a, p, n, 2.0, swap=True, reduction="sum"),
    ),
    "CTC from logits": (
        lambda d: (_ctc_inputs(d)[0].detach().requires_grad_(), *_ctc_inputs(d)[1:]),
        lambda z, t, il, tl: L.ctc_loss(torch.log_softmax(z, -1), t, il, tl),
        lambda z, t, il, tl: F.ctc_loss(torch.log_softmax(z, -1), t, il, tl),
    ),
    "CTC": (
        _ctc_inputs,
        lambda lp, t, il, tl: L.ctc_loss(lp, t, il, tl),
        lambda lp, t, il, tl: F.ctc_loss(lp, t, il, tl),
    ),
    "CTC sum": (
        _ctc_inputs,
        lambda lp, t, il, tl: L.ctc_loss(lp, t, il, tl, reduction="sum"),
        lambda lp, t, il, tl: F.ctc_loss(lp, t, il, tl, reduction="sum"),
    ),
    "Dice": (
        lambda d: (_p(4, 3, 5, dtype=d), _bits(4, 3, 5, dtype=d)),
        L.dice_loss,
        lambda p, t: _tversky_ref(p, t, 0.5, 0.5, 1.0),
    ),
    "IoU/Jaccard": (
        lambda d: (_p(4, 15, dtype=d), _bits(4, 15, dtype=d)),
        L.jaccard_loss,
        lambda p, t: _tversky_ref(p, t, 1.0, 1.0, 1.0),
    ),
    "Tversky": (
        lambda d: (_p(4, 15, dtype=d), _bits(4, 15, dtype=d)),
        lambda p, t: L.tversky_loss(p, t, 0.3, 0.7, 0.5),
        lambda p, t: _tversky_ref(p, t, 0.3, 0.7, 0.5),
    ),
    "InfoNCE": (
        lambda d: (_r(6, 4, dtype=d), _r(6, 4, dtype=d)),
        L.info_nce_loss,
        lambda q, k: F.cross_entropy(
            F.normalize(q, dim=1) @ F.normalize(k, dim=1).T / 0.1, torch.arange(6)
        ),
    ),
    "VICReg": (lambda d: (_r(9, 5, dtype=d), _r(9, 5, dtype=d)), L.vicreg_loss, _vicreg_ref),
    "Barlow Twins": (
        lambda d: (_r(9, 5, dtype=d), _r(9, 5, dtype=d)),
        L.barlow_twins_loss,
        _barlow_ref,
    ),
    "DINO": (
        lambda d: (
            _r(3, 4, 6, dtype=d),
            torch.randn(2, 4, 6, dtype=d),
            torch.randn(1, 6, dtype=d) * 0.1,
        ),
        L.dino_loss,
        _dino_ref,
    ),
}


def _floats(args: tuple[Any, ...]) -> list[torch.Tensor]:
    return [a for a in args if isinstance(a, torch.Tensor) and a.requires_grad]


def _run(
    fn: Callable[..., torch.Tensor], args: tuple[Any, ...]
) -> tuple[torch.Tensor, list[torch.Tensor]]:
    leaves = _floats(args)
    out = fn(*args)
    gen = torch.Generator().manual_seed(7)
    # drawn in float64 and rounded, so float32 and float64 runs get the same output gradient
    g = (
        torch.randn(out.shape, generator=gen, dtype=torch.float64).to(out.dtype)
        if out.dim()
        else torch.tensor(1.7, dtype=out.dtype)
    )
    grads = torch.autograd.grad(out, leaves, g, allow_unused=True) if leaves else ()
    return out.detach(), [
        torch.zeros_like(a) if gr is None else gr for a, gr in zip(leaves, grads, strict=True)
    ]


def _fresh(args: tuple[Any, ...]) -> tuple[Any, ...]:
    return tuple(
        a.detach().clone().requires_grad_(a.requires_grad) if isinstance(a, torch.Tensor) else a
        for a in args
    )


@pytest.mark.parametrize("name", list(CASES))
@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_parity(rust: Any, name: str, dtype: torch.dtype) -> None:
    torch.manual_seed(hash(name) % 1000)
    make, fn, ref = CASES[name]
    args = make(dtype)
    rust(True)
    out, grads = _run(fn, _fresh(args))
    assert _Calls.count >= 1, f"{name}: the Rust kernel did not run"
    want, want_grads = _run(ref, _fresh(args))
    rust(False)
    torch_out, torch_grads = _run(fn, _fresh(args))
    assert _Calls.count == 0, f"{name}: Rust ran while switched off"
    atol, rtol = (1e-10, 1e-9) if dtype is torch.float64 else (2e-5, 2e-4)
    torch.testing.assert_close(out, want, atol=atol, rtol=rtol)
    torch.testing.assert_close(torch_out, want, atol=atol, rtol=rtol)
    for got, exp, tg in zip(grads, want_grads, torch_grads, strict=True):
        torch.testing.assert_close(got, exp, atol=atol, rtol=rtol)
        torch.testing.assert_close(tg, exp, atol=atol, rtol=rtol)


# PyTorch's CTC gradient is taken with respect to the logits behind log_softmax (as is alrust's,
# to match it), so finite differences are checked through log_softmax ("CTC from logits").
GRADCHECK = [
    n
    for n in CASES
    if n
    not in (
        "CTC",
        "CTC sum",
        "ReLU",
        "LeakyReLU",
        "Hardswish",
        "Hardsigmoid",
        "L1",
        "SmoothL1",
        "Huber",
        "Quantile/Pinball",
        "Margin",
        "Hinge",
        "MultiMargin",
        "MultiMargin p=2",
        "Triplet",
        "Triplet swap",
        "PReLU",
        "PReLU one slope",
    )
]


@pytest.mark.parametrize("name", GRADCHECK)
def test_gradcheck(rust: Any, name: str) -> None:
    """Finite differences against the Rust gradients (smooth items; kinks are covered above)."""
    torch.manual_seed(1)
    make, fn, _ = CASES[name]
    args = make(torch.float64)
    rust(True)
    leaves = _floats(args)
    pos = [i for i, a in enumerate(args) if isinstance(a, torch.Tensor) and a.requires_grad]

    def f(*ts: torch.Tensor) -> torch.Tensor:
        full = list(args)
        for i, t in zip(pos, ts, strict=True):
            full[i] = t
        return fn(*full)

    assert torch.autograd.gradcheck(
        f, tuple(a.detach().requires_grad_() for a in leaves), atol=1e-6
    )


@pytest.mark.parametrize("name", ["tanh", "sigmoid"])
def test_tanh_and_sigmoid_gradients_use_the_output(
    rust: Any, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    """Like PyTorch, the gradient comes from the saved output; the input path is not called."""
    rust(True)
    from_input: list[str] = []
    real = _raw.unary_backward

    def spy(kind: str, *args: Any, **kwargs: Any) -> torch.Tensor:
        from_input.append(kind)
        return real(kind, *args, **kwargs)

    monkeypatch.setattr(_raw, "unary_backward", spy)
    x = _r(40, 33, dtype=torch.float32, scale=3.0)
    fn = A.tanh if name == "tanh" else A.sigmoid
    (g,) = torch.autograd.grad(fn(x).sum(), x)
    ref = torch.tanh if name == "tanh" else torch.sigmoid
    (want,) = torch.autograd.grad(ref(x).sum(), x)
    torch.testing.assert_close(g, want, atol=2e-6, rtol=2e-5)
    assert from_input == []


# Shapes past the kernels' parallel thresholds (2**14 to 2**15 values) and with widths that are
# not multiples of 8, so the threaded tasks, the 8-lane loops and their scalar tails all run.
BIG: dict[str, Case] = {
    "Tanh": (lambda d: (_r(300, 257, dtype=d, scale=3.0),), A.tanh, torch.tanh),
    "Softplus": (
        lambda d: (_r(300, 257, dtype=d, scale=3.0),),
        lambda x: A.softplus(x, 2.0, 5.0),
        lambda x: F.softplus(x, 2.0, 5.0),
    ),
    "LogSigmoid": (lambda d: (_r(300, 257, dtype=d, scale=8.0),), A.logsigmoid, F.logsigmoid),
    "Sigmoid": (lambda d: (_r(300, 257, dtype=d, scale=4.0),), A.sigmoid, torch.sigmoid),
    "Softmax": (
        lambda d: (_r(300, 257, dtype=d, scale=3.0),),
        A.softmax,
        lambda x: torch.softmax(x, -1),
    ),
    "LogSoftmax wide": (
        lambda d: (_r(5, 9001, dtype=d, scale=3.0),),
        A.log_softmax,
        lambda x: torch.log_softmax(x, -1),
    ),
    "LayerNorm": (
        lambda d: ((_r(300, 257, dtype=d) + 50).detach().requires_grad_(), _r(257, dtype=d)),
        lambda x, w: N.layer_norm(x, 257, w, w),
        lambda x, w: F.layer_norm(x, (257,), w, w),
    ),
    "LayerNorm large offset": (
        lambda d: ((_r(5, 23, dtype=d) + 300).detach().requires_grad_(), _r(23, dtype=d)),
        lambda x, w: N.layer_norm(x, 23, w),
        lambda x, w: F.layer_norm(x, (23,), w),
    ),
    "GroupNorm": (
        lambda d: (_r(16, 8, 33, 17, dtype=d), _r(8, dtype=d), _r(8, dtype=d)),
        lambda x, w, b: N.group_norm(x, 4, w, b),
        lambda x, w, b: F.group_norm(x, 4, w, b),
    ),
    "BatchNorm train 1-D": (
        lambda d: (_r(700, 61, dtype=d, scale=2.0) + 3, _r(61, dtype=d), _r(61, dtype=d)),
        lambda x, w, b: N.batch_norm(x, None, None, w, b, True),
        lambda x, w, b: F.batch_norm(x, None, None, w, b, True),
    ),
    "BatchNorm train wide": (
        lambda d: (_r(600, 257, dtype=d, scale=2.0) + 3, _r(257, dtype=d), _r(257, dtype=d)),
        lambda x, w, b: N.batch_norm(x, None, None, w, b, True),
        lambda x, w, b: F.batch_norm(x, None, None, w, b, True),
    ),
    "BatchNorm train": (
        lambda d: (_r(16, 8, 33, 17, dtype=d) - 2, _r(8, dtype=d), _r(8, dtype=d)),
        lambda x, w, b: N.batch_norm(x, None, None, w, b, True),
        lambda x, w, b: F.batch_norm(x, None, None, w, b, True),
    ),
    "MSE": (lambda d: (_r(300, 257, dtype=d), _r(300, 257, dtype=d)), L.mse_loss, F.mse_loss),
    "Huber": (
        lambda d: (_r(300, 257, dtype=d), _r(300, 257, dtype=d)),
        lambda x, y: L.huber_loss(x, y, delta=0.7),
        lambda x, y: F.huber_loss(x, y, delta=0.7),
    ),
    "BCEWithLogits": (
        lambda d: (_r(300, 257, dtype=d, scale=3.0), _bits(300, 257, dtype=d)),
        L.binary_cross_entropy_with_logits,
        F.binary_cross_entropy_with_logits,
    ),
    "CrossEntropy smoothing": (
        lambda d: (_r(700, 97, dtype=d, scale=2.0), torch.randint(0, 97, (700,))),
        lambda x, t: L.cross_entropy(x, t, label_smoothing=0.1),
        lambda x, t: F.cross_entropy(x, t, label_smoothing=0.1),
    ),
    "Focal": (
        lambda d: (_r(700, 97, dtype=d, scale=2.0), torch.randint(0, 97, (700,))),
        lambda x, t: L.focal_loss(x, t, 2.0),
        lambda x, t: _focal_ref(x, t, 2.0),
    ),
    "MultiMargin": (
        lambda d: (_r(700, 97, dtype=d), torch.randint(0, 97, (700,))),
        lambda x, t: L.multi_margin_loss(x, t, 1, 0.5),
        lambda x, t: F.multi_margin_loss(x, t, 1, 0.5),
    ),
    "DINO": (
        lambda d: (
            _r(4, 300, 65, dtype=d),
            torch.randn(2, 300, 65, dtype=d),
            torch.randn(1, 65, dtype=d) * 0.1,
        ),
        L.dino_loss,
        _dino_ref,
    ),
}


@pytest.mark.parametrize("name", list(BIG))
@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_large_shapes(rust: Any, name: str, dtype: torch.dtype) -> None:
    """The threaded and vector paths against PyTorch in float64 (the float32 inputs widened)."""
    torch.manual_seed(hash(name) % 1000)
    make, fn, ref = BIG[name]
    args = make(dtype)
    rust(True)
    out, grads = _run(fn, _fresh(args))
    assert _Calls.count >= 1, f"{name}: the Rust kernel did not run"
    wide = tuple(
        a.detach().double().requires_grad_(a.requires_grad)
        if isinstance(a, torch.Tensor) and a.is_floating_point()
        else a
        for a in args
    )
    want, want_grads = _run(ref, wide)
    rel = 1e-9 if dtype is torch.float64 else 5e-4
    for got, exp in zip([out, *grads], [want, *want_grads], strict=True):
        scale = float(exp.abs().max()) if exp.numel() else 1.0
        torch.testing.assert_close(got.double(), exp, atol=rel * scale * 0.1, rtol=rel)


def test_routing_follows_the_gate(monkeypatch: pytest.MonkeyPatch) -> None:
    """DECISIONS.md, "B2 backfill, routing": AVX2 and float32 only, open points only, nothing
    outside the measured range, cells halfway (log scale) between measured values."""
    assert frozenset({"AVX2"}) == router.B2X_CAPABILITIES
    monkeypatch.setattr(torch.backends.cpu, "get_cpu_capability", lambda: "AVX2")
    table = _b2x_routes.TABLE
    opened = 0
    for (kind, training), (rs, ws, open_points) in table.items():
        for r in rs:
            for w in ws:
                want = (r, w) in open_points
                opened += want
                assert router.use_rust_b2(kind, r, w, torch.float32, training) is want
                assert not router.use_rust_b2(kind, r, w, torch.float64, training)
        # outside the measured range: PyTorch
        assert not router.use_rust_b2(kind, rs[-1] + 1, ws[-1], torch.float32, training)
        assert not router.use_rust_b2(kind, rs[0], ws[-1] * 2, torch.float32, training)
        if rs[0] > 1:
            assert not router.use_rust_b2(kind, rs[0] - 1, ws[0], torch.float32, training)
    assert opened > 0
    # a cell ends halfway in log scale: 1 and 256 meet at 16
    assert router._measured_cell(15, (1, 256, 4096)) == 1
    assert router._measured_cell(16, (1, 256, 4096)) == 256
    assert router._measured_cell(1023, (1, 256, 4096)) == 256
    assert router._measured_cell(1024, (1, 256, 4096)) == 4096
    assert router._measured_cell(4097, (1, 256, 4096)) is None
    # an operation the gate never reached stays in PyTorch
    assert not router.use_rust_b2("huber", 1, 65536, torch.float32, False)
    for cap in ("AVX512", "DEFAULT"):
        monkeypatch.setattr(torch.backends.cpu, "get_cpu_capability", lambda c=cap: c)
        assert not any(
            router.use_rust_b2(k, rs[0], ws[0], torch.float32, t)
            for (k, t), (rs, ws, _) in table.items()
        )


def test_the_dino_gate_rows_go_to_rust(monkeypatch: pytest.MonkeyPatch) -> None:
    """DINO passed 11 of 12 gate rows; through the module those shapes now ask Rust."""
    monkeypatch.setattr(torch.backends.cpu, "get_cpu_capability", lambda: "AVX2")
    asked: list[bool] = []
    real = router.use_rust_b2

    def spy(*a: Any) -> bool:
        asked.append(real(*a))
        return asked[-1]

    monkeypatch.setattr(router, "use_rust_b2", spy)
    s = torch.randn(2, 256, 4096)
    t = torch.randn(2, 256, 4096)
    L.dino_loss(s, t, torch.zeros(1, 4096))
    assert asked == [True]


def test_parameters_with_gradients_make_training_calls(monkeypatch: pytest.MonkeyPatch) -> None:
    """A norm straight on the data, or a loss whose second input needs a gradient: the first
    tensor needs none, but the backward pass runs, so the router is asked for training."""
    asked: list[tuple[str, bool]] = []

    def spy(kind: str, rows: int, width: int, dtype: torch.dtype, training: bool) -> bool:
        asked.append((kind, training))
        return False

    monkeypatch.setattr(router, "use_rust_b2", spy)
    x = torch.randn(4, 3, 8)
    w = torch.ones(3, requires_grad=True)
    b = torch.zeros(3, requires_grad=True)
    N.group_norm(x, 3, w, b)
    N.batch_norm(x, None, None, w, b, True)
    N.layer_norm(torch.randn(4, 8), 8, torch.ones(8, requires_grad=True))
    A.prelu(torch.randn(4, 3), torch.full((3,), 0.25, requires_grad=True))
    L.cosine_embedding_loss(torch.randn(4, 8), torch.randn(4, 8, requires_grad=True), torch.ones(4))
    with torch.no_grad():
        N.layer_norm(torch.randn(4, 8), 8, torch.ones(8, requires_grad=True))
    assert asked == [
        ("group_norm", True),
        ("batch_norm", True),
        ("layer_norm", True),
        ("prelu", True),
        ("cosine_embedding", True),
        ("layer_norm", False),
    ]


def test_nan_and_inf_follow_pytorch(rust: Any) -> None:
    x = torch.tensor(
        [[float("nan"), 1.0, -2.0], [float("inf"), 0.0, 1.0], [-1.0, -float("inf"), 3.0]]
    )
    rust(True)
    for fn, ref in (
        (A.relu, F.relu),
        (A.sigmoid, torch.sigmoid),
        (A.elu, F.elu),
        (A.softsign, F.softsign),
        (A.softmax, lambda t: torch.softmax(t, -1)),
        (A.log_softmax, lambda t: torch.log_softmax(t, -1)),
    ):
        torch.testing.assert_close(fn(x), ref(x), equal_nan=True)


def test_batch_norm_updates_running_statistics(rust: Any) -> None:
    torch.manual_seed(0)
    ours, theirs = N.BatchNorm2d(3), nn.BatchNorm2d(3)
    x = torch.randn(4, 3, 5, 5) * 3 + 1
    rust(True)
    for _ in range(3):
        y = ours(x)
        assert _Calls.count >= 1
        torch.testing.assert_close(y, theirs(x), atol=2e-5, rtol=1e-4)
    torch.testing.assert_close(ours.running_mean, theirs.running_mean)
    torch.testing.assert_close(ours.running_var, theirs.running_var)
    assert ours.num_batches_tracked is not None and int(ours.num_batches_tracked) == 3
    ours.eval(), theirs.eval()
    torch.testing.assert_close(ours(x), theirs(x), atol=2e-5, rtol=1e-4)
    assert set(ours.state_dict()) == set(theirs.state_dict())


def test_spectral_norm_matches_pytorch(rust: Any) -> None:
    torch.manual_seed(0)
    a: Any = nn.Linear(6, 5).double()
    b: Any = nn.Linear(6, 5).double()
    b.load_state_dict(a.state_dict())
    alrust.norm.spectral_norm(a)
    nn.utils.parametrizations.spectral_norm(b)
    a.parametrizations.weight[0]._u.copy_(b.parametrizations.weight[0]._u)
    a.parametrizations.weight[0]._v.copy_(b.parametrizations.weight[0]._v)
    x = torch.randn(4, 6, dtype=torch.float64)
    rust(True)
    for _ in range(3):
        ya, yb = a(x), b(x)
        torch.testing.assert_close(ya, yb)
        ga = torch.autograd.grad(ya.sum(), a.parametrizations.weight.original)[0]
        gb = torch.autograd.grad(yb.sum(), b.parametrizations.weight.original)[0]
        torch.testing.assert_close(ga, gb)
    assert _Calls.count >= 3
    torch.testing.assert_close(a.parametrizations.weight[0]._u, b.parametrizations.weight[0]._u)
    assert set(a.state_dict()) == set(b.state_dict())


def test_weight_norm_module_matches_pytorch(rust: Any) -> None:
    torch.manual_seed(0)
    a, b = nn.Linear(6, 5).double(), nn.Linear(6, 5).double()
    b.load_state_dict(a.state_dict())
    alrust.norm.weight_norm(a)
    nn.utils.parametrizations.weight_norm(b)
    assert set(a.state_dict()) == set(b.state_dict())
    rust(True)
    x = torch.randn(4, 6, dtype=torch.float64)
    torch.testing.assert_close(a(x), b(x))
    assert _Calls.count >= 1


def test_dropout_mask_and_gradient(rust: Any) -> None:
    x = torch.randn(200, 300, requires_grad=True)
    rust(True)
    torch.manual_seed(0)
    y = N.dropout(x, 0.3)
    assert _Calls.count == 1
    kept = y != 0
    assert abs(kept.float().mean().item() - 0.7) < 0.01
    torch.testing.assert_close(y[kept], x.detach()[kept] / 0.7)
    (g,) = torch.autograd.grad(y.sum(), x)
    torch.testing.assert_close(g, kept.float() / 0.7)
    torch.manual_seed(0)
    assert torch.equal(N.dropout(x.detach(), 0.3), y.detach())  # repeatable under manual_seed


@pytest.mark.parametrize(
    "fn",
    [
        lambda x: N.drop_path(x, 0.4, True),
        lambda x: N.stochastic_depth(x, 0.4, "row"),
        lambda x: N.stochastic_depth(x, 0.4, "batch"),
    ],
)
def test_drop_path_same_mask_as_pytorch_path(
    rust: Any, fn: Callable[[torch.Tensor], torch.Tensor]
) -> None:
    x = torch.randn(16, 3, 4, requires_grad=True)
    rust(True)
    torch.manual_seed(3)
    y = fn(x)
    assert _Calls.count >= 1
    rust(False)
    torch.manual_seed(3)
    torch.testing.assert_close(y, fn(x))


def test_ctc_zero_infinity(rust: Any) -> None:
    lp = torch.randn(3, 2, 4, dtype=torch.float64).log_softmax(-1).requires_grad_()
    targets = torch.tensor([[1, 2, 3, 1], [1, 1, 0, 0]])
    il, tl = torch.tensor([3, 3]), torch.tensor([4, 2])  # the first cannot be aligned
    rust(True)
    out, grads = _run(lambda t: L.ctc_loss(t, targets, il, tl, zero_infinity=True), (lp,))
    want, want_grads = _run(lambda t: F.ctc_loss(t, targets, il, tl, zero_infinity=True), (lp,))
    torch.testing.assert_close(out, want)
    torch.testing.assert_close(grads[0], want_grads[0])


def test_modules_report_backend() -> None:
    mods = [
        A.ReLU(),
        A.Softmax(),
        N.LayerNorm(4),
        N.BatchNorm1d(4),
        N.GroupNorm(2, 4),
        N.Dropout(),
        L.MSELoss(),
        L.CrossEntropyLoss(),
        L.CTCLoss(),
        L.DINOLoss(4),
        L.DiceLoss(),
    ]
    assert all(m.backend == "rust+torch" for m in mods)


def test_layer_norm_module_state_dict_matches() -> None:
    assert set(N.LayerNorm(5).state_dict()) == set(nn.LayerNorm(5).state_dict())
    assert repr(N.LayerNorm(5)).split("(", 1)[1] == repr(nn.LayerNorm(5)).split("(", 1)[1]
