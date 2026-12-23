# SPDX-License-Identifier: MIT OR Apache-2.0
"""Batch B2 backfill: the element-wise activations and the softmax family of section 2.13.

Every function here takes and returns ``torch.Tensor`` with the same arguments and results as its
PyTorch counterpart. Each has a Rust kernel (``unary.rs``, ``softmax.rs``), which runs where
:func:`alrust.router.use_rust_b2` allows it (``float32`` on a CPU that passed the gate; no CPU
until the gate has run on the reference machine); everywhere else, and on other devices, the
PyTorch operation runs. Module classes report ``backend = "rust+torch"`` for this.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd.function import once_differentiable

from . import _raw
from .glu import route

# --- element-wise activations: one Rust kernel for all of them --------------------------------


_FROM_OUTPUT = frozenset({"tanh", "sigmoid"})


class _UnaryFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, kind: str, p0: float, p1: float) -> torch.Tensor:
        x = _raw.plain(x)
        y = _raw.unary_forward(kind, x, p0, p1)
        # Tanh and Sigmoid keep their output, as PyTorch does: the gradient from it needs no exp.
        ctx.from_output = kind in _FROM_OUTPUT
        ctx.save_for_backward(y if ctx.from_output else x)
        ctx.kind, ctx.p0, ctx.p1 = kind, p0, p1
        return y

    @staticmethod
    @once_differentiable
    def backward(ctx: Any, g: torch.Tensor) -> tuple[torch.Tensor | None, None, None, None]:
        (saved,) = ctx.saved_tensors
        if ctx.from_output:
            return _raw.unary_backward_from_output(ctx.kind, saved, _raw.plain(g)), None, None, None
        return _raw.unary_backward(ctx.kind, saved, _raw.plain(g), ctx.p0, ctx.p1), None, None, None


def _unary(
    kind: str,
    x: torch.Tensor,
    p0: float,
    p1: float,
    torch_fn: Callable[[torch.Tensor], torch.Tensor],
) -> torch.Tensor:
    if x.numel() == 0 or route(kind, x, 1, x.numel()) != "rust":
        return torch_fn(x)
    if torch.is_grad_enabled() and x.requires_grad:
        out: torch.Tensor = _UnaryFn.apply(x, kind, p0, p1)
        return out
    return _raw.unary_forward(kind, _raw.plain(x), p0, p1)


def relu(x: torch.Tensor) -> torch.Tensor:
    """``max(x, 0)``; same as :func:`torch.nn.functional.relu`."""
    return _unary("relu", x, 0.0, 0.0, F.relu)


def leaky_relu(x: torch.Tensor, negative_slope: float = 0.01) -> torch.Tensor:
    return _unary("leaky_relu", x, negative_slope, 0.0, lambda t: F.leaky_relu(t, negative_slope))


def elu(x: torch.Tensor, alpha: float = 1.0) -> torch.Tensor:
    return _unary("elu", x, alpha, 0.0, lambda t: F.elu(t, alpha))


def selu(x: torch.Tensor) -> torch.Tensor:
    return _unary("selu", x, 0.0, 0.0, F.selu)


def celu(x: torch.Tensor, alpha: float = 1.0) -> torch.Tensor:
    if alpha == 0:
        return F.celu(x, alpha)
    return _unary("celu", x, alpha, 0.0, lambda t: F.celu(t, alpha))


def hardswish(x: torch.Tensor) -> torch.Tensor:
    return _unary("hardswish", x, 0.0, 0.0, F.hardswish)


def hardsigmoid(x: torch.Tensor) -> torch.Tensor:
    return _unary("hardsigmoid", x, 0.0, 0.0, F.hardsigmoid)


def softplus(x: torch.Tensor, beta: float = 1.0, threshold: float = 20.0) -> torch.Tensor:
    if beta == 0:
        return F.softplus(x, beta, threshold)
    return _unary("softplus", x, beta, threshold, lambda t: F.softplus(t, beta, threshold))


def softsign(x: torch.Tensor) -> torch.Tensor:
    return _unary("softsign", x, 0.0, 0.0, F.softsign)


def tanh(x: torch.Tensor) -> torch.Tensor:
    return _unary("tanh", x, 0.0, 0.0, torch.tanh)


def sigmoid(x: torch.Tensor) -> torch.Tensor:
    return _unary("sigmoid", x, 0.0, 0.0, torch.sigmoid)


def logsigmoid(x: torch.Tensor) -> torch.Tensor:
    return _unary("logsigmoid", x, 0.0, 0.0, F.logsigmoid)


class _PReLUFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any, x: torch.Tensor, w: torch.Tensor, shape: tuple[int, int, int]
    ) -> torch.Tensor:
        x, w = _raw.plain(x), _raw.plain(w)
        ctx.save_for_backward(x, w)
        ctx.shape = shape
        return _raw.prelu_forward(x, w, shape)

    @staticmethod
    @once_differentiable
    def backward(
        ctx: Any, g: torch.Tensor
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, None]:
        x, w = ctx.saved_tensors
        gx, gw = _raw.prelu_backward(x, w, _raw.plain(g), ctx.shape)
        return gx, gw, None


def prelu(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """PReLU with one learned slope, or one per channel (dimension 1)."""
    nw = weight.numel()
    channels = int(x.shape[1]) if x.dim() >= 2 else 1
    ok = (
        x.numel() > 0
        and weight.dim() <= 1
        and (nw == 1 or (x.dim() >= 2 and nw == channels))
        and weight.dtype == x.dtype
        and weight.device == x.device
        and type(weight) in (torch.Tensor, nn.Parameter)
    )
    if not ok or route("prelu", x, 1, x.numel(), weight) != "rust":
        return F.prelu(x, weight)
    outer = int(x.shape[0]) if x.dim() >= 2 else 1
    inner = x.numel() // max(outer * channels, 1)
    shape = (outer, channels, inner)
    if torch.is_grad_enabled() and (x.requires_grad or weight.requires_grad):
        out: torch.Tensor = _PReLUFn.apply(x, weight.reshape(nw), shape)
        return out
    return _raw.prelu_forward(_raw.plain(x), _raw.plain(weight).reshape(nw), shape)


# --- softmax family: a Rust row kernel where the router allows it -------------------------------


class _RowSoftmaxFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, log: bool, scale: float) -> torch.Tensor:
        y = _raw.softmax_forward(_raw.plain(x), log, scale)
        ctx.save_for_backward(y)
        ctx.log, ctx.scale = log, scale
        return y

    @staticmethod
    @once_differentiable
    def backward(ctx: Any, g: torch.Tensor) -> tuple[torch.Tensor, None, None]:
        (y,) = ctx.saved_tensors
        return _raw.softmax_backward(y, _raw.plain(g), ctx.log, ctx.scale), None, None


def _rows(x: torch.Tensor, dim: int) -> tuple[int, int, int]:
    if x.dim() == 0:
        raise ValueError("softmax needs at least one dimension")
    dim = dim % x.dim()
    width = x.shape[dim]
    return dim, x.numel() // max(width, 1), width


def _row_op(kind: str, x: torch.Tensor, dim: int, log: bool, scale: float) -> torch.Tensor | None:
    """The Rust row kernel on ``x * scale`` along ``dim``, or ``None`` where PyTorch should run."""
    dim, rows, width = _rows(x, dim)
    if x.numel() == 0:
        return None
    mode = route(kind, x, rows, width)
    if mode == "torch":
        return None
    last = dim == x.dim() - 1
    moved = x if last else x.movedim(dim, -1)
    flat = moved.reshape(-1, width)
    if mode == "copy_to_cpu":
        flat = flat.cpu()
    if torch.is_grad_enabled() and flat.requires_grad:
        y = _RowSoftmaxFn.apply(flat, log, scale)
    else:
        y = _raw.softmax_forward(flat if _raw.direct(flat) else _raw.plain(flat), log, scale)
    if mode == "copy_to_cpu":
        y = y.to(x.device)
    out: torch.Tensor = y.view(moved.shape)
    return out if last else out.movedim(-1, dim)


def softmax(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Softmax along ``dim``; same as :func:`torch.softmax`."""
    y = _row_op("softmax", x, dim, False, 1.0)
    return F.softmax(x, dim) if y is None else y


def log_softmax(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Log-softmax along ``dim``; same as :func:`torch.log_softmax`."""
    y = _row_op("log_softmax", x, dim, True, 1.0)
    return F.log_softmax(x, dim) if y is None else y


def gumbel_softmax(
    logits: torch.Tensor,
    tau: float = 1.0,
    hard: bool = False,
    dim: int = -1,
    noise: torch.Tensor | None = None,
) -> torch.Tensor:
    """Gumbel-softmax (Jang et al., 2017) like :func:`torch.nn.functional.gumbel_softmax`.

    ``noise`` takes Gumbel(0, 1) samples of the same shape (drawn here when ``None``), so that a
    result can be reproduced. With ``hard=True`` the forward value is one-hot and the gradient is
    that of the soft sample (straight-through).
    """
    if tau <= 0:
        raise ValueError("tau must be positive")
    if noise is None:
        noise = -torch.empty_like(logits).exponential_().log()
    elif noise.shape != logits.shape:
        raise ValueError("noise must have the shape of logits")
    z = logits + noise
    y = _row_op("gumbel_softmax", z, dim, False, 1.0 / tau)
    soft = F.softmax(z / tau, dim) if y is None else y
    if not hard:
        return soft
    index = soft.argmax(dim, keepdim=True)
    one_hot = torch.zeros_like(soft).scatter_(dim, index, 1.0)
    return one_hot - soft.detach() + soft


# --- modules -------------------------------------------------------------------------------------


class _Act(nn.Module):
    backend = "rust+torch"

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # pragma: no cover - overridden
        raise NotImplementedError


class ReLU(_Act):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return relu(x)


class LeakyReLU(_Act):
    def __init__(self, negative_slope: float = 0.01) -> None:
        super().__init__()
        self.negative_slope = negative_slope

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return leaky_relu(x, self.negative_slope)

    def extra_repr(self) -> str:
        return f"negative_slope={self.negative_slope}"


class PReLU(_Act):
    """Same parameter name (``weight``) and initial value as :class:`torch.nn.PReLU`."""

    def __init__(self, num_parameters: int = 1, init: float = 0.25) -> None:
        super().__init__()
        self.num_parameters = num_parameters
        self.weight = nn.Parameter(torch.full((num_parameters,), init))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return prelu(x, self.weight)

    def extra_repr(self) -> str:
        return f"num_parameters={self.num_parameters}"


class ELU(_Act):
    def __init__(self, alpha: float = 1.0) -> None:
        super().__init__()
        self.alpha = alpha

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return elu(x, self.alpha)


class SELU(_Act):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return selu(x)


class CELU(_Act):
    def __init__(self, alpha: float = 1.0) -> None:
        super().__init__()
        self.alpha = alpha

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return celu(x, self.alpha)


class Hardswish(_Act):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return hardswish(x)


class Hardsigmoid(_Act):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return hardsigmoid(x)


class Softplus(_Act):
    def __init__(self, beta: float = 1.0, threshold: float = 20.0) -> None:
        super().__init__()
        self.beta, self.threshold = beta, threshold

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return softplus(x, self.beta, self.threshold)


class Softsign(_Act):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return softsign(x)


class Tanh(_Act):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return tanh(x)


class Sigmoid(_Act):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return sigmoid(x)


class LogSigmoid(_Act):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return logsigmoid(x)


class Softmax(_Act):
    def __init__(self, dim: int = -1) -> None:
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return softmax(x, self.dim)

    def extra_repr(self) -> str:
        return f"dim={self.dim}"


class LogSoftmax(Softmax):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return log_softmax(x, self.dim)


class GumbelSoftmax(_Act):
    def __init__(self, tau: float = 1.0, hard: bool = False, dim: int = -1) -> None:
        super().__init__()
        self.tau, self.hard, self.dim = tau, hard, dim

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        return gumbel_softmax(logits, self.tau, self.hard, self.dim)

    def extra_repr(self) -> str:
        return f"tau={self.tau}, hard={self.hard}, dim={self.dim}"
