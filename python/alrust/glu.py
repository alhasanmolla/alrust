# SPDX-License-Identifier: MIT OR Apache-2.0
"""Gated linear units: GLU, SwiGLU, GeGLU and ReGLU, in one Rust pass where that is faster.

Each function splits its input in two halves ``a`` and ``b`` along ``dim`` (as ``torch.chunk``)
and returns ``a * act(b)``, with the activation on the second half as in
:func:`torch.nn.functional.glu`: sigmoid for :func:`glu`, SiLU for :func:`swiglu`, GELU for
:func:`geglu` and ReLU for :func:`reglu`. Code that applies the activation to the first half
gives the same result with the two halves of the projection swapped. These are the activations
only; the projections around them in a transformer MLP stay ``nn.Linear`` layers.

The Rust kernel runs only where :func:`alrust.router.use_rust_b2` allows it (``float32`` on CPUs
that passed the B2 speed gate); everywhere else the same PyTorch code as below runs. Results agree
up to rounding.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd.function import once_differentiable

from . import _raw, router
from ._device import resolve_device_mode

GeluApprox = Literal["none", "tanh"]


def route(kind: str, x: torch.Tensor, rows: int, width: int, *others: torch.Tensor | None) -> str:
    """``"rust"``, ``"copy_to_cpu"`` or ``"torch"`` for a B2 operation on ``x``.

    ``others`` are the operation's other tensors (a weight, a second input): if any of them
    needs a gradient, the call is a training call even when ``x`` needs none, as for a
    normalization layer applied straight to the data."""
    mode = "rust" if x.is_cpu else resolve_device_mode((x,), kind)[0]
    if mode == "fallback" or x.dtype not in (torch.float32, torch.float64):
        return "torch"
    if type(x) not in (torch.Tensor, torch.nn.Parameter):
        return "torch"  # FakeTensor, functorch wrappers and other subclasses
    training = torch.is_grad_enabled() and any(
        t.requires_grad for t in (x, *others) if t is not None
    )
    if not router.use_rust_b2(kind, rows, width, x.dtype, training):
        return "torch"
    return mode


def _torch_glu(kind: str, x: torch.Tensor, dim: int) -> torch.Tensor:
    if kind == "glu":
        return F.glu(x, dim)
    a, b = x.chunk(2, dim)
    act: dict[str, Callable[[torch.Tensor], torch.Tensor]] = {
        "swiglu": F.silu,
        "geglu": F.gelu,
        "geglu_tanh": lambda t: F.gelu(t, approximate="tanh"),
        "reglu": F.relu,
    }
    return a * act[kind](b)


class _GluFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, kind: str) -> torch.Tensor:
        x = _raw.plain(x)
        ctx.save_for_backward(x)
        ctx.kind = kind
        return _raw.glu_forward(kind, x)

    @staticmethod
    @once_differentiable
    def backward(ctx: Any, g: torch.Tensor) -> tuple[torch.Tensor, None]:
        (x,) = ctx.saved_tensors
        return _raw.glu_backward(ctx.kind, x, _raw.plain(g)), None


def gated(kind: str, x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """``a * act(b)`` with ``a, b = x.chunk(2, dim)``; ``kind`` names the activation:
    ``"glu"``, ``"swiglu"``, ``"geglu"``, ``"geglu_tanh"`` or ``"reglu"``."""
    if kind not in ("glu", "swiglu", "geglu", "geglu_tanh", "reglu"):
        raise ValueError(f"unknown gated linear unit {kind!r}")
    if x.dim() == 0:
        raise ValueError("gated linear units need at least one dimension")
    dim = dim % x.dim()
    if x.shape[dim] % 2:
        raise ValueError(f"dimension {dim} of size {x.shape[dim]} cannot be split in two halves")
    width = x.shape[dim] // 2
    rows = x.numel() // max(x.shape[dim], 1)
    mode = route(kind, x, rows, width)
    if mode == "torch" or x.numel() == 0:
        return _torch_glu(kind, x, dim)
    last = dim == x.dim() - 1
    plain2d = last and x.dim() == 2
    moved = x if last else x.movedim(dim, -1)
    lead = moved.shape[:-1]
    flat = x if plain2d else moved.reshape(-1, 2 * width)
    if mode == "copy_to_cpu":
        flat = flat.cpu()
    if torch.is_grad_enabled() and flat.requires_grad:
        y = _GluFn.apply(flat, kind)
    else:
        y = _raw.glu_forward(kind, flat if _raw.direct(flat) else _raw.plain(flat))
    if mode == "copy_to_cpu":
        y = y.to(x.device)
    if plain2d:
        return y  # type: ignore[no-any-return]
    out: torch.Tensor = y.view(*lead, width)
    return out if last else out.movedim(-1, dim)


def glu(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """``a * sigmoid(b)``, as :func:`torch.nn.functional.glu`."""
    return gated("glu", x, dim)


def swiglu(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """``a * silu(b)``: SwiGLU (Shazeer, 2020), activation on the second half."""
    return gated("swiglu", x, dim)


def geglu(x: torch.Tensor, dim: int = -1, approximate: GeluApprox = "none") -> torch.Tensor:
    """``a * gelu(b)``; ``approximate="tanh"`` uses the tanh form of GELU."""
    if approximate not in ("none", "tanh"):
        raise ValueError(f"approximate must be 'none' or 'tanh', got {approximate!r}")
    return gated("geglu" if approximate == "none" else "geglu_tanh", x, dim)


def reglu(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """``a * relu(b)``."""
    return gated("reglu", x, dim)


class _Gated(nn.Module):
    kind = "glu"

    def __init__(self, dim: int = -1) -> None:
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return gated(self.kind, x, self.dim)

    def extra_repr(self) -> str:
        return f"dim={self.dim}"


class GLU(_Gated):
    """Drop-in for :class:`torch.nn.GLU`: ``a * sigmoid(b)``."""

    kind = "glu"


class SwiGLU(_Gated):
    """``a * silu(b)`` along ``dim``."""

    kind = "swiglu"


class ReGLU(_Gated):
    """``a * relu(b)`` along ``dim``."""

    kind = "reglu"


class GeGLU(_Gated):
    """``a * gelu(b)`` along ``dim``; ``approximate="tanh"`` for the tanh form."""

    def __init__(self, dim: int = -1, approximate: GeluApprox = "none") -> None:
        super().__init__(dim)
        if approximate not in ("none", "tanh"):
            raise ValueError(f"approximate must be 'none' or 'tanh', got {approximate!r}")
        self.approximate = approximate
        self.kind = "geglu" if approximate == "none" else "geglu_tanh"

    def extra_repr(self) -> str:
        return f"dim={self.dim}, approximate={self.approximate!r}"
