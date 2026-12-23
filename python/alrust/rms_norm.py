# SPDX-License-Identifier: MIT OR Apache-2.0
"""RMSNorm (Zhang and Sennrich, 2019) in one Rust pass where that is faster.

:func:`rms_norm` has the signature of :func:`torch.nn.functional.rms_norm` and :class:`RMSNorm`
that of :class:`torch.nn.RMSNorm`: ``x / sqrt(mean(x**2) + eps) * weight`` over the trailing
``normalized_shape`` dimensions, with ``eps`` defaulting to ``torch.finfo(x.dtype).eps``.
PyTorch's CPU version is several separate operations; the Rust kernel reads each row twice and
writes it once. It runs only where :func:`alrust.router.use_rust_b2` allows it.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd.function import once_differentiable

from . import _raw
from .glu import route

Shape = int | Sequence[int] | torch.Size


def _shape(normalized_shape: Shape) -> tuple[int, ...]:
    return (normalized_shape,) if isinstance(normalized_shape, int) else tuple(normalized_shape)


class _RMSNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, weight: torch.Tensor | None, eps: float) -> torch.Tensor:
        x = _raw.plain(x)
        w = None if weight is None else _raw.plain(weight)
        y, r = _raw.rms_norm_forward(x, w, eps)
        ctx.save_for_backward(x, r, *(() if w is None else (w,)))
        ctx.weighted = w is not None
        return y

    @staticmethod
    @once_differentiable
    def backward(ctx: Any, g: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None, None]:
        x, r, *w = ctx.saved_tensors
        gx, gw = _raw.rms_norm_backward(x, w[0] if ctx.weighted else None, r, _raw.plain(g))
        return gx, gw, None


def rms_norm(
    x: torch.Tensor,
    normalized_shape: Shape,
    weight: torch.Tensor | None = None,
    eps: float | None = None,
) -> torch.Tensor:
    """RMSNorm over the trailing ``normalized_shape`` dimensions, as ``F.rms_norm``."""
    shape = _shape(normalized_shape)
    if tuple(x.shape[x.dim() - len(shape) :]) != shape or len(shape) > x.dim():
        raise ValueError(f"normalized_shape {shape} does not match the end of {tuple(x.shape)}")
    if weight is not None and tuple(weight.shape) != shape:
        raise ValueError(f"weight must have shape {shape}, got {tuple(weight.shape)}")
    width = math.prod(shape)
    rows = x.numel() // max(width, 1)
    tensors_ok = weight is None or (weight.dtype is x.dtype and weight.device == x.device)
    # The gate measured RMSNorm with a weight; without one it has a kind of its own, in no
    # routing table (DECISIONS.md, "Batch B2", rule 1).
    kind = "rms_norm" if weight is not None else "rms_norm_plain"
    mode = route(kind, x, rows, width, weight) if tensors_ok else "torch"
    if weight is not None and type(weight) not in (torch.Tensor, torch.nn.Parameter):
        mode = "torch"
    if mode == "torch" or x.numel() == 0:
        return F.rms_norm(x, shape, weight, eps)
    eps_v = torch.finfo(x.dtype).eps if eps is None else float(eps)
    plain2d = x.dim() == 2 and len(shape) == 1
    flat = x if plain2d else x.reshape(-1, width)
    w = None if weight is None else (weight if len(shape) == 1 else weight.reshape(width))
    if mode == "copy_to_cpu":
        flat, w = flat.cpu(), None if w is None else w.cpu()
    needs_grad = torch.is_grad_enabled() and (
        flat.requires_grad or (w is not None and w.requires_grad)
    )
    if needs_grad:
        y = _RMSNormFn.apply(flat, w, eps_v)
    else:
        flat = flat if _raw.direct(flat) else _raw.plain(flat)
        w = None if w is None else (w if _raw.direct(w) else _raw.plain(w))
        y = _raw.rms_norm_forward(flat, w, eps_v)[0]
    if mode == "copy_to_cpu":
        y = y.to(x.device)
    if plain2d:
        return y  # type: ignore[no-any-return]
    out: torch.Tensor = y.view(x.shape)
    return out


class RMSNorm(nn.Module):
    """Drop-in for :class:`torch.nn.RMSNorm`, same parameters and ``state_dict``."""

    def __init__(
        self,
        normalized_shape: Shape,
        eps: float | None = None,
        elementwise_affine: bool = True,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        self.normalized_shape = _shape(normalized_shape)
        self.eps = eps
        self.elementwise_affine = elementwise_affine
        self.weight: nn.Parameter | None
        if elementwise_affine:
            self.weight = nn.Parameter(
                torch.ones(self.normalized_shape, device=device, dtype=dtype)
            )
        else:
            self.register_parameter("weight", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return rms_norm(x, self.normalized_shape, self.weight, self.eps)

    def extra_repr(self) -> str:
        return (
            f"{self.normalized_shape}, eps={self.eps}, elementwise_affine={self.elementwise_affine}"
        )
