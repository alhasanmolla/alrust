# SPDX-License-Identifier: MIT OR Apache-2.0
"""Sparsemax (Martins and Astudillo, 2016): a softmax whose outputs can be exactly zero.

``sparsemax(z)`` is the Euclidean projection of ``z`` onto the probability simplex along ``dim``:
``max(z - tau, 0)`` with ``tau`` chosen so that the result sums to one. PyTorch has no sparsemax;
:func:`sparsemax_torch` is the usual sort-based form, and the Rust kernel computes the same with
one sort per row, where :func:`alrust.router.use_rust_b2` allows it.

A row that contains NaN or ``+inf`` has no sparsemax: the Rust kernel returns NaN for that row.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
from torch.autograd.function import once_differentiable

from . import _raw
from .glu import route


def sparsemax_torch(z: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Sparsemax in PyTorch operations (sort, cumulative sum, threshold)."""
    z = z.movedim(dim, -1)
    s, _ = torch.sort(z, dim=-1, descending=True)
    k = torch.arange(1, z.shape[-1] + 1, device=z.device, dtype=z.dtype)
    cum = s.cumsum(-1)
    support = (1 + k * s) > cum
    k_z = support.sum(-1, keepdim=True)
    tau = (cum.gather(-1, k_z - 1) - 1) / k_z.to(z.dtype)
    return torch.clamp(z - tau, min=0).movedim(-1, dim)


class _SparsemaxFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, z: torch.Tensor) -> torch.Tensor:
        y = _raw.sparsemax_forward(_raw.plain(z))
        ctx.save_for_backward(y)
        return y

    @staticmethod
    @once_differentiable
    def backward(ctx: Any, g: torch.Tensor) -> torch.Tensor:
        (y,) = ctx.saved_tensors
        return _raw.sparsemax_backward(y, _raw.plain(g))


def sparsemax(z: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Sparsemax of ``z`` along ``dim``."""
    if z.dim() == 0:
        raise ValueError("sparsemax needs at least one dimension")
    dim = dim % z.dim()
    width = z.shape[dim]
    rows = z.numel() // max(width, 1)
    mode = route("sparsemax", z, rows, width)
    if mode == "torch" or z.numel() == 0:
        return sparsemax_torch(z, dim)
    last = dim == z.dim() - 1
    plain2d = last and z.dim() == 2
    moved = z if last else z.movedim(dim, -1)
    flat = z if plain2d else moved.reshape(-1, width)
    if mode == "copy_to_cpu":
        flat = flat.cpu()
    if torch.is_grad_enabled() and flat.requires_grad:
        y = _SparsemaxFn.apply(flat)
    else:
        y = _raw.sparsemax_forward(flat if _raw.direct(flat) else _raw.plain(flat))
    if mode == "copy_to_cpu":
        y = y.to(z.device)
    if plain2d:
        return y  # type: ignore[no-any-return]
    out: torch.Tensor = y.view(moved.shape)
    return out if last else out.movedim(-1, dim)


class Sparsemax(nn.Module):
    """Sparsemax along ``dim``, like :class:`torch.nn.Softmax` with exact zeros."""

    def __init__(self, dim: int = -1) -> None:
        super().__init__()
        self.dim = dim

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return sparsemax(z, self.dim)

    def extra_repr(self) -> str:
        return f"dim={self.dim}"
