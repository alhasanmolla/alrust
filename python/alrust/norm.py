# SPDX-License-Identifier: MIT OR Apache-2.0
"""Batch B2 backfill: the normalizations and dropout variants of section 2.13.

LayerNorm, BatchNorm, GroupNorm, InstanceNorm and LocalResponseNorm keep PyTorch's arguments,
parameters and buffers (``weight``, ``bias``, ``running_mean``, ``running_var``), so a
``state_dict`` moves between the two. WeightNorm and SpectralNorm are re-parametrizations of
another module's weight, as in :mod:`torch.nn.utils.parametrizations`. DropPath and stochastic
depth follow ``timm`` and ``torchvision.ops.stochastic_depth``.

Every item has a Rust kernel (``norms.rs``, ``spectral.rs``, ``dropout.rs``) that runs where
:func:`alrust.router.use_rust_b2` allows it; elsewhere PyTorch's operation runs. Module classes
report ``backend = "rust+torch"``.
"""

from __future__ import annotations

from typing import Any, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd.function import once_differentiable

from . import _raw
from .glu import route

# --- LayerNorm: a Rust row kernel where the router allows --------------------------------------


class _LayerNormFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any, x: torch.Tensor, w: torch.Tensor | None, b: torch.Tensor | None, eps: float
    ) -> torch.Tensor:
        y, mean, rstd = _raw.layer_norm_forward(
            _raw.plain(x),
            None if w is None else _raw.plain(w),
            None if b is None else _raw.plain(b),
            eps,
        )
        ctx.save_for_backward(x, w, mean, rstd)
        ctx.has_b = b is not None
        return y

    @staticmethod
    @once_differentiable
    def backward(ctx: Any, g: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
        x, w, mean, rstd = ctx.saved_tensors
        need = ctx.needs_input_grad
        gx, gw, gb = _raw.layer_norm_backward(
            _raw.plain(x),
            None if w is None else _raw.plain(w),
            mean,
            rstd,
            _raw.plain(g),
            need[1] and w is not None,
            need[2] and ctx.has_b,
        )
        return gx, gw, gb, None


def layer_norm(
    x: torch.Tensor,
    normalized_shape: int | tuple[int, ...] | list[int],
    weight: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    eps: float = 1e-5,
) -> torch.Tensor:
    """Same as :func:`torch.nn.functional.layer_norm`."""
    shape = (normalized_shape,) if isinstance(normalized_shape, int) else tuple(normalized_shape)
    width = 1
    for s in shape:
        width *= s
    ok = (
        len(shape) >= 1
        and x.dim() >= len(shape)
        and tuple(x.shape[-len(shape) :]) == shape
        and x.numel() > 0
        and all(p is None or (p.dtype == x.dtype and p.device == x.device) for p in (weight, bias))
    )
    if ok and route("layer_norm", x, x.numel() // width, width, weight, bias) == "rust":
        flat = x.reshape(-1, width)
        w = None if weight is None else weight.reshape(width)
        b = None if bias is None else bias.reshape(width)
        needs = torch.is_grad_enabled() and any(
            t is not None and t.requires_grad for t in (x, weight, bias)
        )
        if needs:
            y = _LayerNormFn.apply(flat, w, b, eps)
        else:
            y = _raw.layer_norm_forward(
                _raw.plain(flat),
                None if w is None else _raw.plain(w),
                None if b is None else _raw.plain(b),
                eps,
            )[0]
        out: torch.Tensor = y.view(x.shape)
        return out
    return F.layer_norm(x, shape, weight, bias, eps)


class LayerNorm(nn.LayerNorm):
    """Drop-in :class:`torch.nn.LayerNorm` (a subclass): same parameters, state and repr."""

    backend = "rust+torch"

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)


# --- GroupNorm, InstanceNorm, BatchNorm, LocalResponseNorm: Rust kernels -----------------------


def _ncs_view(x: torch.Tensor) -> tuple[int, int, int] | None:
    if x.dim() < 2:
        return None
    n, c = int(x.shape[0]), int(x.shape[1])
    return n, c, x.numel() // max(n * c, 1)


def _same(x: torch.Tensor, *ps: torch.Tensor | None) -> bool:
    return all(
        p is None
        or (p.dtype == x.dtype and p.device == x.device and type(p) in (torch.Tensor, nn.Parameter))
        for p in ps
    )


class _GroupNormFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        w: torch.Tensor | None,
        b: torch.Tensor | None,
        groups: int,
        eps: float,
    ) -> torch.Tensor:
        x = _raw.plain(x)
        w = None if w is None else _raw.plain(w)
        b = None if b is None else _raw.plain(b)
        y, mean, rstd = _raw.group_norm_forward(x, groups, w, b, eps)
        ctx.save_for_backward(x, w, mean, rstd)
        ctx.groups, ctx.has_b = groups, b is not None
        return y

    @staticmethod
    @once_differentiable
    def backward(ctx: Any, g: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
        x, w, mean, rstd = ctx.saved_tensors
        need = ctx.needs_input_grad
        gx, gw, gb = _raw.group_norm_backward(
            x, ctx.groups, w, mean, rstd, _raw.plain(g), need[1], need[2] and ctx.has_b
        )
        return gx, gw, gb, None, None


def group_norm(
    x: torch.Tensor,
    num_groups: int,
    weight: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    eps: float = 1e-5,
) -> torch.Tensor:
    """Same as :func:`torch.nn.functional.group_norm`."""
    shape = _ncs_view(x)
    ok = (
        shape is not None
        and x.numel() > 0
        and num_groups > 0
        and shape[1] % num_groups == 0
        and _same(x, weight, bias)
        and all(p is None or p.numel() == shape[1] for p in (weight, bias))
    )
    if (
        not ok
        or shape is None
        or route(
            "group_norm",
            x,
            shape[0] * num_groups,
            x.numel() // (shape[0] * num_groups),
            weight,
            bias,
        )
        != "rust"
    ):
        return F.group_norm(x, num_groups, weight, bias, eps)
    x3 = x.reshape(shape)
    w = None if weight is None else weight.reshape(-1)
    b = None if bias is None else bias.reshape(-1)
    if torch.is_grad_enabled() and any(
        t is not None and t.requires_grad for t in (x, weight, bias)
    ):
        y: torch.Tensor = _GroupNormFn.apply(x3, w, b, num_groups, eps)
    else:
        pw = None if w is None else _raw.plain(w)
        pb = None if b is None else _raw.plain(b)
        y = _raw.group_norm_forward(_raw.plain(x3), num_groups, pw, pb, eps)[0]
    return y.view(x.shape)


def instance_norm(
    x: torch.Tensor,
    running_mean: torch.Tensor | None = None,
    running_var: torch.Tensor | None = None,
    weight: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    use_input_stats: bool = True,
    momentum: float = 0.1,
    eps: float = 1e-5,
) -> torch.Tensor:
    """Same as :func:`torch.nn.functional.instance_norm`. Without running statistics it is
    GroupNorm with one group per channel, which the Rust kernel computes."""
    if use_input_stats and running_mean is None and running_var is None and x.dim() >= 3:
        return group_norm(x, int(x.shape[1]), weight, bias, eps)
    return F.instance_norm(
        x, running_mean, running_var, weight, bias, use_input_stats, momentum, eps
    )


class _BatchNormFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        w: torch.Tensor | None,
        b: torch.Tensor | None,
        rm: torch.Tensor | None,
        rv: torch.Tensor | None,
        training: bool,
        momentum: float,
        eps: float,
    ) -> torch.Tensor:
        x = _raw.plain(x)
        w = None if w is None else _raw.plain(w)
        b = None if b is None else _raw.plain(b)
        if training:
            y, mean, invstd = _raw.batch_norm_train(x, w, b, rm, rv, eps, momentum)
        else:
            assert rm is not None and rv is not None
            mean, invstd = rm.clone(), torch.rsqrt(rv + eps)
            y = _raw.batch_norm_eval(x, w, b, mean, invstd)
        ctx.save_for_backward(x, w, mean, invstd)
        ctx.training, ctx.has_b = training, b is not None
        return y

    @staticmethod
    @once_differentiable
    def backward(ctx: Any, g: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
        x, w, mean, invstd = ctx.saved_tensors
        need = ctx.needs_input_grad
        gx, gw, gb = _raw.batch_norm_backward(
            x, w, mean, invstd, _raw.plain(g), ctx.training, need[1], need[2] and ctx.has_b
        )
        return gx, gw, gb, None, None, None, None, None


def batch_norm(
    x: torch.Tensor,
    running_mean: torch.Tensor | None,
    running_var: torch.Tensor | None,
    weight: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    training: bool = False,
    momentum: float = 0.1,
    eps: float = 1e-5,
) -> torch.Tensor:
    """Same as :func:`torch.nn.functional.batch_norm` (running statistics updated in place)."""
    shape = _ncs_view(x)
    stats_ok = all(
        t is None or (t.is_contiguous() and t.numel() == (shape[1] if shape else -1))
        for t in (running_mean, running_var)
    )
    ok = (
        shape is not None
        and x.numel() > 0
        and stats_ok
        and _same(x, weight, bias, running_mean, running_var)
        and all(p is None or p.numel() == shape[1] for p in (weight, bias))
        and (training or (running_mean is not None and running_var is not None))
        and (not training or shape[0] * shape[2] > 1)
    )
    if (
        not ok
        or shape is None
        or route("batch_norm", x, shape[1], x.numel() // shape[1], weight, bias) != "rust"
    ):
        return F.batch_norm(x, running_mean, running_var, weight, bias, training, momentum, eps)
    x3 = x.reshape(shape)
    w = None if weight is None else weight.reshape(-1)
    b = None if bias is None else bias.reshape(-1)
    if torch.is_grad_enabled() and any(
        t is not None and t.requires_grad for t in (x, weight, bias)
    ):
        y: torch.Tensor = _BatchNormFn.apply(
            x3, w, b, running_mean, running_var, training, momentum, eps
        )
        return y.view(x.shape)
    x3 = _raw.plain(x3)
    w = None if w is None else _raw.plain(w)
    b = None if b is None else _raw.plain(b)
    if training:
        y = _raw.batch_norm_train(x3, w, b, running_mean, running_var, eps, momentum)[0]
    else:
        assert running_mean is not None and running_var is not None
        y = _raw.batch_norm_eval(x3, w, b, running_mean, torch.rsqrt(running_var + eps))
    return y.view(x.shape)


class _LRNFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, size: int, a: float, b: float, k: float) -> torch.Tensor:
        x = _raw.plain(x)
        ctx.save_for_backward(x)
        ctx.args = (size, a, b, k)
        return _raw.lrn(x, size, a, b, k)

    @staticmethod
    @once_differentiable
    def backward(ctx: Any, g: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
        (x,) = ctx.saved_tensors
        size, a, b, k = ctx.args
        return _raw.lrn(x, size, a, b, k, g=_raw.plain(g)), None, None, None, None


def local_response_norm(
    x: torch.Tensor, size: int, alpha: float = 1e-4, beta: float = 0.75, k: float = 1.0
) -> torch.Tensor:
    """Same as :func:`torch.nn.functional.local_response_norm` (across channels)."""
    shape = _ncs_view(x) if x.dim() >= 3 else None
    if (
        shape is None
        or x.numel() == 0
        or size < 1
        or route("lrn", x, shape[0], x.numel() // shape[0]) != "rust"
    ):
        return F.local_response_norm(x, size, alpha, beta, k)
    x3 = x.reshape(shape)
    if torch.is_grad_enabled() and x.requires_grad:
        y: torch.Tensor = _LRNFn.apply(x3, size, alpha, beta, k)
    else:
        y = _raw.lrn(_raw.plain(x3), size, alpha, beta, k)
    return y.view(x.shape)


class BatchNorm1d(nn.BatchNorm1d):
    """:class:`torch.nn.BatchNorm1d` with alrust's kernel; same parameters and buffers."""

    backend = "rust+torch"

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _bn_forward(self, x)


class BatchNorm2d(nn.BatchNorm2d):
    backend = "rust+torch"

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _bn_forward(self, x)


class BatchNorm3d(nn.BatchNorm3d):
    backend = "rust+torch"

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _bn_forward(self, x)


def _bn_forward(m: nn.modules.batchnorm._BatchNorm, x: torch.Tensor) -> torch.Tensor:
    """``_BatchNorm.forward`` of PyTorch, with :func:`batch_norm` in place of ``F.batch_norm``."""
    m._check_input_dim(x)  # type: ignore[no-untyped-call]
    factor = 0.0 if m.momentum is None else m.momentum
    if m.training and m.track_running_stats and m.num_batches_tracked is not None:
        m.num_batches_tracked.add_(1)
        factor = 1.0 / float(m.num_batches_tracked) if m.momentum is None else m.momentum
    use_batch = m.training or (m.running_mean is None and m.running_var is None)
    rm = m.running_mean if not m.training or m.track_running_stats else None
    rv = m.running_var if not m.training or m.track_running_stats else None
    return batch_norm(x, rm, rv, m.weight, m.bias, use_batch, factor, m.eps)


class GroupNorm(nn.GroupNorm):
    backend = "rust+torch"

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return group_norm(x, self.num_groups, self.weight, self.bias, self.eps)


class _InstanceMixin:
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        m: Any = self
        if m.track_running_stats or x.dim() != m._get_no_batch_dim() + 1:
            out: torch.Tensor = nn.modules.instancenorm._InstanceNorm.forward(m, x)
            return out
        return instance_norm(x, None, None, m.weight, m.bias, True, m.momentum or 0.1, m.eps)


class InstanceNorm1d(_InstanceMixin, nn.InstanceNorm1d):
    backend = "rust+torch"


class InstanceNorm2d(_InstanceMixin, nn.InstanceNorm2d):
    backend = "rust+torch"


class InstanceNorm3d(_InstanceMixin, nn.InstanceNorm3d):
    backend = "rust+torch"


class LocalResponseNorm(nn.LocalResponseNorm):
    backend = "rust+torch"

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return local_response_norm(x, self.size, self.alpha, self.beta, self.k)


# --- re-parametrizations of a weight -------------------------------------------------------------


class _WeightNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, v: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        v, g = _raw.plain(v), _raw.plain(g)
        w, norms = _raw.weight_norm_forward(v, g)
        ctx.save_for_backward(v, g, norms)
        return w

    @staticmethod
    @once_differentiable
    def backward(ctx: Any, gw: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
        v, g, norms = ctx.saved_tensors
        gv, gg = _raw.weight_norm_backward(v, g, norms, _raw.plain(gw))
        return gv, gg


def weight_norm_weight(v: torch.Tensor, g: torch.Tensor, dim: int = 0) -> torch.Tensor:
    """``g * v / ||v||`` with the norm over every dimension except ``dim``, as
    ``torch._weight_norm``. Rust for ``dim = 0``."""
    ok = (
        dim == 0
        and v.dim() >= 1
        and v.numel() > 0
        and g.numel() == v.shape[0]
        and _same(v, g)
        and route("weight_norm", v, v.shape[0], v.numel() // v.shape[0], g) == "rust"
    )
    if not ok:
        return torch._weight_norm(v, g, dim)
    v2 = v.reshape(v.shape[0], -1)
    g1 = g.reshape(-1)
    if torch.is_grad_enabled() and (v.requires_grad or g.requires_grad):
        w: torch.Tensor = _WeightNormFn.apply(v2, g1)
    else:
        w = _raw.weight_norm_forward(_raw.plain(v2), _raw.plain(g1))[0]
    return w.view(v.shape)


class _WeightNorm(nn.Module):
    """Parametrization ``(g, v) -> g * v / ||v||`` with the parameter names of PyTorch's own
    (``original0`` = g, ``original1`` = v), so that ``state_dict`` keys match."""

    def __init__(self, dim: int | None = 0) -> None:
        super().__init__()
        self.dim = -1 if dim is None else dim

    def forward(self, weight_g: torch.Tensor, weight_v: torch.Tensor) -> torch.Tensor:
        return weight_norm_weight(weight_v, weight_g, self.dim)

    def right_inverse(self, weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return torch.norm_except_dim(weight, 2, self.dim), weight


def weight_norm(module: nn.Module, name: str = "weight", dim: int | None = 0) -> nn.Module:
    """Weight normalization (Salimans and Kingma, 2016): ``w = g * v / ||v||``, registered like
    :func:`torch.nn.utils.parametrizations.weight_norm` (same parameter names)."""
    nn.utils.parametrize.register_parametrization(module, name, _WeightNorm(dim), unsafe=True)
    return module


class _SpectralFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any, w: torch.Tensor, u: torch.Tensor, v: torch.Tensor, iters: int, eps: float
    ) -> torch.Tensor:
        w = _raw.plain(w)
        out, sigma = _raw.spectral_norm_forward(w, u, v, iters, eps)
        ctx.save_for_backward(w, u.clone(), v.clone())
        ctx.sigma = sigma
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx: Any, g: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
        w, u, v = ctx.saved_tensors
        return (
            _raw.spectral_norm_backward(w, u, v, ctx.sigma, _raw.plain(g)),
            None,
            None,
            None,
            None,
        )


def spectral_norm_weight(
    weight: torch.Tensor,
    u: torch.Tensor,
    v: torch.Tensor,
    n_power_iterations: int = 1,
    eps: float = 1e-12,
) -> torch.Tensor:
    """``W / sigma`` for a ``(rows, cols)`` weight after ``n_power_iterations`` steps of power
    iteration that update ``u`` (rows) and ``v`` (cols) in place, as one training step of
    PyTorch's spectral-norm parametrization (``u`` and ``v`` get no gradient)."""
    ok = (
        weight.dim() == 2
        and weight.numel() > 0
        and u.dim() == 1
        and v.dim() == 1
        and u.numel() == weight.shape[0]
        and v.numel() == weight.shape[1]
        and _same(weight, u, v)
        and u.is_contiguous()
        and v.is_contiguous()
        and route("spectral_norm", weight, weight.shape[0], weight.shape[1]) == "rust"
    )
    if not ok:
        with torch.no_grad():
            for _ in range(n_power_iterations):
                u.copy_(F.normalize(weight @ v, dim=0, eps=eps))
                v.copy_(F.normalize(weight.T @ u, dim=0, eps=eps))
        return weight / torch.vdot(u.clone(), torch.mv(weight, v.clone()))
    if torch.is_grad_enabled() and weight.requires_grad:
        out: torch.Tensor = _SpectralFn.apply(weight, u, v, n_power_iterations, eps)
        return out
    return _raw.spectral_norm_forward(_raw.plain(weight), u, v, n_power_iterations, eps)[0]


class _SpectralNorm(nn.utils.parametrizations._SpectralNorm):
    """PyTorch's spectral-norm parametrization, with the power iteration, sigma and the division in
    one Rust call where the router allows; buffers ``_u`` and ``_v`` as in PyTorch."""

    def forward(self, weight: torch.Tensor) -> torch.Tensor:
        ok = (
            weight.ndim > 1
            and weight.numel() > 0
            and type(weight) in (torch.Tensor, nn.Parameter)
            and self._u.dtype == weight.dtype
            and self._u.is_contiguous()
            and self._v.is_contiguous()
            and route("spectral_norm", weight, weight.shape[0], weight.numel() // weight.shape[0])
            == "rust"
        )
        if not ok:
            plain_out: torch.Tensor = super().forward(weight)
            return plain_out
        mat = self._reshape_weight_to_matrix(weight)
        iters = self.n_power_iterations if self.training else 0
        if torch.is_grad_enabled() and weight.requires_grad:
            out: torch.Tensor = _SpectralFn.apply(mat, self._u, self._v, iters, self.eps)
        else:
            out = _raw.spectral_norm_forward(_raw.plain(mat), self._u, self._v, iters, self.eps)[0]
        if self.dim != 0:
            shape = list(weight.shape)
            shape.insert(0, shape.pop(self.dim))
            return out.view(shape).movedim(0, self.dim)
        return out.view(weight.shape)


def spectral_norm(
    module: nn.Module,
    name: str = "weight",
    n_power_iterations: int = 1,
    eps: float = 1e-12,
    dim: int | None = None,
) -> nn.Module:
    """Spectral normalization (Miyato et al., 2018) by power iteration, registered like
    :func:`torch.nn.utils.parametrizations.spectral_norm` (same buffers and defaults)."""
    weight = getattr(module, name, None)
    if not isinstance(weight, torch.Tensor):
        raise ValueError(f"Module '{module}' has no parameter or buffer with name '{name}'")
    if dim is None:
        convt = (nn.ConvTranspose1d, nn.ConvTranspose2d, nn.ConvTranspose3d)
        dim = 1 if isinstance(module, convt) else 0
    nn.utils.parametrize.register_parametrization(
        module, name, _SpectralNorm(weight, n_power_iterations, dim, eps)
    )
    return module


# --- dropout family ------------------------------------------------------------------------------


class _DropoutFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, p: float, seed: int) -> torch.Tensor:
        y, mask = _raw.dropout_forward(_raw.plain(x), p, seed)
        ctx.save_for_backward(mask)
        ctx.p = p
        return y

    @staticmethod
    @once_differentiable
    def backward(ctx: Any, g: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
        (mask,) = ctx.saved_tensors
        return _raw.dropout_backward(mask, _raw.plain(g), ctx.p), None, None


def dropout(x: torch.Tensor, p: float = 0.5, training: bool = True) -> torch.Tensor:
    """Dropout as :func:`torch.nn.functional.dropout`. The Rust kernel draws its own random
    numbers from a seed taken from PyTorch's generator: runs repeat under ``torch.manual_seed``,
    but the masks differ from PyTorch's."""
    if not 0.0 <= p <= 1.0:
        raise ValueError("p must be in [0, 1]")
    if not training or p == 0.0:
        return x
    if p == 1.0 or x.numel() == 0 or route("dropout", x, 1, x.numel()) != "rust":
        return F.dropout(x, p, training)
    seed = int(torch.randint(0, 2**62, (1,)).item())
    if torch.is_grad_enabled() and x.requires_grad:
        out: torch.Tensor = _DropoutFn.apply(x, p, seed)
        return out
    return _raw.dropout_forward(_raw.plain(x), p, seed)[0]


class _ScaleRowsFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        s = _raw.plain(s)
        ctx.save_for_backward(s)
        return _raw.scale_rows(_raw.plain(x), s)

    @staticmethod
    @once_differentiable
    def backward(ctx: Any, g: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
        (s,) = ctx.saved_tensors
        return _raw.scale_rows(_raw.plain(g), s), None


def _scale_rows(x: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    """``x * s`` with one factor per sample (first dimension), in Rust where allowed."""
    rows = int(x.shape[0])
    if x.numel() == 0 or route("scale_rows", x, rows, x.numel() // max(rows, 1)) != "rust":
        return x * s.view((rows,) + (1,) * (x.dim() - 1))
    x2 = x.reshape(rows, -1)
    if torch.is_grad_enabled() and x.requires_grad:
        y: torch.Tensor = _ScaleRowsFn.apply(x2, s)
    else:
        y = _raw.scale_rows(_raw.plain(x2), _raw.plain(s))
    return y.view(x.shape)


def drop_path(
    x: torch.Tensor, p: float = 0.0, training: bool = False, scale_by_keep: bool = True
) -> torch.Tensor:
    """Drop whole samples of a residual branch (Huang et al., 2016), as ``timm``'s ``drop_path``:
    each sample is zeroed with probability ``p``, and kept samples are scaled by ``1 / (1 - p)``.
    The mask is drawn by PyTorch, so results match ``timm`` under the same seed."""
    if not 0.0 <= p <= 1.0:
        raise ValueError("p must be in [0, 1]")
    if p == 0.0 or not training or x.dim() == 0:
        return x
    keep = 1.0 - p
    s = x.new_empty((x.shape[0],)).bernoulli_(keep)
    if keep > 0.0 and scale_by_keep:
        s.div_(keep)
    return _scale_rows(x, s)


def stochastic_depth(
    x: torch.Tensor, p: float, mode: Literal["row", "batch"], training: bool = True
) -> torch.Tensor:
    """As ``torchvision.ops.stochastic_depth``: ``"row"`` drops each sample, ``"batch"`` the whole
    batch, with probability ``p``; what is kept is scaled by ``1 / (1 - p)``."""
    if not 0.0 <= p <= 1.0:
        raise ValueError("p must be in [0, 1]")
    if mode not in ("row", "batch"):
        raise ValueError("mode must be 'row' or 'batch'")
    if not training or p == 0.0 or x.dim() == 0:
        return x
    keep = 1.0 - p
    n = int(x.shape[0]) if mode == "row" else 1
    s = x.new_empty((n,)).bernoulli_(keep)
    if keep > 0.0:
        s.div_(keep)
    if mode == "batch":
        s = s.expand(int(x.shape[0])).contiguous()
    return _scale_rows(x, s)


class Dropout(nn.Dropout):
    backend = "rust+torch"

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.inplace:
            return F.dropout(x, self.p, self.training, True)
        return dropout(x, self.p, self.training)


class DropPath(nn.Module):
    backend = "rust+torch"

    def __init__(self, p: float = 0.0, scale_by_keep: bool = True) -> None:
        super().__init__()
        self.p, self.scale_by_keep = p, scale_by_keep

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return drop_path(x, self.p, self.training, self.scale_by_keep)

    def extra_repr(self) -> str:
        return f"p={self.p}"


class StochasticDepth(nn.Module):
    backend = "rust+torch"

    def __init__(self, p: float, mode: Literal["row", "batch"] = "row") -> None:
        super().__init__()
        self.p, self.mode = p, mode

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return stochastic_depth(x, self.p, self.mode, self.training)

    def extra_repr(self) -> str:
        return f"p={self.p}, mode={self.mode}"
