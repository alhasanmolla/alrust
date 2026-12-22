# SPDX-License-Identifier: MIT OR Apache-2.0
"""Element-wise recurrences: the time loop of minGRU, minLSTM, QRNN, RG-LRU, LRU, IndRNN and SRU.

Each of these models computes its gate inputs for all time steps at once with one matrix product,
which PyTorch does well, and then runs a loop over time in which every hidden unit only looks at
itself. PyTorch has no kernel for that loop, so written in Python it pays several operator calls per
step, plus one pass over memory per gate operation. :func:`cell_scan` runs gates, loop and output
of a whole layer in one Rust pass, forward and backward, for packed and dense batches;
:func:`linear_scan` is the bare recurrence ``h_t = a_t * h_{t-1} + b_t``.

Rows are time-major: ``(tokens, width)`` with ``steps = (T, B)`` for a dense batch, or the
``batch_sizes`` tensor of a ``PackedSequence``. States are ``(batch, width)``.

Every function also has a PyTorch version (``*_torch``), which is the reference in the tests and
runs wherever Rust does not: other devices, other dtypes, inputs that need second derivatives, and
machines and shapes where the speed gate has not passed (:func:`alrust.router.use_rust_scan`).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Literal, cast

import torch
import torch.nn.functional as F
from torch.autograd.function import once_differentiable

from . import _raw, router
from ._device import resolve_device_mode

Steps = tuple[int, int] | torch.Tensor
CellKind = Literal["mingru", "minlstm", "qrnn", "rglru", "indrnn_relu", "indrnn_tanh", "sru"]


# ---------------------------------------------------------------------------------------------
# Layout helpers
# ---------------------------------------------------------------------------------------------


def batch_sizes_of(steps: Steps) -> list[int]:
    """Rows per step."""
    if isinstance(steps, tuple):
        return [steps[1]] * steps[0]
    return [int(v) for v in steps.tolist()]


def _loop(
    steps: Steps,
    state: torch.Tensor,
    step: Callable[[int, int, int, torch.Tensor], tuple[torch.Tensor, torch.Tensor]],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run ``step(t, first_row, rows, state[:rows]) -> (new state, output rows)`` over all steps.

    Returns the outputs of all steps, stacked, and the final state of every sequence: rows that end
    early are not touched again, as in a ``PackedSequence``.
    """
    outputs = []
    first = 0
    for t, rows in enumerate(batch_sizes_of(steps)):
        new, out = step(t, first, rows, state[:rows])
        outputs.append(out)
        state = new if rows == state.shape[0] else torch.cat([new, state[rows:]])
        first += rows
    if not outputs:
        return state.new_empty((0, *state.shape[1:])), state
    return torch.cat(outputs), state


def _use_rust(
    kind: str, tensors: tuple[torch.Tensor | None, ...], tokens: int, width: int, steps: Steps
) -> str:
    """``"rust"``, ``"copy_to_cpu"`` or ``"torch"`` for these inputs."""
    present = [t for t in tensors if t is not None]
    mode, _ = resolve_device_mode(tuple(present), kind)
    if mode == "fallback":
        return "torch"
    dtype = present[0].dtype
    if dtype not in (torch.float32, torch.float64) or any(t.dtype is not dtype for t in present):
        return "torch"
    if any(type(t) not in (torch.Tensor, torch.nn.Parameter) for t in present):
        return "torch"  # FakeTensor, functorch wrappers and other subclasses
    if not router.use_rust_scan(kind, tokens, width, dtype, steps, _needs_grad(*tensors)):
        return "torch"
    return mode


def _state(h_0: torch.Tensor | None, like: torch.Tensor, steps: Steps) -> torch.Tensor:
    batch = steps[1] if isinstance(steps, tuple) else (int(steps[0]) if steps.numel() else 0)
    if h_0 is None:
        return like.new_zeros((batch, like.shape[-1]))
    return h_0


def _tokens(steps: Steps) -> int:
    return steps[0] * steps[1] if isinstance(steps, tuple) else int(steps.sum())


def _check_rows(name: str, t: torch.Tensor, steps: Steps, width: int | None = None) -> None:
    if t.dim() != 2 or t.shape[0] != _tokens(steps) or (width is not None and t.shape[1] != width):
        raise ValueError(f"{name} must be (tokens, width) for these steps, got {tuple(t.shape)}")


# ---------------------------------------------------------------------------------------------
# Linear scan, real and complex
# ---------------------------------------------------------------------------------------------


class _LinearScanFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any, a: torch.Tensor, b: torch.Tensor, h_0: torch.Tensor, steps: Steps, complex: bool
    ) -> tuple[torch.Tensor, torch.Tensor]:
        a_, b_, h0_ = (_raw.plain(t) for t in (a, b, h_0))
        h, h_n = _raw.linear_scan_forward(a_, b_, h0_, steps, complex)
        ctx.steps, ctx.complex = steps, complex
        ctx.save_for_backward(a_, h0_, h)
        return h, h_n

    @staticmethod
    @once_differentiable
    def backward(ctx: Any, *grads: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
        a, h_0, h = ctx.saved_tensors
        g_h, g_n = (_raw.plain(g) for g in grads)
        ga, gb, g0 = _raw.linear_scan_backward(a, h_0, h, g_h, g_n, ctx.steps, ctx.complex)
        return ga, gb, g0, None, None


def linear_scan_torch(
    a: torch.Tensor, b: torch.Tensor, h_0: torch.Tensor, steps: Steps
) -> tuple[torch.Tensor, torch.Tensor]:
    """``h_t = a_t * h_{t-1} + b_t`` with PyTorch operations, one step at a time."""

    def step(t: int, first: int, rows: int, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        new = torch.addcmul(b[first : first + rows], a[first : first + rows], h)
        return new, new

    return _loop(steps, h_0, step)


def complex_scan_torch(
    a: torch.Tensor, b: torch.Tensor, h_0: torch.Tensor, steps: Steps
) -> tuple[torch.Tensor, torch.Tensor]:
    """:func:`linear_scan_torch` on (real, imaginary) pairs, ``(tokens, 2 * n)``."""

    def step(t: int, first: int, rows: int, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        at = a[first : first + rows].view(rows, -1, 2)
        bt = b[first : first + rows].view(rows, -1, 2)
        hc = h.view(rows, -1, 2)
        ar, ai, hr, hi = at[..., 0], at[..., 1], hc[..., 0], hc[..., 1]
        new = torch.stack((ar * hr - ai * hi, ar * hi + ai * hr), -1) + bt
        new = new.flatten(-2)
        return new, new

    return _loop(steps, h_0, step)


def linear_scan(
    a: torch.Tensor,
    b: torch.Tensor,
    h_0: torch.Tensor | None = None,
    steps: Steps | None = None,
    *,
    complex: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``h_t = a_t * h_{t-1} + b_t`` for every value, returning ``(h, h_n)``.

    ``a`` and ``b`` are ``(T, B, width)`` when ``steps`` is ``None``, otherwise ``(tokens, width)``
    rows laid out by ``steps``: ``(T, B)`` or the ``batch_sizes`` of a ``PackedSequence``. With
    ``complex=True`` each row holds (real, imaginary) pairs. ``h`` has the shape of ``a``.
    """
    dense = steps is None
    time, batch = (a.shape[0], a.shape[1]) if dense and a.dim() == 3 else (0, 0)
    if dense:
        if a.dim() != 3:
            raise ValueError("without steps, a and b must be (T, B, width)")
        steps = (time, batch)
        a, b = a.reshape(-1, a.shape[-1]), b.reshape(-1, b.shape[-1])
    assert steps is not None
    if a.shape != b.shape:
        raise ValueError(
            f"a and b must have the same shape, got {tuple(a.shape)}, {tuple(b.shape)}"
        )
    _check_rows("a", a, steps)
    if complex and a.shape[-1] % 2:
        raise ValueError("complex rows need an even number of values")
    h_0 = _state(h_0, a, steps)
    mode = _use_rust("linear_scan", (a, b, h_0), a.shape[0], a.shape[1], steps)
    if mode == "torch":
        h, h_n = (complex_scan_torch if complex else linear_scan_torch)(a, b, h_0, steps)
    else:
        device = a.device
        if mode == "copy_to_cpu":
            a, b, h_0 = a.cpu(), b.cpu(), h_0.cpu()
        if _needs_grad(a, b, h_0):
            h, h_n = _LinearScanFn.apply(a, b, h_0, steps, complex)
        else:
            a_, b_, h0_ = (_raw.plain(t) for t in (a, b, h_0))
            h, h_n = _raw.linear_scan_forward(a_, b_, h0_, steps, complex)
        if mode == "copy_to_cpu":
            h, h_n = h.to(device), h_n.to(device)
    if dense:
        h = h.reshape(time, batch, -1)
    return h, h_n


def _needs_grad(*tensors: torch.Tensor | None) -> bool:
    return torch.is_grad_enabled() and any(t is not None and t.requires_grad for t in tensors)


# ---------------------------------------------------------------------------------------------
# Complex scan with one `a` per column (LRU)
# ---------------------------------------------------------------------------------------------


class _ComplexColumnsFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any, a: torch.Tensor, b: torch.Tensor, h_0: torch.Tensor, steps: Steps
    ) -> tuple[torch.Tensor, torch.Tensor]:
        a_, b_, h0_ = (_raw.plain(t) for t in (a, b, h_0))
        h, h_n = _raw.complex_columns_forward(a_, b_, h0_, steps)
        ctx.steps = steps
        ctx.save_for_backward(a_, h0_, h)
        return h, h_n

    @staticmethod
    @once_differentiable
    def backward(ctx: Any, *grads: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
        a, h_0, h = ctx.saved_tensors
        g_h, g_n = (_raw.plain(g) for g in grads)
        ga, gb, g0 = _raw.complex_columns_backward(a, h_0, h, g_h, g_n, ctx.steps)
        return ga, gb, g0, None


def complex_columns_torch(
    a: torch.Tensor, b: torch.Tensor, h_0: torch.Tensor, steps: Steps
) -> tuple[torch.Tensor, torch.Tensor]:
    """:func:`complex_columns` with PyTorch operations, one step at a time."""
    ac = a.view(-1, 2)
    ar, ai = ac[:, 0], ac[:, 1]

    def step(t: int, first: int, rows: int, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        hc = h.view(rows, -1, 2)
        hr, hi = hc[..., 0], hc[..., 1]
        rot = torch.stack((ar * hr - ai * hi, ar * hi + ai * hr), -1).flatten(1)
        new = rot + b[first : first + rows]
        return new, new

    return _loop(steps, h_0, step)


def complex_columns(
    a: torch.Tensor, b: torch.Tensor, h_0: torch.Tensor, steps: Steps
) -> tuple[torch.Tensor, torch.Tensor]:
    """Complex ``h_t = a * h_{t-1} + b_t`` with ``a`` the same for every step: ``a`` is ``(width,)``
    and ``b`` ``(tokens, width)``, both as (real, imaginary) pairs. Returns ``(h, h_n)``."""
    _check_rows("b", b, steps)
    if a.shape != (b.shape[1],) or b.shape[1] % 2:
        raise ValueError("a must have one (real, imaginary) pair per column of b")
    mode = _use_rust("complex_scan", (a, b, h_0), b.shape[0], b.shape[1], steps)
    if mode == "torch":
        return complex_columns_torch(a, b, h_0, steps)
    device = b.device
    if mode == "copy_to_cpu":
        a, b, h_0 = a.cpu(), b.cpu(), h_0.cpu()
    if _needs_grad(a, b, h_0):
        h, h_n = _ComplexColumnsFn.apply(a, b, h_0, steps)
    else:
        a_, b_, h0_ = (_raw.plain(t) for t in (a, b, h_0))
        h, h_n = _raw.complex_columns_forward(a_, b_, h0_, steps)
    return (h.to(device), h_n.to(device)) if mode == "copy_to_cpu" else (h, h_n)


# ---------------------------------------------------------------------------------------------
# Fused cells
# ---------------------------------------------------------------------------------------------


class _CellFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        u: torch.Tensor,
        x: torch.Tensor | None,
        p1: torch.Tensor | None,
        p2: torch.Tensor | None,
        s_0: torch.Tensor,
        kind: str,
        steps: Steps,
        c: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        u_, s0_ = _raw.plain(u), _raw.plain(s_0)
        x_, p1_, p2_ = (None if t is None else _raw.plain(t) for t in (x, p1, p2))
        s, y, s_n = _raw.cell_forward(kind, u_, x_, (p1_, p2_), s0_, steps, c)
        ctx.kind, ctx.steps, ctx.c = kind, steps, c
        ctx.present = (x is not None, p1 is not None, p2 is not None)
        ctx.save_for_backward(u_, *(t for t in (x_, p1_, p2_) if t is not None), s0_, s)
        return (s if y is None else y), s_n

    @staticmethod
    @once_differentiable
    def backward(ctx: Any, *grads: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
        saved = list(ctx.saved_tensors)
        u, s = saved[0], saved[-1]
        s_0 = saved[-2]
        rest = iter(saved[1:-2])
        x, p1, p2 = (next(rest) if here else None for here in ctx.present)
        g_y, g_n = (_raw.plain(g) for g in grads)
        gu, gx, g1, g2, g0 = _raw.cell_backward(
            ctx.kind, u, x, (p1, p2), s_0, s, g_y, g_n, ctx.steps, ctx.c
        )
        return gu, gx, g1, g2, g0, None, None, None


def cell_torch(
    kind: CellKind,
    u: torch.Tensor,
    x: torch.Tensor | None,
    p1: torch.Tensor | None,
    p2: torch.Tensor | None,
    s_0: torch.Tensor,
    steps: Steps,
    c: float = 8.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The same as :func:`cell_scan` in PyTorch: gates for all steps first, then the loop."""
    if kind == "mingru":
        gate, candidate = u.chunk(2, dim=1)
        z = torch.sigmoid(gate)
        return linear_scan_torch(1 - z, z * candidate, s_0, steps)
    if kind == "minlstm":
        f, i, candidate = u.chunk(3, dim=1)
        f, i = torch.sigmoid(f), torch.sigmoid(i)
        total = f + i
        return linear_scan_torch(f / total, i / total * candidate, s_0, steps)
    if kind == "qrnn":
        z, f, o = u.chunk(3, dim=1)
        z, f = torch.tanh(z), torch.sigmoid(f)
        cell, c_n = linear_scan_torch(f, (1 - f) * z, s_0, steps)
        return torch.sigmoid(o) * cell, c_n
    if kind == "rglru":
        assert x is not None and p1 is not None
        r, i = (torch.sigmoid(t) for t in u.chunk(2, dim=1))
        log_a = -c * F.softplus(-p1) * r
        gain = torch.sqrt((-torch.expm1(2 * log_a)).clamp_min(1e-12))
        return linear_scan_torch(torch.exp(log_a), gain * (i * x), s_0, steps)
    if kind in ("indrnn_relu", "indrnn_tanh"):
        assert p1 is not None
        act = torch.relu if kind == "indrnn_relu" else torch.tanh
        weight = p1

        def ind(
            t: int, first: int, rows: int, h: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor]:
            new = act(torch.addcmul(u[first : first + rows], weight, h))
            return new, new

        return _loop(steps, s_0, ind)
    if kind == "sru":
        assert x is not None and p1 is not None and p2 is not None
        z, p_f, p_r = u.chunk(3, dim=1)
        v_f, v_r, skip = p1, p2, x

        def sru(
            t: int, first: int, rows: int, cell: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor]:
            span = slice(first, first + rows)
            f = torch.sigmoid(torch.addcmul(p_f[span], v_f, cell))
            r = torch.sigmoid(torch.addcmul(p_r[span], v_r, cell))
            new = torch.lerp(z[span], cell, f)  # f * c + (1 - f) * z
            return new, torch.lerp(skip[span], new, r)

        return _loop(steps, s_0, sru)
    raise ValueError(f"unknown cell {kind!r}")


def cell_scan(
    kind: CellKind,
    u: torch.Tensor,
    s_0: torch.Tensor,
    steps: Steps,
    *,
    x: torch.Tensor | None = None,
    p1: torch.Tensor | None = None,
    p2: torch.Tensor | None = None,
    c: float = 8.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gates, recurrence and output of one layer in one pass; ``(output, final state)``.

    ``u`` is ``(tokens, K * width)``: the ``K`` gate inputs of every row, one block of ``width``
    columns each, as an ``nn.Linear`` with ``K * width`` outputs gives them. The equations of every
    ``kind`` are in ``alrust_core::cells``; ``x``, ``p1``, ``p2`` and ``c`` are needed where they
    say so (``_raw.CELLS``).
    """
    if kind not in _raw.CELLS:
        raise ValueError(f"unknown cell {kind!r}")
    k = _raw.CELLS[kind][0]
    width = s_0.shape[-1]
    _check_rows("u", u, steps, k * width)
    route = "indrnn" if kind.startswith("indrnn") else kind
    mode = _use_rust(route, (u, x, p1, p2, s_0), u.shape[0], width, steps)
    if mode == "torch":
        return cell_torch(kind, u, x, p1, p2, s_0, steps, c)
    device = u.device
    if mode == "copy_to_cpu":
        u, s_0 = u.cpu(), s_0.cpu()
        x, p1, p2 = (None if t is None else t.cpu() for t in (x, p1, p2))
    if _needs_grad(u, x, p1, p2, s_0):
        y, s_n = _CellFn.apply(u, x, p1, p2, s_0, kind, steps, c)
    else:
        plain = [None if t is None else _raw.plain(t) for t in (u, x, p1, p2, s_0)]
        s, out, s_n = _raw.cell_forward(
            kind,
            cast(torch.Tensor, plain[0]),
            plain[1],
            (plain[2], plain[3]),
            cast(torch.Tensor, plain[4]),
            steps,
            c,
        )
        y = s if out is None else out
    return (y.to(device), s_n.to(device)) if mode == "copy_to_cpu" else (y, s_n)
