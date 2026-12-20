# SPDX-License-Identifier: MIT OR Apache-2.0
"""Zero-copy calls into the Rust kernels through tensor addresses.

This is the only module that passes raw addresses to Rust, so every safety condition lives here:
callers pass only tensors that :func:`direct` accepts, outputs are always freshly allocated, shapes
are computed from the tensors themselves, and locals keep all tensors alive during the call.
"""

from __future__ import annotations

import torch

from . import _alrust_rs

_PLAIN = (torch.Tensor, torch.nn.Parameter)
_FLOATS = (torch.float32, torch.float64)


def direct(t: torch.Tensor) -> bool:
    """True if ``t`` is an ordinary contiguous float CPU tensor whose memory Rust may read.

    Rejected: subclasses (FakeTensor, functorch wrappers), other devices, and lazily negated
    views, whose memory does not hold the values the tensor represents.
    """
    return (
        type(t) in _PLAIN
        and t.is_cpu
        and t.dtype in _FLOATS
        and t.is_contiguous()
        and not t.is_neg()
    )


def all_direct(*tensors: torch.Tensor | None) -> bool:
    return all(t is None or direct(t) for t in tensors)


def require_direct(*tensors: torch.Tensor | None) -> None:
    if not all_direct(*tensors):
        raise TypeError("alrust kernels need ordinary float32 or float64 CPU tensors")


def plain(t: torch.Tensor) -> torch.Tensor:
    """Materialize lazy negation and strides so that :func:`direct` can accept the tensor."""
    return t.detach().resolve_neg().contiguous()


def activation_forward(kind: str, x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    _alrust_rs.activation_fwd_at(
        kind, x.dtype is torch.float64, x.data_ptr(), out.data_ptr(), x.numel()
    )
    return out


def activation_backward(kind: str, x: torch.Tensor, grad_out: torch.Tensor) -> torch.Tensor:
    if grad_out.shape != x.shape or grad_out.dtype is not x.dtype:
        raise ValueError("grad_out must match the shape and dtype of the input")
    out = torch.empty_like(x)
    _alrust_rs.activation_bwd_at(
        kind,
        x.dtype is torch.float64,
        x.data_ptr(),
        grad_out.data_ptr(),
        out.data_ptr(),
        x.numel(),
    )
    return out


def check_rnn_shapes(
    x: torch.Tensor,
    h_0: torch.Tensor | None,
    w_ih: torch.Tensor,
    w_hh: torch.Tensor,
    b_ih: torch.Tensor | None,
    b_hh: torch.Tensor | None,
    batch: int,
) -> tuple[int, int, int, int]:
    """Validate the shapes of one RNN call. Returns ``(tokens, batch, input_size, hidden)``."""
    if x.dim() != 2 or w_ih.dim() != 2:
        raise ValueError("x_packed and w_ih must be 2D")
    tokens, input_size = x.shape
    hidden = w_ih.shape[0]
    dtype = x.dtype
    for name, t, shape in (
        ("w_ih", w_ih, (hidden, input_size)),
        ("w_hh", w_hh, (hidden, hidden)),
        ("h_0", h_0, (batch, hidden)),
        ("b_ih", b_ih, (hidden,)),
        ("b_hh", b_hh, (hidden,)),
    ):
        if t is not None:
            if t.shape != shape:
                raise ValueError(f"{name} must have shape {shape}, got {tuple(t.shape)}")
            if t.dtype is not dtype:
                raise TypeError(f"{name} must match {dtype}, got {t.dtype}")
    return tokens, batch, input_size, hidden


def rnn_forward(
    x: torch.Tensor,
    steps: tuple[int, int] | torch.Tensor,
    h_0: torch.Tensor | None,
    w_ih: torch.Tensor,
    w_hh: torch.Tensor,
    b_ih: torch.Tensor | None,
    b_hh: torch.Tensor | None,
    backend: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``steps`` is ``(T, B)`` for a dense batch or the packed int64 ``batch_sizes``."""
    packed, step_args, batch = _steps(steps)
    shape = check_rnn_shapes(x, h_0, w_ih, w_hh, b_ih, b_hh, batch)
    tokens, _, _, hidden = shape
    y = x.new_empty((tokens, hidden))
    h_n = x.new_empty((batch, hidden))
    _alrust_rs.rnn_tanh_fwd_at(
        x.dtype is torch.float64,
        step_args,
        packed,
        shape,
        [
            x.data_ptr(),
            0 if h_0 is None else h_0.data_ptr(),
            w_ih.data_ptr(),
            w_hh.data_ptr(),
            0 if b_ih is None else b_ih.data_ptr(),
            0 if b_hh is None else b_hh.data_ptr(),
        ],
        [y.data_ptr(), h_n.data_ptr()],
        backend,
    )
    return y, h_n


def rnn_forward_jagged(
    values: torch.Tensor,
    lengths: torch.Tensor,
    h_0: torch.Tensor | None,
    w_ih: torch.Tensor,
    w_hh: torch.Tensor,
    b_ih: torch.Tensor | None,
    b_hh: torch.Tensor | None,
    backend: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Concatenated sequences in, outputs in the same layout and ``h_n`` in input order out."""
    _, length_args, _ = _steps(lengths)
    batch = lengths.numel()
    shape = check_rnn_shapes(values, h_0, w_ih, w_hh, b_ih, b_hh, batch)
    y = values.new_empty((shape[0], shape[3]))
    h_n = values.new_empty((batch, shape[3]))
    _alrust_rs.rnn_tanh_jagged_fwd_at(
        values.dtype is torch.float64,
        length_args,
        shape,
        [0 if t is None else t.data_ptr() for t in (values, h_0, w_ih, w_hh, b_ih, b_hh)],
        [y.data_ptr(), h_n.data_ptr()],
        backend,
    )
    return y, h_n


def jagged_layout(
    lengths: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(gather, scatter, batch_sizes, order)`` index tensors for concatenated sequences."""
    _, length_args, _ = _steps(lengths)
    gather, scatter, batch_sizes, order = _alrust_rs.jagged_layout_at(length_args)
    return (
        torch.from_numpy(gather),
        torch.from_numpy(scatter),
        torch.from_numpy(batch_sizes),
        torch.from_numpy(order),
    )


def rnn_backward(
    grad_y: torch.Tensor,
    grad_h_n: torch.Tensor,
    x: torch.Tensor,
    y: torch.Tensor,
    steps: tuple[int, int] | torch.Tensor,
    h_0: torch.Tensor,
    w_ih: torch.Tensor,
    w_hh: torch.Tensor,
    need: tuple[bool, bool, bool, bool, bool],
    backend: str,
) -> list[torch.Tensor | None]:
    """Gradients for ``(x, h_0, w_ih, w_hh, bias)``; entries not in ``need`` are ``None``."""
    packed, step_args, batch = _steps(steps)
    shape = check_rnn_shapes(x, h_0, w_ih, w_hh, None, None, batch)
    tokens, _, _, hidden = shape
    if grad_y.shape != (tokens, hidden) or y.shape != (tokens, hidden):
        raise ValueError("grad_y and y must have shape (tokens, hidden)")
    if grad_h_n.shape != h_0.shape:
        raise ValueError("grad_h_n must have the shape of h_0")
    if not grad_y.dtype == grad_h_n.dtype == y.dtype == x.dtype:
        raise TypeError("gradients must match the input dtype")
    likes = (x, h_0, w_ih, w_hh, w_hh.select(0, 0))
    grads = [
        like.new_empty(like.shape) if n else None for like, n in zip(likes, need, strict=True)
    ]
    _alrust_rs.rnn_tanh_bwd_at(
        x.dtype is torch.float64,
        step_args,
        packed,
        shape,
        [t.data_ptr() for t in (grad_y, grad_h_n, x, y, h_0, w_ih, w_hh)],
        [0 if g is None else g.data_ptr() for g in grads],
        backend,
    )
    return grads


def _steps(steps: tuple[int, int] | torch.Tensor) -> tuple[bool, tuple[int, int], int]:
    if isinstance(steps, tuple):
        return False, steps, steps[1]
    if (
        type(steps) not in _PLAIN
        or not steps.is_cpu
        or steps.dtype is not torch.int64
        or steps.dim() != 1
        or not steps.is_contiguous()
    ):
        raise ValueError("batch_sizes must be a contiguous 1D int64 CPU tensor")
    n = steps.numel()
    return True, (steps.data_ptr(), n), int(steps[0]) if n else 0


def reverse_sequences(x: torch.Tensor, steps: tuple[int, int] | torch.Tensor) -> torch.Tensor:
    """``x`` (tokens, width) with every sequence back to front."""
    out = x.new_empty(x.shape)
    _copy_rows(x, 0, out, 0, x.shape[1], steps, reverse=True)
    return out


def join_directions(
    forward: torch.Tensor, backward: torch.Tensor, steps: tuple[int, int] | torch.Tensor
) -> torch.Tensor:
    """Both directions side by side; ``backward`` comes in the order in which it was computed."""
    if forward.shape != backward.shape:
        raise ValueError("both directions must have the same shape")
    tokens, width = forward.shape
    out = forward.new_empty((tokens, 2 * width))
    _copy_rows(forward, 0, out, 0, width, steps, reverse=False)
    _copy_rows(backward, 0, out, width, width, steps, reverse=True)
    return out


def split_directions(
    joined: torch.Tensor, steps: tuple[int, int] | torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Inverse of :func:`join_directions`."""
    tokens, width = joined.shape[0], joined.shape[1] // 2
    forward, backward = (joined.new_empty((tokens, width)) for _ in range(2))
    _copy_rows(joined, 0, forward, 0, width, steps, reverse=False)
    _copy_rows(joined, width, backward, 0, width, steps, reverse=True)
    return forward, backward


def _copy_rows(
    src: torch.Tensor,
    src_column: int,
    dst: torch.Tensor,
    dst_column: int,
    width: int,
    steps: tuple[int, int] | torch.Tensor,
    reverse: bool,
) -> None:
    if src.dim() != 2 or src.shape[0] != dst.shape[0] or src.dtype is not dst.dtype:
        raise ValueError("expected 2D tensors with equal rows and dtype")
    packed, step_args, _ = _steps(steps)
    _alrust_rs.copy_rows_at(
        src.dtype is torch.float64,
        step_args,
        packed,
        reverse,
        (src.shape[0], width),
        (src.data_ptr(), src.shape[1], src_column),
        (dst.data_ptr(), dst.shape[1], dst_column),
    )


LstmWeights = tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]


def _check_lstm(
    x: torch.Tensor, h_0: torch.Tensor, c_0: torch.Tensor, weights: LstmWeights, batch: int
) -> tuple[tuple[int, int, int, int], list[int]]:
    """Validate shapes and dtypes. Returns ``(tokens, batch, input, hidden)`` and addresses."""
    w_ih, w_hh, b_ih, b_hh = weights
    if x.dim() != 2 or w_hh.dim() != 2:
        raise ValueError("x and w_hh must be 2D")
    (tokens, input_size), hidden = x.shape, w_hh.shape[1]
    for name, t, shape in (
        ("h_0", h_0, (batch, hidden)),
        ("c_0", c_0, (batch, hidden)),
        ("w_ih", w_ih, (4 * hidden, input_size)),
        ("w_hh", w_hh, (4 * hidden, hidden)),
        ("b_ih", b_ih, (4 * hidden,)),
        ("b_hh", b_hh, (4 * hidden,)),
    ):
        if t is not None:
            if t.shape != shape:
                raise ValueError(f"{name} must have shape {shape}, got {tuple(t.shape)}")
            if t.dtype is not x.dtype:
                raise TypeError(f"{name} must match {x.dtype}, got {t.dtype}")
    addresses = [0 if t is None else t.data_ptr() for t in (x, h_0, c_0, *weights)]
    return (tokens, batch, input_size, hidden), addresses


def lstm_forward(
    x: torch.Tensor,
    steps: tuple[int, int] | torch.Tensor,
    h_0: torch.Tensor,
    c_0: torch.Tensor,
    weights: LstmWeights,
    tape: bool,
) -> list[torch.Tensor]:
    """Returns ``[y, h_n, c_n]``, followed by ``[gates, cells]`` if ``tape`` is true."""
    packed, step_args, batch = _steps(steps)
    shape, inputs = _check_lstm(x, h_0, c_0, weights, batch)
    tokens, _, _, hidden = shape
    out = [x.new_empty((n, hidden)) for n in (tokens, batch, batch)]
    if tape:
        out += [x.new_empty((tokens, 4 * hidden)), x.new_empty((tokens, hidden))]
    outputs = [t.data_ptr() for t in out] + ([] if tape else [0, 0])
    _alrust_rs.lstm_fwd_at(x.dtype is torch.float64, step_args, packed, shape, inputs, outputs)
    return out


def lstm_backward(
    grad_outputs: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    x: torch.Tensor,
    steps: tuple[int, int] | torch.Tensor,
    h_0: torch.Tensor,
    c_0: torch.Tensor,
    weights: LstmWeights,
    tape: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    need: tuple[bool, bool, bool, bool, bool, bool],
) -> list[torch.Tensor | None]:
    """Gradients for ``(x, h_0, c_0, w_ih, w_hh, bias)``; those not in ``need`` are ``None``.

    ``tape`` is ``(y, gates, cells)`` from :func:`lstm_forward`.
    """
    packed, step_args, batch = _steps(steps)
    shape, inputs = _check_lstm(x, h_0, c_0, weights, batch)
    tokens, _, _, hidden = shape
    sizes = [(tokens, hidden), (batch, hidden), (batch, hidden)]
    sizes += [(tokens, hidden), (tokens, 4 * hidden), (tokens, hidden)]
    for t, size in zip((*grad_outputs, *tape), sizes, strict=True):
        if t.shape != size or t.dtype is not x.dtype:
            raise ValueError(f"expected {x.dtype} of shape {size}, got {t.dtype} {tuple(t.shape)}")
    like = (x, h_0, c_0, weights[0], weights[1], weights[1].select(1, 0))
    grads = [t.new_empty(t.shape) if n else None for t, n in zip(like, need, strict=True)]
    _alrust_rs.lstm_bwd_at(
        x.dtype is torch.float64,
        step_args,
        packed,
        shape,
        inputs,
        [t.data_ptr() for t in (*grad_outputs, *tape)],
        [0 if g is None else g.data_ptr() for g in grads],
    )
    return grads


GruWeights = LstmWeights


def _check_gru(
    x: torch.Tensor, h_0: torch.Tensor, weights: GruWeights, batch: int
) -> tuple[tuple[int, int, int, int], list[int]]:
    """Validate shapes and dtypes. Returns ``(tokens, batch, input, hidden)`` and addresses."""
    w_ih, w_hh, b_ih, b_hh = weights
    if x.dim() != 2 or w_hh.dim() != 2:
        raise ValueError("x and w_hh must be 2D")
    (tokens, input_size), hidden = x.shape, w_hh.shape[1]
    for name, t, shape in (
        ("h_0", h_0, (batch, hidden)),
        ("w_ih", w_ih, (3 * hidden, input_size)),
        ("w_hh", w_hh, (3 * hidden, hidden)),
        ("b_ih", b_ih, (3 * hidden,)),
        ("b_hh", b_hh, (3 * hidden,)),
    ):
        if t is not None:
            if t.shape != shape:
                raise ValueError(f"{name} must have shape {shape}, got {tuple(t.shape)}")
            if t.dtype is not x.dtype:
                raise TypeError(f"{name} must match {x.dtype}, got {t.dtype}")
    addresses = [0 if t is None else t.data_ptr() for t in (x, h_0, *weights)]
    return (tokens, batch, input_size, hidden), addresses


def gru_forward(
    x: torch.Tensor,
    steps: tuple[int, int] | torch.Tensor,
    h_0: torch.Tensor,
    weights: GruWeights,
    tape: bool,
) -> list[torch.Tensor]:
    """Returns ``[y, h_n]``, followed by ``gates`` if ``tape`` is true."""
    packed, step_args, batch = _steps(steps)
    shape, inputs = _check_gru(x, h_0, weights, batch)
    tokens, _, _, hidden = shape
    out = [x.new_empty((tokens, hidden)), x.new_empty((batch, hidden))]
    if tape:
        out.append(x.new_empty((tokens, 4 * hidden)))
    outputs = [t.data_ptr() for t in out] + ([] if tape else [0])
    _alrust_rs.gru_fwd_at(x.dtype is torch.float64, step_args, packed, shape, inputs, outputs)
    return out


def gru_backward(
    grad_outputs: tuple[torch.Tensor, torch.Tensor],
    x: torch.Tensor,
    steps: tuple[int, int] | torch.Tensor,
    h_0: torch.Tensor,
    weights: GruWeights,
    tape: tuple[torch.Tensor, torch.Tensor],
    need: tuple[bool, ...],
) -> list[torch.Tensor | None]:
    """Gradients for ``(x, h_0, w_ih, w_hh, b_ih, b_hh)``; those not in ``need`` are ``None``.

    ``tape`` is ``(y, gates)`` from :func:`gru_forward`.
    """
    packed, step_args, batch = _steps(steps)
    shape, inputs = _check_gru(x, h_0, weights, batch)
    tokens, _, _, hidden = shape
    sizes = [(tokens, hidden), (batch, hidden), (tokens, hidden), (tokens, 4 * hidden)]
    for t, size in zip((*grad_outputs, *tape), sizes, strict=True):
        if t.shape != size or t.dtype is not x.dtype:
            raise ValueError(f"expected {x.dtype} of shape {size}, got {t.dtype} {tuple(t.shape)}")
    bias = weights[1].select(1, 0)
    like = (x, h_0, weights[0], weights[1], bias, bias)
    grads = [t.new_empty(t.shape) if n else None for t, n in zip(like, need, strict=True)]
    _alrust_rs.gru_bwd_at(
        x.dtype is torch.float64,
        step_args,
        packed,
        shape,
        inputs,
        [t.data_ptr() for t in (*grad_outputs, *tape)],
        [0 if g is None else g.data_ptr() for g in grads],
    )
    return grads
