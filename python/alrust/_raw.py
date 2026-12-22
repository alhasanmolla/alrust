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
    grads = [like.new_empty(like.shape) if n else None for like, n in zip(likes, need, strict=True)]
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


# ---------------------------------------------------------------------------------------------
# Element-wise recurrences (alrust/scan.py). Rust derives every size from ``steps`` and ``width``,
# so these checks are what keeps it inside the tensors.
# ---------------------------------------------------------------------------------------------


def _scan_layout(
    steps: tuple[int, int] | torch.Tensor, width: int
) -> tuple[bool, tuple[int, int], tuple[int, int]]:
    """``(packed, step_args, (tokens, batch))``; also checks the batch sizes of packed input."""
    packed, step_args, batch = _steps(steps)
    if packed:
        assert isinstance(steps, torch.Tensor)
        if steps.numel() and (bool((steps <= 0).any()) or bool((steps[1:] > steps[:-1]).any())):
            raise ValueError("batch_sizes must be positive and must not increase")
        tokens = int(steps.sum())
    else:
        assert isinstance(steps, tuple)
        tokens = steps[0] * steps[1]
    if width < 0:
        raise ValueError("width must not be negative")
    return packed, step_args, (tokens, batch)


def _check_scan(dtype: torch.dtype, named: dict[str, tuple[torch.Tensor, tuple[int, ...]]]) -> None:
    for name, (t, shape) in named.items():
        if not direct(t):
            raise TypeError(f"{name}: alrust kernels need ordinary float32 or float64 CPU tensors")
        if tuple(t.shape) != shape or t.dtype is not dtype:
            raise ValueError(f"{name}: expected {dtype} {shape}, got {t.dtype} {tuple(t.shape)}")


def linear_scan_forward(
    a: torch.Tensor,
    b: torch.Tensor,
    h_0: torch.Tensor,
    steps: tuple[int, int] | torch.Tensor,
    complex: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``h_t = a_t * h_{t-1} + b_t`` on ``(tokens, width)`` rows; ``(h, h_n)``.

    With ``complex``, rows hold (real, imaginary) pairs, so ``width`` is even.
    """
    width = a.shape[-1] if a.dim() == 2 else -1
    packed, step_args, (tokens, batch) = _scan_layout(steps, width)
    if complex and width % 2:
        raise ValueError("complex rows need an even number of values")
    _check_scan(
        a.dtype,
        {"a": (a, (tokens, width)), "b": (b, (tokens, width)), "h_0": (h_0, (batch, width))},
    )
    h, h_n = a.new_empty((tokens, width)), a.new_empty((batch, width))
    _alrust_rs.linear_scan_fwd_at(
        a.dtype is torch.float64,
        complex,
        step_args,
        packed,
        width,
        (a.data_ptr(), b.data_ptr(), h_0.data_ptr()),
        (h.data_ptr(), h_n.data_ptr()),
    )
    return h, h_n


def linear_scan_backward(
    a: torch.Tensor,
    h_0: torch.Tensor,
    h: torch.Tensor,
    grad_h: torch.Tensor,
    grad_h_n: torch.Tensor,
    steps: tuple[int, int] | torch.Tensor,
    complex: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Gradients of :func:`linear_scan_forward` for ``(a, b, h_0)``."""
    width = a.shape[-1] if a.dim() == 2 else -1
    packed, step_args, (tokens, batch) = _scan_layout(steps, width)
    if complex and width % 2:
        raise ValueError("complex rows need an even number of values")
    seq, state = (tokens, width), (batch, width)
    _check_scan(
        a.dtype,
        {
            "a": (a, seq),
            "h_0": (h_0, state),
            "h": (h, seq),
            "grad_h": (grad_h, seq),
            "grad_h_n": (grad_h_n, state),
        },
    )
    ga, gb, g0 = a.new_empty(seq), a.new_empty(seq), a.new_empty(state)
    _alrust_rs.linear_scan_bwd_at(
        a.dtype is torch.float64,
        complex,
        step_args,
        packed,
        width,
        tuple(t.data_ptr() for t in (a, h_0, h, grad_h, grad_h_n)),
        (ga.data_ptr(), gb.data_ptr(), g0.data_ptr()),
    )
    return ga, gb, g0


def complex_columns_forward(
    a: torch.Tensor, b: torch.Tensor, h_0: torch.Tensor, steps: tuple[int, int] | torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Complex scan with one ``a`` per column, ``(width,)``; ``b`` is ``(tokens, width)``."""
    width = b.shape[-1] if b.dim() == 2 else -1
    packed, step_args, (tokens, batch) = _scan_layout(steps, width)
    if width % 2:
        raise ValueError("complex rows need an even number of values")
    _check_scan(
        b.dtype, {"a": (a, (width,)), "b": (b, (tokens, width)), "h_0": (h_0, (batch, width))}
    )
    h, h_n = b.new_empty((tokens, width)), b.new_empty((batch, width))
    _alrust_rs.complex_columns_fwd_at(
        b.dtype is torch.float64,
        step_args,
        packed,
        width,
        (a.data_ptr(), b.data_ptr(), h_0.data_ptr()),
        (h.data_ptr(), h_n.data_ptr()),
    )
    return h, h_n


def complex_columns_backward(
    a: torch.Tensor,
    h_0: torch.Tensor,
    h: torch.Tensor,
    grad_h: torch.Tensor,
    grad_h_n: torch.Tensor,
    steps: tuple[int, int] | torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Gradients for ``(a, b, h_0)``; the one of ``a`` summed over sequences here."""
    width = h.shape[-1] if h.dim() == 2 else -1
    packed, step_args, (tokens, batch) = _scan_layout(steps, width)
    seq, state = (tokens, width), (batch, width)
    _check_scan(
        h.dtype,
        {
            "a": (a, (width,)),
            "h_0": (h_0, state),
            "h": (h, seq),
            "grad_h": (grad_h, seq),
            "grad_h_n": (grad_h_n, state),
        },
    )
    ga, gb, g0 = h.new_empty(state), h.new_empty(seq), h.new_empty(state)
    _alrust_rs.complex_columns_bwd_at(
        h.dtype is torch.float64,
        step_args,
        packed,
        width,
        tuple(t.data_ptr() for t in (a, h_0, h, grad_h, grad_h_n)),
        (ga.data_ptr(), gb.data_ptr(), g0.data_ptr()),
    )
    return ga.sum(0), gb, g0


# kind: (gate blocks K, separate output, reads x, per-column parameters)
CELLS: dict[str, tuple[int, bool, bool, int]] = {
    "mingru": (2, False, False, 0),
    "minlstm": (3, False, False, 0),
    "qrnn": (3, True, False, 0),
    "rglru": (2, False, True, 1),
    "indrnn_relu": (1, False, False, 1),
    "indrnn_tanh": (1, False, False, 1),
    "sru": (3, True, True, 2),
}


def _cell_inputs(
    kind: str,
    u: torch.Tensor,
    x: torch.Tensor | None,
    params: tuple[torch.Tensor | None, torch.Tensor | None],
    s_0: torch.Tensor,
    steps: tuple[int, int] | torch.Tensor,
) -> tuple[tuple[bool, tuple[int, int], int, int, int], list[torch.Tensor | None]]:
    if kind not in CELLS:
        raise ValueError(f"unknown cell {kind!r}")
    k, _, needs_x, n_params = CELLS[kind]
    width = s_0.shape[-1] if s_0.dim() == 2 else -1
    packed, step_args, (tokens, batch) = _scan_layout(steps, width)
    named: dict[str, tuple[torch.Tensor, tuple[int, ...]]] = {
        "u": (u, (tokens, k * width)),
        "s_0": (s_0, (batch, width)),
    }
    if needs_x:
        if x is None:
            raise ValueError(f"{kind} needs x")
        named["x"] = (x, (tokens, width))
    elif x is not None:
        raise ValueError(f"{kind} has no x")
    for i, p in enumerate(params):
        if i < n_params:
            if p is None:
                raise ValueError(f"{kind} needs {n_params} per-column parameters")
            named[f"p{i + 1}"] = (p, (width,))
        elif p is not None:
            raise ValueError(f"{kind} has {n_params} per-column parameters")
    _check_scan(u.dtype, named)
    return (packed, step_args, tokens, batch, width), [x, *params]


def _addr(t: torch.Tensor | None) -> int:
    return 0 if t is None else t.data_ptr()


def cell_forward(
    kind: str,
    u: torch.Tensor,
    x: torch.Tensor | None,
    params: tuple[torch.Tensor | None, torch.Tensor | None],
    s_0: torch.Tensor,
    steps: tuple[int, int] | torch.Tensor,
    c: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
    """A fused cell of ``alrust_core::cells``: ``(s, y, s_n)``, ``y`` None where it equals ``s``."""
    (packed, step_args, tokens, batch, width), (x, p1, p2) = _cell_inputs(
        kind, u, x, params, s_0, steps
    )
    s = u.new_empty((tokens, width))
    y = u.new_empty((tokens, width)) if CELLS[kind][1] else None
    s_n = u.new_empty((batch, width))
    _alrust_rs.cell_fwd_at(
        u.dtype is torch.float64,
        kind,
        step_args,
        packed,
        width,
        float(c),
        (u.data_ptr(), _addr(x), _addr(p1), _addr(p2), s_0.data_ptr()),
        (s.data_ptr(), _addr(y), s_n.data_ptr()),
    )
    return s, y, s_n


def cell_backward(
    kind: str,
    u: torch.Tensor,
    x: torch.Tensor | None,
    params: tuple[torch.Tensor | None, torch.Tensor | None],
    s_0: torch.Tensor,
    s: torch.Tensor,
    grad_y: torch.Tensor,
    grad_s_n: torch.Tensor,
    steps: tuple[int, int] | torch.Tensor,
    c: float = 0.0,
) -> tuple[torch.Tensor | None, ...]:
    """Gradients for ``(u, x, p1, p2, s_0)``; ``None`` where the cell has no such input. Those of
    the parameters are summed over sequences here."""
    (packed, step_args, tokens, batch, width), (x, p1, p2) = _cell_inputs(
        kind, u, x, params, s_0, steps
    )
    seq, state = (tokens, width), (batch, width)
    _check_scan(u.dtype, {"s": (s, seq), "grad_y": (grad_y, seq), "grad_s_n": (grad_s_n, state)})
    gu = u.new_empty(u.shape)
    gx = None if x is None else u.new_empty(seq)
    g1 = None if p1 is None else u.new_empty(state)
    g2 = None if p2 is None else u.new_empty(state)
    g0 = u.new_empty(state)
    _alrust_rs.cell_bwd_at(
        u.dtype is torch.float64,
        kind,
        step_args,
        packed,
        width,
        float(c),
        (
            u.data_ptr(),
            _addr(x),
            _addr(p1),
            _addr(p2),
            s_0.data_ptr(),
            s.data_ptr(),
            grad_y.data_ptr(),
            grad_s_n.data_ptr(),
        ),
        (gu.data_ptr(), _addr(gx), _addr(g1), _addr(g2), g0.data_ptr()),
    )
    return gu, gx, None if g1 is None else g1.sum(0), None if g2 is None else g2.sum(0), g0


# ---------------------------------------------------------------------------------------------
# Batch B2: gated linear units and sparsemax, on (rows, width) tensors


def _rows_of(name: str, t: torch.Tensor) -> tuple[int, int]:
    if t.dim() != 2:
        raise ValueError(f"{name} must be (rows, width), got {tuple(t.shape)}")
    return int(t.shape[0]), int(t.shape[1])


def glu_forward(kind: str, x: torch.Tensor) -> torch.Tensor:
    """``a * act(b)`` for ``x = [a, b]`` along the last dimension; ``x`` is ``(rows, 2 * w)``."""
    rows, two_w = _rows_of("x", x)
    if two_w % 2:
        raise ValueError("the last dimension of x must be even")
    _check_scan(x.dtype, {"x": (x, (rows, two_w))})
    y = x.new_empty((rows, two_w // 2))
    _alrust_rs.glu_fwd_at(
        x.dtype is torch.float64, kind, (rows, two_w // 2), (x.data_ptr(), y.data_ptr())
    )
    return y


def glu_backward(kind: str, x: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
    """Gradient of :func:`glu_forward` with respect to ``x``."""
    rows, two_w = _rows_of("x", x)
    if two_w % 2:
        raise ValueError("the last dimension of x must be even")
    _check_scan(x.dtype, {"x": (x, (rows, two_w)), "g": (g, (rows, two_w // 2))})
    gx = torch.empty_like(x)
    _alrust_rs.glu_bwd_at(
        x.dtype is torch.float64,
        kind,
        (rows, two_w // 2),
        (x.data_ptr(), g.data_ptr(), gx.data_ptr()),
    )
    return gx


def sparsemax_forward(z: torch.Tensor) -> torch.Tensor:
    """Sparsemax of every row of ``z`` (``(rows, width)``)."""
    rows, width = _rows_of("z", z)
    _check_scan(z.dtype, {"z": (z, (rows, width))})
    y = torch.empty_like(z)
    _alrust_rs.sparsemax_fwd_at(
        z.dtype is torch.float64, (rows, width), (z.data_ptr(), y.data_ptr())
    )
    return y


def sparsemax_backward(y: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
    """Gradient of :func:`sparsemax_forward` from its output ``y``."""
    rows, width = _rows_of("y", y)
    _check_scan(y.dtype, {"y": (y, (rows, width)), "g": (g, (rows, width))})
    gz = torch.empty_like(y)
    _alrust_rs.sparsemax_bwd_at(
        y.dtype is torch.float64, (rows, width), (y.data_ptr(), g.data_ptr(), gz.data_ptr())
    )
    return gz


def rms_norm_forward(
    x: torch.Tensor, weight: torch.Tensor | None, eps: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """RMSNorm of every row of ``x`` (``(rows, width)``); returns ``(y, 1 / rms)``."""
    rows, width = _rows_of("x", x)
    named: dict[str, tuple[torch.Tensor, tuple[int, ...]]] = {"x": (x, (rows, width))}
    if weight is not None:
        named["weight"] = (weight, (width,))
    _check_scan(x.dtype, named)
    y, r = torch.empty_like(x), x.new_empty((rows,))
    _alrust_rs.rms_norm_fwd_at(
        x.dtype is torch.float64,
        (rows, width),
        float(eps),
        weight is not None,
        (x.data_ptr(), _addr(weight), y.data_ptr(), r.data_ptr()),
    )
    return y, r


def rms_norm_backward(
    x: torch.Tensor, weight: torch.Tensor | None, r: torch.Tensor, g: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Gradients of :func:`rms_norm_forward`: ``(dx, dweight)``, ``dweight`` None without weight."""
    rows, width = _rows_of("x", x)
    named: dict[str, tuple[torch.Tensor, tuple[int, ...]]] = {
        "x": (x, (rows, width)),
        "r": (r, (rows,)),
        "g": (g, (rows, width)),
    }
    if weight is not None:
        named["weight"] = (weight, (width,))
    _check_scan(x.dtype, named)
    gx = torch.empty_like(x)
    gw = None if weight is None else torch.empty_like(weight)
    _alrust_rs.rms_norm_bwd_at(
        x.dtype is torch.float64,
        (rows, width),
        weight is not None,
        (_addr(weight), x.data_ptr(), r.data_ptr(), g.data_ptr(), gx.data_ptr(), _addr(gw)),
    )
    return gx, gw


# Batch B2 backfill: activations, softmax, normalizations, dropout, losses (``b2x.rs``)

Named = dict[str, tuple[torch.Tensor, tuple[int, ...]]]


def _ints(name: str, t: torch.Tensor, shape: tuple[int, ...]) -> None:
    if type(t) not in _PLAIN or not t.is_cpu or t.dtype is not torch.int64 or not t.is_contiguous():
        raise TypeError(f"{name}: expected a contiguous int64 CPU tensor")
    if tuple(t.shape) != shape:
        raise ValueError(f"{name}: expected shape {shape}, got {tuple(t.shape)}")


def _f64(t: torch.Tensor) -> bool:
    return t.dtype is torch.float64


def unary_forward(kind: str, x: torch.Tensor, p0: float = 0.0, p1: float = 0.0) -> torch.Tensor:
    """Element-wise activation ``kind`` of ``x`` (any shape, contiguous)."""
    _check_scan(x.dtype, {"x": (x, tuple(x.shape))})
    y = torch.empty_like(x)
    _alrust_rs.unary_fwd_at(_f64(x), kind, (p0, p1), x.numel(), (x.data_ptr(), y.data_ptr()))
    return y


def unary_backward(
    kind: str, x: torch.Tensor, g: torch.Tensor, p0: float = 0.0, p1: float = 0.0
) -> torch.Tensor:
    shape = tuple(x.shape)
    _check_scan(x.dtype, {"x": (x, shape), "g": (g, shape)})
    gx = torch.empty_like(x)
    _alrust_rs.unary_bwd_at(
        _f64(x), kind, (p0, p1), x.numel(), (x.data_ptr(), g.data_ptr(), gx.data_ptr())
    )
    return gx


def unary_backward_from_output(kind: str, y: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
    """Gradient of ``tanh`` or ``sigmoid`` from the forward output ``y`` (no ``exp``)."""
    shape = tuple(y.shape)
    _check_scan(y.dtype, {"y": (y, shape), "g": (g, shape)})
    gx = torch.empty_like(y)
    _alrust_rs.unary_out_bwd_at(
        _f64(y), kind, y.numel(), (y.data_ptr(), g.data_ptr(), gx.data_ptr())
    )
    return gx


def prelu_forward(x: torch.Tensor, w: torch.Tensor, shape: tuple[int, int, int]) -> torch.Tensor:
    """PReLU of ``x`` seen as ``shape = (outer, channels, inner)`` with slopes ``w``."""
    _check_scan(x.dtype, {"x": (x, tuple(x.shape)), "w": (w, (w.numel(),))})
    if x.numel() != shape[0] * shape[1] * shape[2]:
        raise ValueError("x does not have the stated shape")
    y = torch.empty_like(x)
    _alrust_rs.prelu_fwd_at(_f64(x), shape, w.numel(), (w.data_ptr(), x.data_ptr(), y.data_ptr()))
    return y


def prelu_backward(
    x: torch.Tensor, w: torch.Tensor, g: torch.Tensor, shape: tuple[int, int, int]
) -> tuple[torch.Tensor, torch.Tensor]:
    _check_scan(
        x.dtype, {"x": (x, tuple(x.shape)), "g": (g, tuple(x.shape)), "w": (w, (w.numel(),))}
    )
    if x.numel() != shape[0] * shape[1] * shape[2]:
        raise ValueError("x does not have the stated shape")
    gx, gw = torch.empty_like(x), torch.empty_like(w)
    _alrust_rs.prelu_bwd_at(
        _f64(x),
        shape,
        w.numel(),
        (w.data_ptr(), x.data_ptr(), g.data_ptr(), gx.data_ptr(), gw.data_ptr()),
    )
    return gx, gw


def softmax_forward(x: torch.Tensor, log: bool, scale: float = 1.0) -> torch.Tensor:
    """Softmax (or log-softmax) of ``scale * x`` over the rows of ``(rows, width)``."""
    rows, width = _rows_of("x", x)
    _check_scan(x.dtype, {"x": (x, (rows, width))})
    y = torch.empty_like(x)
    _alrust_rs.softmax_fwd_at(
        _f64(x), (rows, width), log, float(scale), (x.data_ptr(), y.data_ptr())
    )
    return y


def softmax_backward(
    y: torch.Tensor, g: torch.Tensor, log: bool, scale: float = 1.0
) -> torch.Tensor:
    rows, width = _rows_of("y", y)
    _check_scan(y.dtype, {"y": (y, (rows, width)), "g": (g, (rows, width))})
    gx = torch.empty_like(y)
    _alrust_rs.softmax_bwd_at(
        _f64(y), (rows, width), log, float(scale), (y.data_ptr(), g.data_ptr(), gx.data_ptr())
    )
    return gx


def layer_norm_forward(
    x: torch.Tensor, w: torch.Tensor | None, b: torch.Tensor | None, eps: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """LayerNorm over the rows of ``(rows, width)``: ``(y, mean, rstd)``."""
    rows, width = _rows_of("x", x)
    named: Named = {"x": (x, (rows, width))}
    for name, p in (("weight", w), ("bias", b)):
        if p is not None:
            named[name] = (p, (width,))
    _check_scan(x.dtype, named)
    y, mean, rstd = torch.empty_like(x), x.new_empty((rows,)), x.new_empty((rows,))
    _alrust_rs.layer_norm_fwd_at(
        _f64(x),
        (rows, width),
        float(eps),
        (w is not None, b is not None),
        (_addr(w), _addr(b), x.data_ptr(), y.data_ptr(), mean.data_ptr(), rstd.data_ptr()),
    )
    return y, mean, rstd


def layer_norm_backward(
    x: torch.Tensor,
    w: torch.Tensor | None,
    mean: torch.Tensor,
    rstd: torch.Tensor,
    g: torch.Tensor,
    want_w: bool,
    want_b: bool,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    rows, width = _rows_of("x", x)
    named: Named = {
        "x": (x, (rows, width)),
        "g": (g, (rows, width)),
        "mean": (mean, (rows,)),
        "rstd": (rstd, (rows,)),
    }
    if w is not None:
        named["weight"] = (w, (width,))
    _check_scan(x.dtype, named)
    gx = torch.empty_like(x)
    gw = x.new_empty((width,)) if want_w else None
    gb = x.new_empty((width,)) if want_b else None
    _alrust_rs.layer_norm_bwd_at(
        _f64(x),
        (rows, width),
        (w is not None, want_w, want_b),
        (
            _addr(w),
            x.data_ptr(),
            mean.data_ptr(),
            rstd.data_ptr(),
            g.data_ptr(),
            gx.data_ptr(),
            _addr(gw),
            _addr(gb),
        ),
    )
    return gx, gw, gb


def _ncs(x: torch.Tensor) -> tuple[int, int, int]:
    if x.dim() != 3:
        raise ValueError(f"x must be (n, c, s), got {tuple(x.shape)}")
    return int(x.shape[0]), int(x.shape[1]), int(x.shape[2])


def group_norm_forward(
    x: torch.Tensor, groups: int, w: torch.Tensor | None, b: torch.Tensor | None, eps: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """GroupNorm of ``(n, c, s)``: ``(y, mean, rstd)`` with ``(n * groups,)`` statistics."""
    n, c, s = _ncs(x)
    named: Named = {"x": (x, (n, c, s))}
    for name, p in (("weight", w), ("bias", b)):
        if p is not None:
            named[name] = (p, (c,))
    _check_scan(x.dtype, named)
    y, mean, rstd = torch.empty_like(x), x.new_empty((n * groups,)), x.new_empty((n * groups,))
    _alrust_rs.group_norm_fwd_at(
        _f64(x),
        (n, c, s, groups),
        float(eps),
        (w is not None, b is not None),
        (_addr(w), _addr(b), x.data_ptr(), y.data_ptr(), mean.data_ptr(), rstd.data_ptr()),
    )
    return y, mean, rstd


def group_norm_backward(
    x: torch.Tensor,
    groups: int,
    w: torch.Tensor | None,
    mean: torch.Tensor,
    rstd: torch.Tensor,
    g: torch.Tensor,
    want_w: bool,
    want_b: bool,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    n, c, s = _ncs(x)
    named: Named = {
        "x": (x, (n, c, s)),
        "g": (g, (n, c, s)),
        "mean": (mean, (n * groups,)),
        "rstd": (rstd, (n * groups,)),
    }
    if w is not None:
        named["weight"] = (w, (c,))
    _check_scan(x.dtype, named)
    gx = torch.empty_like(x)
    gw = x.new_empty((c,)) if want_w else None
    gb = x.new_empty((c,)) if want_b else None
    _alrust_rs.group_norm_bwd_at(
        _f64(x),
        (n, c, s, groups),
        (w is not None, want_w, want_b),
        (
            _addr(w),
            x.data_ptr(),
            mean.data_ptr(),
            rstd.data_ptr(),
            g.data_ptr(),
            gx.data_ptr(),
            _addr(gw),
            _addr(gb),
        ),
    )
    return gx, gw, gb


def batch_norm_train(
    x: torch.Tensor,
    w: torch.Tensor | None,
    b: torch.Tensor | None,
    running_mean: torch.Tensor | None,
    running_var: torch.Tensor | None,
    eps: float,
    momentum: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """BatchNorm of ``(n, c, s)`` with batch statistics; updates the running statistics in place.
    Returns ``(y, mean, invstd)``."""
    n, c, s = _ncs(x)
    named: Named = {"x": (x, (n, c, s))}
    for name, p in (
        ("weight", w),
        ("bias", b),
        ("running_mean", running_mean),
        ("running_var", running_var),
    ):
        if p is not None:
            named[name] = (p, (c,))
    _check_scan(x.dtype, named)
    y, mean, invstd = torch.empty_like(x), x.new_empty((c,)), x.new_empty((c,))
    _alrust_rs.batch_norm_train_at(
        _f64(x),
        (n, c, s),
        (float(eps), float(momentum)),
        (w is not None, b is not None, running_mean is not None, running_var is not None),
        (
            _addr(w),
            _addr(b),
            x.data_ptr(),
            y.data_ptr(),
            mean.data_ptr(),
            invstd.data_ptr(),
            _addr(running_mean),
            _addr(running_var),
        ),
    )
    return y, mean, invstd


def batch_norm_eval(
    x: torch.Tensor,
    w: torch.Tensor | None,
    b: torch.Tensor | None,
    mean: torch.Tensor,
    invstd: torch.Tensor,
) -> torch.Tensor:
    n, c, s = _ncs(x)
    named: Named = {"x": (x, (n, c, s)), "mean": (mean, (c,)), "invstd": (invstd, (c,))}
    for name, p in (("weight", w), ("bias", b)):
        if p is not None:
            named[name] = (p, (c,))
    _check_scan(x.dtype, named)
    y = torch.empty_like(x)
    _alrust_rs.batch_norm_eval_at(
        _f64(x),
        (n, c, s),
        (w is not None, b is not None),
        (_addr(w), _addr(b), mean.data_ptr(), invstd.data_ptr(), x.data_ptr(), y.data_ptr()),
    )
    return y


def batch_norm_backward(
    x: torch.Tensor,
    w: torch.Tensor | None,
    mean: torch.Tensor,
    invstd: torch.Tensor,
    g: torch.Tensor,
    training: bool,
    want_w: bool,
    want_b: bool,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    n, c, s = _ncs(x)
    named: Named = {
        "x": (x, (n, c, s)),
        "g": (g, (n, c, s)),
        "mean": (mean, (c,)),
        "invstd": (invstd, (c,)),
    }
    if w is not None:
        named["weight"] = (w, (c,))
    _check_scan(x.dtype, named)
    gx = torch.empty_like(x)
    gw = x.new_empty((c,)) if want_w else None
    gb = x.new_empty((c,)) if want_b else None
    _alrust_rs.batch_norm_bwd_at(
        _f64(x),
        (n, c, s),
        training,
        (w is not None, want_w, want_b),
        (
            _addr(w),
            x.data_ptr(),
            mean.data_ptr(),
            invstd.data_ptr(),
            g.data_ptr(),
            gx.data_ptr(),
            _addr(gw),
            _addr(gb),
        ),
    )
    return gx, gw, gb


def lrn(
    x: torch.Tensor, size: int, alpha: float, beta: float, k: float, g: torch.Tensor | None = None
) -> torch.Tensor:
    """LocalResponseNorm of ``(n, c, s)``; with ``g``, its gradient instead."""
    n, c, s = _ncs(x)
    named: Named = {"x": (x, (n, c, s))}
    if g is not None:
        named["g"] = (g, (n, c, s))
    _check_scan(x.dtype, named)
    out = torch.empty_like(x)
    _alrust_rs.lrn_at(
        _f64(x),
        g is not None,
        (n, c, s, size),
        (float(alpha), float(beta), float(k)),
        (x.data_ptr(), _addr(g), out.data_ptr()),
    )
    return out


def weight_norm_forward(v: torch.Tensor, g: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``w = g * v / ||v||`` per row of ``(rows, cols)``: ``(w, norms)``."""
    rows, cols = _rows_of("v", v)
    _check_scan(v.dtype, {"v": (v, (rows, cols)), "g": (g, (rows,))})
    w, norms = torch.empty_like(v), v.new_empty((rows,))
    _alrust_rs.weight_norm_fwd_at(
        _f64(v), (rows, cols), (v.data_ptr(), g.data_ptr(), w.data_ptr(), norms.data_ptr())
    )
    return w, norms


def weight_norm_backward(
    v: torch.Tensor, g: torch.Tensor, norms: torch.Tensor, gw: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    rows, cols = _rows_of("v", v)
    _check_scan(
        v.dtype,
        {
            "v": (v, (rows, cols)),
            "g": (g, (rows,)),
            "norms": (norms, (rows,)),
            "gw": (gw, (rows, cols)),
        },
    )
    gv, gg = torch.empty_like(v), v.new_empty((rows,))
    _alrust_rs.weight_norm_bwd_at(
        _f64(v),
        (rows, cols),
        (v.data_ptr(), g.data_ptr(), norms.data_ptr(), gw.data_ptr(), gv.data_ptr(), gg.data_ptr()),
    )
    return gv, gg


def spectral_norm_forward(
    w: torch.Tensor, u: torch.Tensor, v: torch.Tensor, iters: int, eps: float
) -> tuple[torch.Tensor, float]:
    """``W / sigma`` of a ``(rows, cols)`` weight; ``u`` and ``v`` are updated in place."""
    rows, cols = _rows_of("w", w)
    _check_scan(w.dtype, {"w": (w, (rows, cols)), "u": (u, (rows,)), "v": (v, (cols,))})
    out = torch.empty_like(w)
    sigma = _alrust_rs.spectral_norm_fwd_at(
        _f64(w),
        (rows, cols),
        int(iters),
        float(eps),
        (w.data_ptr(), u.data_ptr(), v.data_ptr(), out.data_ptr()),
    )
    return out, float(sigma)


def spectral_norm_backward(
    w: torch.Tensor, u: torch.Tensor, v: torch.Tensor, sigma: float, g: torch.Tensor
) -> torch.Tensor:
    rows, cols = _rows_of("w", w)
    _check_scan(
        w.dtype,
        {"w": (w, (rows, cols)), "u": (u, (rows,)), "v": (v, (cols,)), "g": (g, (rows, cols))},
    )
    gw = torch.empty_like(w)
    _alrust_rs.spectral_norm_bwd_at(
        _f64(w),
        (rows, cols),
        float(sigma),
        (w.data_ptr(), u.data_ptr(), v.data_ptr(), g.data_ptr(), gw.data_ptr()),
    )
    return gw


def dropout_forward(x: torch.Tensor, p: float, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Dropout of ``x``: ``(y, mask)`` with a ``uint8`` mask."""
    _check_scan(x.dtype, {"x": (x, tuple(x.shape))})
    y = torch.empty_like(x)
    mask = torch.empty(x.shape, dtype=torch.uint8)
    _alrust_rs.dropout_fwd_at(
        _f64(x), x.numel(), float(p), int(seed), (x.data_ptr(), y.data_ptr(), mask.data_ptr())
    )
    return y, mask


def dropout_backward(mask: torch.Tensor, g: torch.Tensor, p: float) -> torch.Tensor:
    _check_scan(g.dtype, {"g": (g, tuple(mask.shape))})
    if mask.dtype is not torch.uint8 or not mask.is_contiguous() or not mask.is_cpu:
        raise TypeError("mask must be a contiguous uint8 CPU tensor")
    gx = torch.empty_like(g)
    _alrust_rs.dropout_bwd_at(
        _f64(g), g.numel(), float(p), (mask.data_ptr(), g.data_ptr(), gx.data_ptr())
    )
    return gx


def scale_rows(x: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    """``x[row] * s[row]`` for ``x`` of ``(rows, width)``."""
    rows, width = _rows_of("x", x)
    _check_scan(x.dtype, {"x": (x, (rows, width)), "s": (s, (rows,))})
    y = torch.empty_like(x)
    _alrust_rs.scale_rows_at(_f64(x), (rows, width), (s.data_ptr(), x.data_ptr(), y.data_ptr()))
    return y


def point_loss_forward(
    kind: str,
    a: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor | None,
    p0: float,
    p1: float,
    divisor: float,
) -> float:
    """Sum of the point-wise loss ``kind`` over the elements, over ``divisor``."""
    shape = tuple(a.shape)
    named: Named = {"a": (a, shape), "b": (b, shape)}
    if c is not None:
        named["c"] = (c, shape)
    _check_scan(a.dtype, named)
    return float(
        _alrust_rs.point_loss_fwd_at(
            _f64(a),
            kind,
            (float(p0), float(p1)),
            a.numel(),
            float(divisor),
            (a.data_ptr(), b.data_ptr(), _addr(c)),
        )
    )


def point_loss_backward(
    kind: str,
    a: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor | None,
    p0: float,
    p1: float,
    scale: float,
    want: tuple[bool, bool, bool],
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    shape = tuple(a.shape)
    named: Named = {"a": (a, shape), "b": (b, shape)}
    if c is not None:
        named["c"] = (c, shape)
    _check_scan(a.dtype, named)
    ga, gb, gc = (torch.empty_like(a) if w else None for w in want)
    _alrust_rs.point_loss_bwd_at(
        _f64(a),
        kind,
        (float(p0), float(p1)),
        a.numel(),
        float(scale),
        (a.data_ptr(), b.data_ptr(), _addr(c), _addr(ga), _addr(gb), _addr(gc)),
    )
    return ga, gb, gc


def class_loss_forward(
    kind: str, x: torch.Tensor, t: torch.Tensor, p0: float, p1: float, divisor: float
) -> float:
    rows, width = _rows_of("x", x)
    _check_scan(x.dtype, {"x": (x, (rows, width))})
    _ints("target", t, (rows,))
    return float(
        _alrust_rs.class_loss_fwd_at(
            _f64(x),
            kind,
            (float(p0), float(p1)),
            (rows, width),
            float(divisor),
            (x.data_ptr(), t.data_ptr()),
        )
    )


def class_loss_backward(
    kind: str, x: torch.Tensor, t: torch.Tensor, p0: float, p1: float, scale: float
) -> torch.Tensor:
    rows, width = _rows_of("x", x)
    _check_scan(x.dtype, {"x": (x, (rows, width))})
    _ints("target", t, (rows,))
    gx = torch.empty_like(x)
    _alrust_rs.class_loss_bwd_at(
        _f64(x),
        kind,
        (float(p0), float(p1)),
        (rows, width),
        float(scale),
        (x.data_ptr(), t.data_ptr(), gx.data_ptr()),
    )
    return gx


def tversky(
    p: torch.Tensor,
    t: torch.Tensor,
    alpha: float,
    beta: float,
    eps: float,
    g: torch.Tensor | None = None,
) -> torch.Tensor:
    """Tversky loss of each row of ``(rows, width)``; with per-row ``g``, its gradient in ``p``."""
    rows, width = _rows_of("p", p)
    named: Named = {"p": (p, (rows, width)), "t": (t, (rows, width))}
    if g is not None:
        named["g"] = (g, (rows,))
    _check_scan(p.dtype, named)
    out = torch.empty_like(p) if g is not None else p.new_empty((rows,))
    _alrust_rs.tversky_at(
        _f64(p),
        g is not None,
        (rows, width),
        (float(alpha), float(beta), float(eps)),
        (p.data_ptr(), t.data_ptr(), _addr(g), out.data_ptr()),
    )
    return out


def cosine_embedding(
    x1: torch.Tensor,
    x2: torch.Tensor,
    y: torch.Tensor,
    margin: float,
    g: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Per-row cosine embedding loss, or with ``g`` the gradients ``(g1, g2)``."""
    rows, width = _rows_of("x1", x1)
    named: Named = {"x1": (x1, (rows, width)), "x2": (x2, (rows, width)), "y": (y, (rows,))}
    if g is not None:
        named["g"] = (g, (rows,))
    _check_scan(x1.dtype, named)
    if g is None:
        out = x1.new_empty((rows,))
        _alrust_rs.cosine_embedding_at(
            _f64(x1),
            False,
            (rows, width),
            float(margin),
            (x1.data_ptr(), x2.data_ptr(), y.data_ptr(), 0, out.data_ptr(), 0),
        )
        return out, None
    g1, g2 = torch.empty_like(x1), torch.empty_like(x2)
    _alrust_rs.cosine_embedding_at(
        _f64(x1),
        True,
        (rows, width),
        float(margin),
        (x1.data_ptr(), x2.data_ptr(), y.data_ptr(), g.data_ptr(), g1.data_ptr(), g2.data_ptr()),
    )
    return g1, g2


def triplet(
    a: torch.Tensor,
    p: torch.Tensor,
    n: torch.Tensor,
    margin: float,
    eps: float,
    swap: bool,
    g: torch.Tensor | None = None,
) -> tuple[torch.Tensor, ...]:
    """Per-row triplet loss, or with ``g`` the gradients ``(ga, gp, gn)``."""
    rows, width = _rows_of("anchor", a)
    named: Named = {"a": (a, (rows, width)), "p": (p, (rows, width)), "n": (n, (rows, width))}
    if g is not None:
        named["g"] = (g, (rows,))
    _check_scan(a.dtype, named)
    if g is None:
        out = a.new_empty((rows,))
        _alrust_rs.triplet_at(
            _f64(a),
            False,
            (rows, width),
            (float(margin), float(eps), bool(swap)),
            (a.data_ptr(), p.data_ptr(), n.data_ptr(), 0, out.data_ptr(), 0, 0),
        )
        return (out,)
    ga, gp, gn = torch.empty_like(a), torch.empty_like(p), torch.empty_like(n)
    _alrust_rs.triplet_at(
        _f64(a),
        True,
        (rows, width),
        (float(margin), float(eps), bool(swap)),
        (
            a.data_ptr(),
            p.data_ptr(),
            n.data_ptr(),
            g.data_ptr(),
            ga.data_ptr(),
            gp.data_ptr(),
            gn.data_ptr(),
        ),
    )
    return ga, gp, gn


def vicreg(
    za: torch.Tensor,
    zb: torch.Tensor,
    coeffs: tuple[float, float, float, float, float],
    want_grad: bool,
) -> tuple[float, torch.Tensor | None, torch.Tensor | None]:
    n, d = _rows_of("za", za)
    _check_scan(za.dtype, {"za": (za, (n, d)), "zb": (zb, (n, d))})
    ga = torch.empty_like(za) if want_grad else None
    gb = torch.empty_like(zb) if want_grad else None
    loss = _alrust_rs.vicreg_at(
        _f64(za),
        (n, d),
        tuple(float(c) for c in coeffs),
        want_grad,
        (za.data_ptr(), zb.data_ptr(), _addr(ga), _addr(gb)),
    )
    return float(loss), ga, gb


def barlow_twins(
    za: torch.Tensor, zb: torch.Tensor, lambd: float, eps: float, want_grad: bool
) -> tuple[float, torch.Tensor | None, torch.Tensor | None]:
    n, d = _rows_of("za", za)
    _check_scan(za.dtype, {"za": (za, (n, d)), "zb": (zb, (n, d))})
    ga = torch.empty_like(za) if want_grad else None
    gb = torch.empty_like(zb) if want_grad else None
    loss = _alrust_rs.barlow_twins_at(
        _f64(za),
        (n, d),
        (float(lambd), float(eps)),
        want_grad,
        (za.data_ptr(), zb.data_ptr(), _addr(ga), _addr(gb)),
    )
    return float(loss), ga, gb


def dino(
    s: torch.Tensor,
    t: torch.Tensor,
    center: torch.Tensor,
    student_temp: float,
    teacher_temp: float,
    want_grad: bool,
) -> tuple[float, torch.Tensor | None]:
    if s.dim() != 3 or t.dim() != 3:
        raise ValueError("student and teacher must be (views, n, k)")
    vs, n, k = (int(v) for v in s.shape)
    vt = int(t.shape[0])
    _check_scan(s.dtype, {"s": (s, (vs, n, k)), "t": (t, (vt, n, k)), "center": (center, (k,))})
    gs = torch.empty_like(s) if want_grad else None
    loss = _alrust_rs.dino_at(
        _f64(s),
        (vs, vt, n, k),
        (float(student_temp), float(teacher_temp)),
        want_grad,
        (s.data_ptr(), t.data_ptr(), center.data_ptr(), _addr(gs)),
    )
    return float(loss), gs


def ctc(
    log_probs: torch.Tensor,
    targets: torch.Tensor,
    input_lengths: torch.Tensor,
    target_lengths: torch.Tensor,
    blank: int,
    zero_infinity: bool,
    weights: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Per-sample CTC negative log likelihood (``float64``) and, with ``weights`` (``float64``,
    one per sample), the gradient of their weighted sum with respect to ``log_probs``."""
    if log_probs.dim() != 3:
        raise ValueError("log_probs must be (T, N, C)")
    t, n, c = (int(v) for v in log_probs.shape)
    _check_scan(log_probs.dtype, {"log_probs": (log_probs, (t, n, c))})
    _ints("targets", targets, (targets.numel(),))
    _ints("input_lengths", input_lengths, (n,))
    _ints("target_lengths", target_lengths, (n,))
    nll = torch.empty(n, dtype=torch.float64)
    grad = None
    if weights is not None:
        if (
            weights.dtype is not torch.float64
            or tuple(weights.shape) != (n,)
            or not direct(weights)
        ):
            raise TypeError("weights must be a float64 CPU tensor of one value per sample")
        grad = torch.empty_like(log_probs)
    _alrust_rs.ctc_at(
        _f64(log_probs),
        (t, n, c, int(blank)),
        targets.numel(),
        bool(zero_infinity),
        weights is not None,
        (
            log_probs.data_ptr(),
            targets.data_ptr(),
            input_lengths.data_ptr(),
            target_lengths.data_ptr(),
            nll.data_ptr(),
            _addr(weights),
            _addr(grad),
        ),
    )
    return nll, grad
