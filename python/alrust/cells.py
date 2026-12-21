# SPDX-License-Identifier: MIT OR Apache-2.0
"""Recurrent layers with an element-wise time loop: minGRU, minLSTM, QRNN, RG-LRU, LRU, IndRNN, SRU.

PyTorch has none of them. They follow the calling convention of ``torch.nn.RNN``::

    output, h_n = layer(input, hx=None)

``input`` is ``(T, B, input_size)``, ``(B, T, input_size)`` with ``batch_first=True``, an unbatched
``(T, input_size)`` tensor, or a ``PackedSequence``. ``hx`` and ``h_n`` are ``(1, B, state)``. Each
layer is one layer in one direction; stack them as you like.

The gate inputs of all steps come from one matrix product in PyTorch; gates, time loop and output
then run in one Rust pass where :func:`alrust.router.use_rust_scan` allows it, in PyTorch otherwise
(see :mod:`alrust.scan`).
"""

from __future__ import annotations

import math
from typing import Any, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import PackedSequence

from . import scan
from .scan import Steps

Input = torch.Tensor | PackedSequence


class _Layout:
    """How the caller's input maps to time-major rows, and back."""

    def __init__(self, input: Input, batch_first: bool, size: int) -> None:
        self.packed = isinstance(input, PackedSequence)
        self.unbatched = False
        self.sorted: torch.Tensor | None = None
        self.unsorted: torch.Tensor | None = None
        self.batch_first = batch_first
        if isinstance(input, PackedSequence):
            self.rows, sizes, self.sorted, self.unsorted = input
            self.steps: Steps = sizes
            self.batch_sizes = sizes
        else:
            x = input
            if x.dim() == 2:
                self.unbatched = True
                x = x.unsqueeze(1)
            elif x.dim() != 3:
                raise ValueError(f"expected a 2D or 3D input, got {x.dim()}D")
            elif batch_first:
                x = x.transpose(0, 1)
            self.steps = (x.shape[0], x.shape[1])
            self.rows = x.reshape(-1, x.shape[-1])
        if self.rows.shape[-1] != size:
            raise ValueError(f"expected input size {size}, got {self.rows.shape[-1]}")

    @property
    def batch(self) -> int:
        if isinstance(self.steps, tuple):
            return self.steps[1]
        return int(self.steps[0]) if self.steps.numel() else 0

    def state(self, hx: torch.Tensor | None, size: int, like: torch.Tensor) -> torch.Tensor | None:
        """``hx`` as ``(batch, size)`` rows in the order of the time-major rows."""
        if hx is None:
            return None
        if self.unbatched:
            if hx.dim() != 2:
                raise ValueError("for unbatched input, hx must be (1, state)")
            hx = hx.unsqueeze(1)
        if hx.shape != (1, self.batch, size):
            raise ValueError(f"hx must be (1, {self.batch}, {size}), got {tuple(hx.shape)}")
        if self.sorted is not None:
            hx = hx.index_select(1, self.sorted)
        return hx[0]

    def output(self, y: torch.Tensor, h_n: torch.Tensor) -> tuple[Input, torch.Tensor]:
        h_n = h_n.unsqueeze(0)
        if isinstance(self.steps, torch.Tensor):
            if self.unsorted is not None:
                h_n = h_n.index_select(1, self.unsorted)
            return PackedSequence(y, self.batch_sizes, self.sorted, self.unsorted), h_n
        out = y.reshape(self.steps[0], self.steps[1], -1)
        if self.unbatched:
            return out.squeeze(1), h_n.squeeze(1)
        return (out.transpose(0, 1) if self.batch_first else out), h_n


class _ElementwiseRNN(nn.Module):
    """Shared input handling. Subclasses implement :meth:`_run` on time-major rows."""

    input_size: int
    hidden_size: int
    batch_first: bool

    def _state_size(self) -> int:
        return self.hidden_size

    def _run(
        self, x: torch.Tensor, steps: Steps, h_0: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        raise NotImplementedError

    def forward(self, input: Input, hx: torch.Tensor | None = None) -> tuple[Input, torch.Tensor]:
        layout = _Layout(input, self.batch_first, self.input_size)
        h_0 = layout.state(hx, self._state_size(), layout.rows)
        y, h_n = self._run(layout.rows, layout.steps, h_0)
        return layout.output(y, h_n)

    def extra_repr(self) -> str:
        extra = ", batch_first=True" if self.batch_first else ""
        return f"{self.input_size}, {self.hidden_size}{extra}"


def _zeros(h_0: torch.Tensor | None, like: torch.Tensor, steps: Steps, size: int) -> torch.Tensor:
    if h_0 is not None:
        return h_0
    batch = steps[1] if isinstance(steps, tuple) else (int(steps[0]) if steps.numel() else 0)
    return like.new_zeros((batch, size))


def previous_rows(steps: Steps, tokens: int, device: torch.device) -> torch.Tensor:
    """For every row, the row of the same sequence one step earlier; ``tokens`` at step 0."""
    if isinstance(steps, tuple):
        t, b = steps
        idx = torch.arange(tokens, device=device) - b
        return torch.where(idx < 0, torch.full_like(idx, tokens), idx)
    sizes = steps.to(device)
    starts = torch.cumsum(sizes, 0) - sizes
    step_of = torch.repeat_interleave(torch.arange(sizes.numel(), device=device), sizes)
    within = torch.arange(tokens, device=device) - starts[step_of]
    prev = starts[(step_of - 1).clamp_min(0)] + within
    return torch.where(step_of == 0, torch.full_like(prev, tokens), prev)


class MinGRU(_ElementwiseRNN):
    """minGRU of Feng et al. (2024), "Were RNNs All We Needed?", in its sequential form::

    z_t = sigmoid(W_z x_t + b_z),  h~_t = W_h x_t + b_h
    h_t = (1 - z_t) * h_{t-1} + z_t * h~_t
    """

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        bias: bool = True,
        batch_first: bool = False,
        device: Any = None,
        dtype: Any = None,
    ) -> None:
        super().__init__()
        self.input_size, self.hidden_size, self.batch_first = input_size, hidden_size, batch_first
        self.linear = nn.Linear(input_size, 2 * hidden_size, bias, device=device, dtype=dtype)

    def _run(
        self, x: torch.Tensor, steps: Steps, h_0: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return scan.cell_scan(
            "mingru", self.linear(x), _zeros(h_0, x, steps, self.hidden_size), steps
        )


class MinLSTM(_ElementwiseRNN):
    """minLSTM of Feng et al. (2024), with normalized gates::

    f_t, i_t = sigmoid(W_f x_t + b_f), sigmoid(W_i x_t + b_i),  h~_t = W_h x_t + b_h
    h_t = f_t / (f_t + i_t) * h_{t-1} + i_t / (f_t + i_t) * h~_t
    """

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        bias: bool = True,
        batch_first: bool = False,
        device: Any = None,
        dtype: Any = None,
    ) -> None:
        super().__init__()
        self.input_size, self.hidden_size, self.batch_first = input_size, hidden_size, batch_first
        self.linear = nn.Linear(input_size, 3 * hidden_size, bias, device=device, dtype=dtype)

    def _run(
        self, x: torch.Tensor, steps: Steps, h_0: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return scan.cell_scan(
            "minlstm", self.linear(x), _zeros(h_0, x, steps, self.hidden_size), steps
        )


class QRNN(_ElementwiseRNN):
    """Quasi-recurrent network of Bradbury et al. (2017) with fo-pooling::

        Z, F, O = tanh, sigmoid, sigmoid of a causal convolution over `window` steps
        c_t = f_t * c_{t-1} + (1 - f_t) * z_t,   h_t = o_t * c_t

    ``hx`` and ``h_n`` are the cell state ``c``. ``window`` is 1 or 2.
    """

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        window: Literal[1, 2] = 2,
        bias: bool = True,
        batch_first: bool = False,
        device: Any = None,
        dtype: Any = None,
    ) -> None:
        super().__init__()
        if window not in (1, 2):
            raise ValueError("window must be 1 or 2")
        self.input_size, self.hidden_size, self.batch_first = input_size, hidden_size, batch_first
        self.window = window
        self.linear = nn.Linear(
            window * input_size, 3 * hidden_size, bias, device=device, dtype=dtype
        )

    def _run(
        self, x: torch.Tensor, steps: Steps, h_0: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.window == 2:
            padded = torch.cat([x, x.new_zeros((1, x.shape[1]))])
            x = torch.cat([x, padded[previous_rows(steps, x.shape[0], x.device)]], dim=1)
        return scan.cell_scan(
            "qrnn", self.linear(x), _zeros(h_0, x, steps, self.hidden_size), steps
        )


class RGLRU(_ElementwiseRNN):
    """Real-Gated Linear Recurrent Unit of Griffin and Hawk (De et al., 2024)::

        r_t = sigmoid(W_a x_t + b_a),  i_t = sigmoid(W_x x_t + b_x)
        a_t = a ** (c * r_t),  a = sigmoid(Lambda),  c = 8
        h_t = a_t * h_{t-1} + sqrt(1 - a_t ** 2) * (i_t * x_t)

    The input size equals the hidden size. The paper uses block-diagonal gate weights; these are
    full. ``a ** c`` starts uniform in [0.9, 0.999], as in the paper.
    """

    def __init__(
        self,
        hidden_size: int,
        c: float = 8.0,
        batch_first: bool = False,
        device: Any = None,
        dtype: Any = None,
    ) -> None:
        super().__init__()
        self.input_size = self.hidden_size = hidden_size
        self.batch_first, self.c = batch_first, c
        kw = {"device": device, "dtype": dtype}
        # Rows 0..H give r_t (W_a, b_a), rows H..2H give i_t (W_x, b_x).
        self.gates = nn.Linear(hidden_size, 2 * hidden_size, **kw)
        self.a_param = nn.Parameter(torch.empty(hidden_size, **kw))
        self.reset_a()

    @torch.no_grad()
    def reset_a(self) -> None:
        a_c = torch.empty_like(self.a_param).uniform_(0.9, 0.999)
        a = a_c ** (1 / self.c)
        self.a_param.copy_(torch.log(a) - torch.log1p(-a))

    def extra_repr(self) -> str:
        return f"{self.hidden_size}, c={self.c}" + (
            ", batch_first=True" if self.batch_first else ""
        )

    def _run(
        self, x: torch.Tensor, steps: Steps, h_0: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return scan.cell_scan(
            "rglru",
            self.gates(x),
            _zeros(h_0, x, steps, self.hidden_size),
            steps,
            x=x,
            p1=self.a_param,
            c=self.c,
        )


class LRU(_ElementwiseRNN):
    """Linear Recurrent Unit of Orvieto et al. (2023)::

        lambda = exp(-exp(nu) + i exp(theta))            (one complex value per state)
        h_t = lambda * h_{t-1} + exp(gamma) * (B x_t)    (complex)
        y_t = Re(C h_t) + D * x_t

    The output has ``input_size`` values. ``hx`` and ``h_n`` are complex, ``(1, B, state_size)``.
    ``|lambda|`` starts uniform on the ring ``[r_min, r_max]``, as in the paper.
    """

    def __init__(
        self,
        input_size: int,
        state_size: int,
        r_min: float = 0.9,
        r_max: float = 0.999,
        max_phase: float = 2 * math.pi,
        batch_first: bool = False,
        device: Any = None,
        dtype: Any = None,
    ) -> None:
        super().__init__()
        self.input_size, self.hidden_size, self.batch_first = input_size, state_size, batch_first
        self.r_min, self.r_max, self.max_phase = r_min, r_max, max_phase
        kw = {"device": device, "dtype": dtype}
        n = state_size
        self.nu_log = nn.Parameter(torch.empty(n, **kw))
        self.theta_log = nn.Parameter(torch.empty(n, **kw))
        self.gamma_log = nn.Parameter(torch.empty(n, **kw))
        self.B_re = nn.Parameter(torch.empty(n, input_size, **kw))
        self.B_im = nn.Parameter(torch.empty(n, input_size, **kw))
        self.C_re = nn.Parameter(torch.empty(input_size, n, **kw))
        self.C_im = nn.Parameter(torch.empty(input_size, n, **kw))
        self.D = nn.Parameter(torch.empty(input_size, **kw))
        self.reset_parameters()

    @torch.no_grad()
    def reset_parameters(self) -> None:
        u1, u2 = torch.rand_like(self.nu_log), torch.rand_like(self.theta_log)
        r2 = u1 * (self.r_max**2 - self.r_min**2) + self.r_min**2
        self.nu_log.copy_(torch.log(-0.5 * torch.log(r2)))
        self.theta_log.copy_(torch.log(self.max_phase * u2.clamp_min(1e-6)))
        self.gamma_log.copy_(torch.log(torch.sqrt(1 - r2)))
        for m, fan in ((self.B_re, 2 * self.input_size), (self.B_im, 2 * self.input_size)):
            nn.init.normal_(m, 0, 1 / math.sqrt(fan))
        for m in (self.C_re, self.C_im):
            nn.init.normal_(m, 0, 1 / math.sqrt(self.hidden_size))
        nn.init.normal_(self.D)

    def extra_repr(self) -> str:
        return f"{self.input_size}, state_size={self.hidden_size}" + (
            ", batch_first=True" if self.batch_first else ""
        )

    def forward(self, input: Input, hx: torch.Tensor | None = None) -> tuple[Input, torch.Tensor]:
        layout = _Layout(input, self.batch_first, self.input_size)
        h_0 = None
        if hx is not None:
            if not hx.is_complex():
                raise ValueError("hx of an LRU is complex")
            state = layout.state(hx, self.hidden_size, layout.rows)
            assert state is not None
            h_0 = torch.view_as_real(state).flatten(1)
        y, h_n = self._run(layout.rows, layout.steps, h_0)
        return layout.output(y, torch.view_as_complex(h_n.view(h_n.shape[0], -1, 2)))

    def _run(
        self, x: torch.Tensor, steps: Steps, h_0: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        n = self.hidden_size
        modulus = torch.exp(-torch.exp(self.nu_log))
        phase = torch.exp(self.theta_log)
        a = torch.stack((modulus * torch.cos(phase), modulus * torch.sin(phase)), -1).flatten()
        # One matrix product gives b = exp(gamma) * (B x) as (real, imaginary) pairs, another gives
        # Re(C h) = C_re h_re - C_im h_im.
        gamma = torch.exp(self.gamma_log).unsqueeze(1)
        w_b = torch.stack((self.B_re * gamma, self.B_im * gamma), 1).reshape(2 * n, -1)
        w_c = torch.stack((self.C_re, -self.C_im), -1).reshape(self.input_size, 2 * n)
        h, h_n = scan.complex_columns(a, F.linear(x, w_b), _zeros(h_0, x, steps, 2 * n), steps)
        return torch.addcmul(F.linear(h, w_c), self.D, x), h_n


class IndRNN(_ElementwiseRNN):
    """Independently recurrent network of Li et al. (2018)::

        h_t = act(W x_t + b + u * h_{t-1})      act: relu or tanh

    ``u`` starts uniform in [0, 1]. The paper also bounds ``|u|`` for long sequences; this layer
    does not, so clip it yourself if your sequences need it.
    """

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        nonlinearity: Literal["relu", "tanh"] = "relu",
        bias: bool = True,
        batch_first: bool = False,
        device: Any = None,
        dtype: Any = None,
    ) -> None:
        super().__init__()
        if nonlinearity not in ("relu", "tanh"):
            raise ValueError("nonlinearity must be 'relu' or 'tanh'")
        self.input_size, self.hidden_size, self.batch_first = input_size, hidden_size, batch_first
        self.nonlinearity = nonlinearity
        self.linear = nn.Linear(input_size, hidden_size, bias, device=device, dtype=dtype)
        self.u = nn.Parameter(torch.rand(hidden_size, device=device, dtype=dtype))

    def _run(
        self, x: torch.Tensor, steps: Steps, h_0: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        kind: scan.CellKind = "indrnn_relu" if self.nonlinearity == "relu" else "indrnn_tanh"
        state = _zeros(h_0, x, steps, self.hidden_size)
        return scan.cell_scan(kind, self.linear(x), state, steps, p1=self.u)


class SRU(_ElementwiseRNN):
    """Simple Recurrent Unit of Lei et al. (2018), equations 3 to 7::

        f_t = sigmoid(W_f x_t + v_f * c_{t-1} + b_f)
        r_t = sigmoid(W_r x_t + v_r * c_{t-1} + b_r)
        c_t = f_t * c_{t-1} + (1 - f_t) * (W x_t)
        h_t = r_t * c_t + (1 - r_t) * x_t

    If ``input_size`` differs from ``hidden_size``, the highway term uses a learned projection of
    ``x_t``. The reference implementation's extra scaling of the highway term is not included.
    ``hx`` and ``h_n`` are the cell state ``c``.
    """

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        batch_first: bool = False,
        device: Any = None,
        dtype: Any = None,
    ) -> None:
        super().__init__()
        self.input_size, self.hidden_size, self.batch_first = input_size, hidden_size, batch_first
        kw = {"device": device, "dtype": dtype}
        self.weight = nn.Linear(input_size, 3 * hidden_size, bias=False, **kw)
        self.bias = nn.Parameter(torch.zeros(2 * hidden_size, **kw))
        bound = 1 / math.sqrt(hidden_size)
        self.v_f = nn.Parameter(torch.empty(hidden_size, **kw).uniform_(-bound, bound))
        self.v_r = nn.Parameter(torch.empty(hidden_size, **kw).uniform_(-bound, bound))
        self.highway = (
            None
            if input_size == hidden_size
            else nn.Linear(input_size, hidden_size, bias=False, **kw)
        )

    def _run(
        self, x: torch.Tensor, steps: Steps, h_0: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bias = torch.cat([self.bias.new_zeros(self.hidden_size), self.bias])
        u = F.linear(x, self.weight.weight, bias)
        skip = x if self.highway is None else self.highway(x)
        state = _zeros(h_0, x, steps, self.hidden_size)
        return scan.cell_scan("sru", u, state, steps, x=skip, p1=self.v_f, p2=self.v_r)


__all__ = ["LRU", "QRNN", "RGLRU", "SRU", "IndRNN", "MinGRU", "MinLSTM", "previous_rows"]
