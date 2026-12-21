# SPDX-License-Identifier: MIT OR Apache-2.0
"""LSTM for variable-length input and for inference on few sequences, with layers and dropout.

Rust runs the packed batches described in :func:`alrust.router.use_rust_gated` and the small dense
ones in :func:`alrust.router.use_rust_dense_lstm`. Everything else runs in ``torch.nn.LSTM``.
"""

from __future__ import annotations

from typing import Any, cast

import torch
import torch.nn as nn
from torch.autograd.function import once_differentiable
from torch.nn.utils.rnn import PackedSequence

from . import _gated, _raw
from ._gated import Steps

State = tuple[torch.Tensor, torch.Tensor]


class _LSTMFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        steps: Steps,
        h_0: torch.Tensor,
        c_0: torch.Tensor,
        *weights: torch.Tensor | None,
    ) -> tuple[torch.Tensor, ...]:
        plain = [None if t is None else _raw.plain(t) for t in (x, h_0, c_0, *weights)]
        _raw.require_direct(*plain)
        data, h, c = (cast(torch.Tensor, t) for t in plain[:3])
        y, h_n, c_n, gates, cells = _raw.lstm_forward(
            data, steps, h, c, cast(_raw.LstmWeights, tuple(plain[3:])), tape=True
        )
        ctx.steps = steps
        ctx.save_for_backward(x, h_0, c_0, *weights, y, gates, cells)
        return y, h_n, c_n

    @staticmethod
    @once_differentiable
    def backward(ctx: Any, *grad_outputs: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
        # PyTorch fills in zeros for outputs that were not used.
        saved = [None if t is None else _raw.plain(t) for t in ctx.saved_tensors]
        grads = tuple(_raw.plain(g) for g in grad_outputs)
        _raw.require_direct(*saved, *grads)
        x, h_0, c_0 = (cast(torch.Tensor, t) for t in saved[:3])
        need = ctx.needs_input_grad
        dx, dh_0, dc_0, dw_ih, dw_hh, db = _raw.lstm_backward(
            cast(tuple[torch.Tensor, torch.Tensor, torch.Tensor], grads),
            x,
            ctx.steps,
            h_0,
            c_0,
            cast(_raw.LstmWeights, tuple(saved[3:7])),
            cast(tuple[torch.Tensor, torch.Tensor, torch.Tensor], tuple(saved[7:])),
            (need[0], need[2], need[3], need[4], need[5], need[6] or need[7]),
        )
        db_ih = db if need[6] else None
        # Both biases have the same gradient; they must not share memory.
        db_hh = None if db is None or not need[7] else (db.clone() if need[6] else db)
        return dx, None, dh_0, dc_0, dw_ih, dw_hh, db_ih, db_hh


class AlRustLSTM(nn.LSTM):
    """Drop-in replacement for ``torch.nn.LSTM``. With ``proj_size`` it always runs in PyTorch.

    Parameters, ``state_dict``, initialization, results and input checks are those of ``nn.LSTM``.
    """

    def __init__(self, input_size: int, hidden_size: int, **kwargs: Any) -> None:
        super().__init__(input_size, hidden_size, **kwargs)
        _gated.check_supported(self)

    @classmethod
    def from_torch(cls, lstm: nn.LSTM) -> AlRustLSTM:
        """An ``AlRustLSTM`` with a copy of the weights of ``lstm``."""
        new = cls(**_gated.options(lstm), proj_size=lstm.proj_size)
        new.load_state_dict(lstm.state_dict())
        return new

    def load_from_torch(self, lstm: nn.LSTM) -> AlRustLSTM:
        """Copy the weights of ``lstm``, which must have the same shape, into this module."""
        self.load_state_dict(lstm.state_dict())
        return self

    def forward(  # type: ignore[override]
        self, input: torch.Tensor | PackedSequence, hx: State | None = None
    ) -> tuple[torch.Tensor | PackedSequence, State]:
        out = _gated.run(self, input, hx, 2, _kernel)
        if out is not None:
            return out
        with _gated.native_rnn_fallback():
            return super().forward(input, hx)


def _kernel(
    x: torch.Tensor, states: list[torch.Tensor], weights: list[Any], steps: Steps
) -> tuple[torch.Tensor, ...]:
    h_0, c_0 = states
    if _gated.needs_grad(x, h_0, c_0, *weights):
        return _LSTMFn.apply(x, steps, h_0, c_0, *weights)  # type: ignore[no-any-return]
    weight_tuple = cast(_raw.LstmWeights, tuple(weights))
    return tuple(_raw.lstm_forward(x, steps, h_0, c_0, weight_tuple, tape=False))
