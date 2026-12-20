# SPDX-License-Identifier: MIT OR Apache-2.0
"""GRU for variable-length input: any number of layers, both directions, dropout.

Rust runs only for the packed batches described in :func:`alrust.router.use_rust_gated`, everything
else runs in ``torch.nn.GRU``.
"""

from __future__ import annotations

from typing import Any, cast

import torch
import torch.nn as nn
from torch.autograd.function import once_differentiable
from torch.nn.utils.rnn import PackedSequence

from . import _gated, _raw
from ._gated import Steps


class _GRUFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        steps: Steps,
        h_0: torch.Tensor,
        *weights: torch.Tensor | None,
    ) -> tuple[torch.Tensor, ...]:
        plain = [None if t is None else _raw.plain(t) for t in (x, h_0, *weights)]
        _raw.require_direct(*plain)
        data, h = (cast(torch.Tensor, t) for t in plain[:2])
        weight_tuple = cast(_raw.GruWeights, tuple(plain[2:]))
        y, h_n, gates = _raw.gru_forward(data, steps, h, weight_tuple, tape=True)
        ctx.steps = steps
        ctx.save_for_backward(x, h_0, *weights, y, gates)
        return y, h_n

    @staticmethod
    @once_differentiable
    def backward(
        ctx: Any, *grad_outputs: torch.Tensor
    ) -> tuple[torch.Tensor | None, ...]:
        # PyTorch fills in zeros for outputs that were not used.
        saved = [None if t is None else _raw.plain(t) for t in ctx.saved_tensors]
        grads = tuple(_raw.plain(g) for g in grad_outputs)
        _raw.require_direct(*saved, *grads)
        x, h_0 = (cast(torch.Tensor, t) for t in saved[:2])
        need = ctx.needs_input_grad
        dx, *rest = _raw.gru_backward(
            cast(tuple[torch.Tensor, torch.Tensor], grads),
            x,
            ctx.steps,
            h_0,
            cast(_raw.GruWeights, tuple(saved[2:6])),
            cast(tuple[torch.Tensor, torch.Tensor], tuple(saved[6:])),
            (need[0], *need[2:]),
        )
        return dx, None, *rest


class AlRustGRU(nn.GRU):
    """Drop-in replacement for ``torch.nn.GRU``.

    Parameters, ``state_dict``, initialization, results and input checks are those of ``nn.GRU``.
    """

    def __init__(self, input_size: int, hidden_size: int, **kwargs: Any) -> None:
        super().__init__(input_size, hidden_size, **kwargs)
        _gated.check_supported(self)

    @classmethod
    def from_torch(cls, gru: nn.GRU) -> AlRustGRU:
        """An ``AlRustGRU`` with a copy of the weights of ``gru``."""
        new = cls(**_gated.options(gru))
        new.load_state_dict(gru.state_dict())
        return new

    def load_from_torch(self, gru: nn.GRU) -> AlRustGRU:
        """Copy the weights of ``gru``, which must have the same shape, into this module."""
        self.load_state_dict(gru.state_dict())
        return self

    def forward(  # type: ignore[override]
        self, input: torch.Tensor | PackedSequence, hx: torch.Tensor | None = None
    ) -> tuple[torch.Tensor | PackedSequence, torch.Tensor]:
        out = _gated.run(self, input, hx, 1, _kernel)
        if out is not None:
            return out
        with _gated.native_rnn_fallback():
            return super().forward(input, hx)


def _kernel(
    x: torch.Tensor, states: list[torch.Tensor], weights: list[Any], steps: Steps
) -> tuple[torch.Tensor, ...]:
    (h_0,) = states
    if _gated.needs_grad(x, h_0, *weights):
        return _GRUFn.apply(x, steps, h_0, *weights)  # type: ignore[no-any-return]
    weight_tuple = cast(_raw.GruWeights, tuple(weights))
    return tuple(_raw.gru_forward(x, steps, h_0, weight_tuple, tape=False))
