# SPDX-License-Identifier: MIT OR Apache-2.0
"""What AlRustLSTM and AlRustGRU share: the choice between Rust and PyTorch, and the plumbing."""

from __future__ import annotations

import sys
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from functools import wraps
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd.function import once_differentiable
from torch.nn.utils.rnn import PackedSequence

from . import _raw, router
from ._device import resolve_device_mode

Steps = tuple[int, int] | torch.Tensor
# One layer in one direction: (x, states, weights, steps) -> (y, *final states)
Kernel = Callable[[torch.Tensor, list[torch.Tensor], list[Any], Steps], tuple[torch.Tensor, ...]]


@contextmanager
def native_rnn_fallback() -> Iterator[None]:
    """Keep PyTorch's native RNN fallback usable on macOS."""
    if sys.platform != "darwin":
        yield
        return
    with torch.backends.mkldnn.flags(enabled=False):
        yield


_native_rnn_forwards_installed = False


def install_native_rnn_fallback() -> None:
    """Wrap PyTorch RNN forwards too, since alrust may compare against native modules."""
    global _native_rnn_forwards_installed
    if sys.platform != "darwin" or _native_rnn_forwards_installed:
        return

    for kind in (nn.LSTM, nn.GRU, nn.RNN):
        if getattr(kind.forward, "__alrust_native_rnn_fallback__", False):
            continue
        original = kind.forward

        @wraps(original)
        def fallback_forward(
            self: Any, *args: Any, _original: Callable[..., Any] = original, **kwargs: Any
        ) -> Any:
            with native_rnn_fallback():
                return _original(self, *args, **kwargs)

        fallback_forward.__dict__["__alrust_native_rnn_fallback__"] = True
        kind.forward = fallback_forward

    _native_rnn_forwards_installed = True


def check_supported(module: nn.RNNBase) -> None:
    """Every ``nn.LSTM`` and ``nn.GRU`` configuration is accepted; those without a Rust kernel (an
    LSTM with ``proj_size``) always run in PyTorch, see :func:`run`."""
    del module


def options(module: nn.RNNBase) -> dict[str, Any]:
    """Constructor arguments that recreate ``module``."""
    weight = module.weight_ih_l0
    return {
        "input_size": module.input_size,
        "hidden_size": module.hidden_size,
        "num_layers": module.num_layers,
        "bias": module.bias,
        "batch_first": module.batch_first,
        "dropout": module.dropout,
        "bidirectional": module.bidirectional,
        "device": weight.device,
        "dtype": weight.dtype,
    }


def run(
    module: Any, input: torch.Tensor | PackedSequence, hx: Any, states: int, kernel: Kernel
) -> tuple[torch.Tensor | PackedSequence, Any] | None:
    """Run ``kernel`` the way ``nn.LSTM`` and ``nn.GRU`` are called, or return ``None`` if this call
    belongs to PyTorch. ``hx`` is a tensor, or a tuple if there are several ``states``."""
    if getattr(module, "proj_size", 0):
        return None  # projection LSTM: no Rust kernel
    data = input.data if isinstance(input, PackedSequence) else input
    if isinstance(input, PackedSequence):
        steps, batch = len(input.batch_sizes), int(input.batch_sizes[0])
    elif input.dim() == 3 and 0 not in input.shape:
        steps, batch = input.shape[:2] if not module.batch_first else input.shape[1::-1]
    else:
        return None
    tokens = data.shape[0] if isinstance(input, PackedSequence) else steps * batch
    weight = module._flat_weights[0]
    hidden = module.hidden_size
    if not router.use_rust_gated(steps, batch, tokens, hidden, data.dtype):
        # The GRU has no gate for dense input yet, and neither model has one for training on it.
        dense = states == 2 and tokens == steps * batch
        if not (dense and router.use_rust_dense_lstm(steps, batch, hidden, data.dtype)):
            return None
        if needs_grad(data, *module._flat_weights, *(hx or ())):
            return None
    mode, device = resolve_device_mode((data, weight), type(module).__name__)
    if mode == "fallback":
        return None

    if isinstance(input, PackedSequence):
        x, sizes, order, inverse = input
        if hx is None:
            module.check_input(x, sizes)
        else:
            module.check_forward_args(x, hx, sizes)
            hx = module.permute_hidden(hx, order)
    else:
        sizes = None
        if hx is None:
            module.check_input(input, None)
        else:
            module.check_forward_args(input, hx, None)
        x = input.transpose(0, 1) if module.batch_first else input
        x = x.reshape(tokens, -1)

    directions = 2 if module.bidirectional else 1
    count = module.num_layers * directions
    if hx is None:
        zeros = x.new_zeros((batch, module.hidden_size))
        initial = [[zeros] * count for _ in range(states)]
    else:
        initial = [list(s.unbind(0)) for s in ((hx,) if states == 1 else hx)]
    weights: list[Any] = list(module._flat_weights)
    if mode == "copy_to_cpu":
        x, initial = x.cpu(), [[s.cpu() for s in state] for state in initial]
        weights = [w.cpu() for w in weights]
    y, final = _stack(
        module, x, initial, weights, (steps, batch) if sizes is None else sizes, kernel
    )
    if mode == "copy_to_cpu":
        y, final = y.to(device), [s.to(device) for s in final]

    state = final[0] if states == 1 else tuple(final)
    if isinstance(input, PackedSequence):
        return PackedSequence(y, input.batch_sizes, order, inverse), module.permute_hidden(
            state, inverse
        )
    y = y.reshape(steps, batch, module.hidden_size * directions)
    return (y.transpose(0, 1).contiguous() if module.batch_first else y), state


def _stack(
    module: Any,
    x: torch.Tensor,
    initial: list[list[torch.Tensor]],
    weights: list[Any],
    steps: Steps,
    kernel: Kernel,
) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """All layers and directions. Final states come out in PyTorch's order: layer by layer, the
    forward direction first."""
    directions = 2 if module.bidirectional else 1
    per_cell = 4 if module.bias else 2
    cells = [
        weights[k : k + per_cell] + [None] * (4 - per_cell)
        for k in range(0, len(weights), per_cell)
    ]
    final = []
    for layer in range(module.num_layers):
        # PyTorch drops out the input of every layer but the first, with one mask per token. The
        # same function on the same shape draws the same mask.
        if layer and module.dropout and module.training:
            x = F.dropout(x, module.dropout, True)
        outputs = []
        for direction in range(directions):
            cell = layer * directions + direction
            source = _reverse(x, steps) if direction else x
            y, *last = kernel(source, [s[cell] for s in initial], cells[cell], steps)
            outputs.append(y)
            final.append(last)
        x = outputs[0] if directions == 1 else _join(outputs[0], outputs[1], steps)
    return x, [torch.stack(state) for state in zip(*final, strict=True)]


class _ReverseFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, steps: Steps) -> torch.Tensor:
        ctx.steps = steps
        x = _raw.plain(x)
        _raw.require_direct(x)
        return _raw.reverse_sequences(x, steps)

    @staticmethod
    @once_differentiable
    def backward(ctx: Any, *grads: torch.Tensor) -> tuple[torch.Tensor, None]:
        grad = _raw.plain(grads[0])
        _raw.require_direct(grad)
        return _raw.reverse_sequences(grad, ctx.steps), None


class _JoinFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, a: torch.Tensor, b: torch.Tensor, steps: Steps) -> torch.Tensor:
        ctx.steps = steps
        a, b = _raw.plain(a), _raw.plain(b)
        _raw.require_direct(a, b)
        return _raw.join_directions(a, b, steps)

    @staticmethod
    @once_differentiable
    def backward(ctx: Any, *grads: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, None]:
        grad = _raw.plain(grads[0])
        _raw.require_direct(grad)
        return *_raw.split_directions(grad, ctx.steps), None


def _reverse(x: torch.Tensor, steps: Steps) -> torch.Tensor:
    if needs_grad(x):
        return _ReverseFn.apply(x, steps)  # type: ignore[no-any-return]
    return _raw.reverse_sequences(x, steps)


def _join(a: torch.Tensor, b: torch.Tensor, steps: Steps) -> torch.Tensor:
    if needs_grad(a, b):
        return _JoinFn.apply(a, b, steps)  # type: ignore[no-any-return]
    return _raw.join_directions(a, b, steps)


def needs_grad(*tensors: torch.Tensor | None) -> bool:
    """True if this call must be recorded by autograd (or cannot be read directly)."""
    if not _raw.all_direct(*tensors):
        return True
    return torch.is_grad_enabled() and any(t is not None and t.requires_grad for t in tensors)
