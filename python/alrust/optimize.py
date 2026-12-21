# SPDX-License-Identifier: MIT OR Apache-2.0
"""``alrust.optimize(model)``: put alrust's layers into an existing model, with the same weights."""

from __future__ import annotations

import copy

import torch.nn as nn

from .gru import AlRustGRU
from .lstm import AlRustLSTM
from .nn import AlRustGELU, AlRustMish, AlRustRNN, AlRustSiLU


def _replacement(module: nn.Module) -> nn.Module | None:
    """The alrust layer for ``module``, or ``None`` if there is none. Subclasses are left alone,
    because their ``forward`` may differ."""
    kind = type(module)
    if kind is nn.LSTM:
        assert isinstance(module, nn.LSTM)
        return AlRustLSTM.from_torch(module)
    if kind is nn.GRU:
        assert isinstance(module, nn.GRU)
        return AlRustGRU.from_torch(module)
    if kind is nn.RNN:
        assert isinstance(module, nn.RNN)
        supported = (
            module.num_layers == 1
            and not module.bidirectional
            and module.nonlinearity == "tanh"
            and not module.proj_size
        )
        return AlRustRNN.from_torch(module) if supported else None
    if kind is nn.GELU:
        assert isinstance(module, nn.GELU)
        return AlRustGELU(approximate=module.approximate)  # type: ignore[arg-type]
    if kind is nn.SiLU:
        return AlRustSiLU()
    if kind is nn.Mish:
        return AlRustMish()
    return None


def optimize(model: nn.Module, *, inplace: bool = False) -> nn.Module:
    """Replace ``nn.LSTM``, ``nn.GRU``, ``nn.RNN`` (one layer, one direction, tanh), ``nn.GELU``,
    ``nn.SiLU`` and ``nn.Mish`` inside ``model`` with alrust's versions, keeping weights, device,
    dtype and training mode. Every alrust layer decides per call whether Rust or PyTorch runs, so
    results stay those of PyTorch up to rounding.

    Returns a copy unless ``inplace=True``. ``model`` itself may be one of these layers. Other
    layers, and subclasses of these, stay as they are.
    """
    if not inplace:
        model = copy.deepcopy(model)
    new = _replacement(model)
    if new is not None:
        return new.train(model.training)
    for name, child in list(model.named_children()):
        replaced = optimize(child, inplace=True)
        if replaced is not child:
            setattr(model, name, replaced)
    return model


def replaced_layers(model: nn.Module) -> list[str]:
    """Names of the layers inside ``model`` that are alrust layers, for checking what
    :func:`optimize` changed."""
    kinds = (AlRustLSTM, AlRustGRU, AlRustRNN, AlRustGELU, AlRustSiLU, AlRustMish)
    return [name for name, m in model.named_modules() if isinstance(m, kinds)]
