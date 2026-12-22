# SPDX-License-Identifier: MIT OR Apache-2.0
"""alrust: Hybrid Rust + Python/PyTorch kernel library."""

from __future__ import annotations

from . import (
    _build,  # noqa: F401  (first: refuses ambiguous builds)
    activation,
    cells,
    glu,
    graph,
    loss,
    nn,
    norm,
    rms_norm,
    router,
    scan,
    sparsemax,
)
from ._alrust_rs import get_num_threads, set_num_threads, version
from ._device import DevicePolicy, get_device_policy, set_device_policy
from ._gated import install_native_rnn_fallback
from ._threads import set_torch_spin_ms, torch_spin, torch_spin_ms
from .graph import Subgraph, sample_neighbors, sample_subgraph
from .gru import AlRustGRU
from .lstm import AlRustLSTM
from .nn import (
    AlRustGELU,
    AlRustMish,
    AlRustRNN,
    AlRustSiLU,
    gelu,
    get_activation_policy,
    mish,
    packed_tanh_rnn,
    set_activation_policy,
    silu,
)
from .optimize import optimize

__version__ = version()

install_native_rnn_fallback()

__all__ = [
    "AlRustGELU",
    "AlRustGRU",
    "AlRustLSTM",
    "AlRustMish",
    "AlRustRNN",
    "AlRustSiLU",
    "DevicePolicy",
    "Subgraph",
    "__version__",
    "gelu",
    "get_activation_policy",
    "get_device_policy",
    "get_num_threads",
    "cells",
    "activation",
    "glu",
    "loss",
    "norm",
    "graph",
    "mish",
    "nn",
    "optimize",
    "packed_tanh_rnn",
    "rms_norm",
    "router",
    "sample_neighbors",
    "sample_subgraph",
    "scan",
    "sparsemax",
    "set_activation_policy",
    "set_device_policy",
    "set_num_threads",
    "set_torch_spin_ms",
    "silu",
    "torch_spin",
    "torch_spin_ms",
]
