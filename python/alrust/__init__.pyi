# SPDX-License-Identifier: MIT OR Apache-2.0
from . import activation, cells, glu, graph, loss, nn, norm, rms_norm, router, scan, sparsemax
from ._device import DevicePolicy, get_device_policy, set_device_policy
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

__version__: str

def set_num_threads(num_threads: int) -> None: ...
def get_num_threads() -> int: ...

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
