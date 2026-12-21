# SPDX-License-Identifier: MIT OR Apache-2.0
from typing import Literal, overload

import torch
import torch.nn as nn
from torch.nn.utils.rnn import PackedSequence

from .cells import LRU as LRU
from .cells import QRNN as QRNN
from .cells import RGLRU as RGLRU
from .cells import SRU as SRU
from .cells import IndRNN as IndRNN
from .cells import MinGRU as MinGRU
from .cells import MinLSTM as MinLSTM
from .gru import AlRustGRU
from .lstm import AlRustLSTM

GemmBackend = Literal["auto", "faer", "matrixmultiply"]
ActivationApprox = Literal["none", "tanh"]
ActivationPolicy = Literal["auto", "rust"]

def set_activation_policy(policy: ActivationPolicy) -> None: ...
def get_activation_policy() -> ActivationPolicy: ...
def packed_tanh_rnn(
    x_packed: torch.Tensor,
    batch_sizes: torch.Tensor,
    h_0: torch.Tensor,
    w_ih: torch.Tensor,
    w_hh: torch.Tensor,
    b_ih: torch.Tensor | None = None,
    b_hh: torch.Tensor | None = None,
    backend: GemmBackend = "auto",
) -> tuple[torch.Tensor, torch.Tensor]: ...
def rust_activation(x: torch.Tensor, kind: str) -> torch.Tensor: ...
def gelu(x: torch.Tensor, approximate: ActivationApprox = "none") -> torch.Tensor: ...
def silu(x: torch.Tensor) -> torch.Tensor: ...
def mish(x: torch.Tensor) -> torch.Tensor: ...

class AlRustGELU(nn.Module):
    approximate: ActivationApprox
    def __init__(self, approximate: ActivationApprox = "none") -> None: ...
    def forward(self, input: torch.Tensor) -> torch.Tensor: ...

class AlRustSiLU(nn.Module):
    def forward(self, input: torch.Tensor) -> torch.Tensor: ...

class AlRustMish(nn.Module):
    def forward(self, input: torch.Tensor) -> torch.Tensor: ...

class AlRustRNN(nn.Module):
    input_size: int
    hidden_size: int
    num_layers: int
    nonlinearity: Literal["tanh", "relu"]
    bias: bool
    batch_first: bool
    dropout: float
    bidirectional: bool
    backend: GemmBackend
    weight_ih_l0: nn.Parameter
    weight_hh_l0: nn.Parameter
    bias_ih_l0: nn.Parameter | None
    bias_hh_l0: nn.Parameter | None
    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        num_layers: int = 1,
        nonlinearity: Literal["tanh", "relu"] = "tanh",
        bias: bool = True,
        batch_first: bool = False,
        dropout: float = 0.0,
        bidirectional: bool = False,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
        backend: GemmBackend = "auto",
    ) -> None: ...
    def reset_parameters(self) -> None: ...
    def forward_jagged(
        self, values: torch.Tensor, lengths: torch.Tensor, hx: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]: ...
    def load_from_torch(self, torch_rnn: nn.RNN) -> AlRustRNN: ...
    @classmethod
    def from_torch(cls, torch_rnn: nn.RNN, backend: GemmBackend = "auto") -> AlRustRNN: ...
    @overload
    def forward(
        self, input: PackedSequence, hx: torch.Tensor | None = None
    ) -> tuple[PackedSequence, torch.Tensor]: ...
    @overload
    def forward(
        self, input: torch.Tensor, hx: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]: ...

GELU = AlRustGELU
GRU = AlRustGRU
LSTM = AlRustLSTM
Mish = AlRustMish
RNN = AlRustRNN
SiLU = AlRustSiLU
