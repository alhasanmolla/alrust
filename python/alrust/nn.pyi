# SPDX-License-Identifier: MIT OR Apache-2.0
from typing import Literal, overload

import torch
import torch.nn as nn
from torch.nn.utils.rnn import PackedSequence

from .activation import CELU as CELU
from .activation import ELU as ELU
from .activation import SELU as SELU
from .activation import GumbelSoftmax as GumbelSoftmax
from .activation import Hardsigmoid as Hardsigmoid
from .activation import Hardswish as Hardswish
from .activation import LeakyReLU as LeakyReLU
from .activation import LogSigmoid as LogSigmoid
from .activation import LogSoftmax as LogSoftmax
from .activation import PReLU as PReLU
from .activation import ReLU as ReLU
from .activation import Sigmoid as Sigmoid
from .activation import Softmax as Softmax
from .activation import Softplus as Softplus
from .activation import Softsign as Softsign
from .activation import Tanh as Tanh
from .activation import celu as celu
from .activation import elu as elu
from .activation import gumbel_softmax as gumbel_softmax
from .activation import hardsigmoid as hardsigmoid
from .activation import hardswish as hardswish
from .activation import leaky_relu as leaky_relu
from .activation import log_softmax as log_softmax
from .activation import logsigmoid as logsigmoid
from .activation import prelu as prelu
from .activation import relu as relu
from .activation import selu as selu
from .activation import sigmoid as sigmoid
from .activation import softmax as softmax
from .activation import softplus as softplus
from .activation import softsign as softsign
from .activation import tanh as tanh
from .cells import LRU as LRU
from .cells import QRNN as QRNN
from .cells import RGLRU as RGLRU
from .cells import SRU as SRU
from .cells import IndRNN as IndRNN
from .cells import MinGRU as MinGRU
from .cells import MinLSTM as MinLSTM
from .glu import GLU as GLU
from .glu import GeGLU as GeGLU
from .glu import ReGLU as ReGLU
from .glu import SwiGLU as SwiGLU
from .glu import geglu as geglu
from .glu import glu as glu
from .glu import reglu as reglu
from .glu import swiglu as swiglu
from .gru import AlRustGRU
from .loss import BarlowTwinsLoss as BarlowTwinsLoss
from .loss import BCELoss as BCELoss
from .loss import BCEWithLogitsLoss as BCEWithLogitsLoss
from .loss import CosineEmbeddingLoss as CosineEmbeddingLoss
from .loss import CrossEntropyLoss as CrossEntropyLoss
from .loss import CTCLoss as CTCLoss
from .loss import DiceLoss as DiceLoss
from .loss import DINOLoss as DINOLoss
from .loss import FocalLoss as FocalLoss
from .loss import GaussianNLLLoss as GaussianNLLLoss
from .loss import HingeEmbeddingLoss as HingeEmbeddingLoss
from .loss import HuberLoss as HuberLoss
from .loss import InfoNCELoss as InfoNCELoss
from .loss import IoULoss as IoULoss
from .loss import JaccardLoss as JaccardLoss
from .loss import KLDivLoss as KLDivLoss
from .loss import L1Loss as L1Loss
from .loss import MarginRankingLoss as MarginRankingLoss
from .loss import MSELoss as MSELoss
from .loss import MultiLabelSoftMarginLoss as MultiLabelSoftMarginLoss
from .loss import MultiMarginLoss as MultiMarginLoss
from .loss import NLLLoss as NLLLoss
from .loss import PoissonNLLLoss as PoissonNLLLoss
from .loss import QuantileLoss as QuantileLoss
from .loss import SmoothL1Loss as SmoothL1Loss
from .loss import TripletMarginLoss as TripletMarginLoss
from .loss import TverskyLoss as TverskyLoss
from .loss import VICRegLoss as VICRegLoss
from .loss import barlow_twins_loss as barlow_twins_loss
from .loss import binary_cross_entropy as binary_cross_entropy
from .loss import binary_cross_entropy_with_logits as binary_cross_entropy_with_logits
from .loss import cosine_embedding_loss as cosine_embedding_loss
from .loss import cross_entropy as cross_entropy
from .loss import ctc_loss as ctc_loss
from .loss import dice_loss as dice_loss
from .loss import dino_center_update as dino_center_update
from .loss import dino_loss as dino_loss
from .loss import focal_loss as focal_loss
from .loss import gaussian_nll_loss as gaussian_nll_loss
from .loss import hinge_embedding_loss as hinge_embedding_loss
from .loss import huber_loss as huber_loss
from .loss import info_nce_loss as info_nce_loss
from .loss import iou_loss as iou_loss
from .loss import jaccard_loss as jaccard_loss
from .loss import kl_div as kl_div
from .loss import l1_loss as l1_loss
from .loss import margin_ranking_loss as margin_ranking_loss
from .loss import mse_loss as mse_loss
from .loss import multi_margin_loss as multi_margin_loss
from .loss import multilabel_soft_margin_loss as multilabel_soft_margin_loss
from .loss import nll_loss as nll_loss
from .loss import pinball_loss as pinball_loss
from .loss import poisson_nll_loss as poisson_nll_loss
from .loss import quantile_loss as quantile_loss
from .loss import sigmoid_focal_loss as sigmoid_focal_loss
from .loss import smooth_l1_loss as smooth_l1_loss
from .loss import triplet_margin_loss as triplet_margin_loss
from .loss import tversky_loss as tversky_loss
from .loss import vicreg_loss as vicreg_loss
from .lstm import AlRustLSTM
from .norm import BatchNorm1d as BatchNorm1d
from .norm import BatchNorm2d as BatchNorm2d
from .norm import BatchNorm3d as BatchNorm3d
from .norm import Dropout as Dropout
from .norm import DropPath as DropPath
from .norm import GroupNorm as GroupNorm
from .norm import InstanceNorm1d as InstanceNorm1d
from .norm import InstanceNorm2d as InstanceNorm2d
from .norm import InstanceNorm3d as InstanceNorm3d
from .norm import LayerNorm as LayerNorm
from .norm import LocalResponseNorm as LocalResponseNorm
from .norm import StochasticDepth as StochasticDepth
from .norm import batch_norm as batch_norm
from .norm import drop_path as drop_path
from .norm import dropout as dropout
from .norm import group_norm as group_norm
from .norm import instance_norm as instance_norm
from .norm import layer_norm as layer_norm
from .norm import local_response_norm as local_response_norm
from .norm import spectral_norm as spectral_norm
from .norm import spectral_norm_weight as spectral_norm_weight
from .norm import stochastic_depth as stochastic_depth
from .norm import weight_norm as weight_norm
from .norm import weight_norm_weight as weight_norm_weight
from .rms_norm import RMSNorm as RMSNorm
from .rms_norm import rms_norm as rms_norm
from .sparsemax import Sparsemax as Sparsemax
from .sparsemax import sparsemax as sparsemax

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
