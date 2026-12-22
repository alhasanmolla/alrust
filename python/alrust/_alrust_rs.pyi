# SPDX-License-Identifier: MIT OR Apache-2.0
from typing import Any

import numpy as np
import numpy.typing as npt

def version() -> str: ...
def set_num_threads(num_threads: int) -> None: ...
def get_num_threads() -> int: ...
def packed_rnn_tanh_forward(
    x_packed: npt.NDArray[Any],
    batch_sizes: npt.NDArray[np.int64],
    h_0: npt.NDArray[Any],
    w_ih: npt.NDArray[Any],
    w_hh: npt.NDArray[Any],
    b_ih: npt.NDArray[Any] | None = None,
    b_hh: npt.NDArray[Any] | None = None,
    backend: str = "auto",
) -> tuple[npt.NDArray[Any], npt.NDArray[Any]]: ...
def packed_rnn_tanh_backward(
    grad_y_packed: npt.NDArray[Any],
    grad_h_n: npt.NDArray[Any],
    x_packed: npt.NDArray[Any],
    y_packed: npt.NDArray[Any],
    batch_sizes: npt.NDArray[np.int64],
    h_0: npt.NDArray[Any],
    w_ih: npt.NDArray[Any],
    w_hh: npt.NDArray[Any],
    backend: str = "auto",
) -> tuple[
    npt.NDArray[Any],
    npt.NDArray[Any],
    npt.NDArray[Any],
    npt.NDArray[Any],
    npt.NDArray[Any],
    npt.NDArray[Any],
]: ...

class PreparedRnn:
    def __init__(
        self,
        w_ih: npt.NDArray[Any],
        w_hh: npt.NDArray[Any],
        b_ih: npt.NDArray[Any] | None = None,
        b_hh: npt.NDArray[Any] | None = None,
    ) -> None: ...
    def matches(
        self,
        w_ih: npt.NDArray[Any],
        w_hh: npt.NDArray[Any],
        b_ih: npt.NDArray[Any] | None = None,
        b_hh: npt.NDArray[Any] | None = None,
    ) -> bool: ...
    def forward(
        self,
        x_packed: npt.NDArray[Any],
        batch_sizes: npt.NDArray[np.int64],
        h_0: npt.NDArray[Any],
        backend: str = "auto",
    ) -> tuple[npt.NDArray[Any], npt.NDArray[Any]]: ...

def activation_fwd(kind: str, x: npt.NDArray[Any]) -> npt.NDArray[Any]: ...
def activation_bwd(
    kind: str, x: npt.NDArray[Any], grad_out: npt.NDArray[Any]
) -> npt.NDArray[Any]: ...
def csr_sample_neighbors_py(
    indptr: npt.NDArray[np.int64],
    indices: npt.NDArray[np.int64],
    seeds: npt.NDArray[np.int64],
    fanout: int,
    replace: bool = False,
    rng_seed: int = 0,
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64], npt.NDArray[np.int64]]: ...
def activation_fwd_at(kind: str, double: bool, x: int, out: int, len: int) -> None: ...
def activation_bwd_at(
    kind: str, double: bool, x: int, grad_out: int, grad_in: int, len: int
) -> None: ...
def rnn_tanh_fwd_at(
    double: bool,
    steps: tuple[int, int],
    packed: bool,
    shape: tuple[int, int, int, int],
    inputs: list[int],
    outputs: list[int],
    backend: str,
) -> None: ...
def rnn_tanh_bwd_at(
    double: bool,
    steps: tuple[int, int],
    packed: bool,
    shape: tuple[int, int, int, int],
    inputs: list[int],
    outputs: list[int],
    backend: str,
) -> None: ...
def jagged_layout_at(lengths: tuple[int, int]) -> list[npt.NDArray[np.int64]]: ...
def rnn_tanh_jagged_fwd_at(
    double: bool,
    lengths: tuple[int, int],
    shape: tuple[int, int, int, int],
    inputs: list[int],
    outputs: list[int],
    backend: str,
) -> None: ...
def lstm_fwd_at(
    double: bool,
    steps: tuple[int, int],
    packed: bool,
    shape: tuple[int, int, int, int],
    inputs: list[int],
    outputs: list[int],
) -> None: ...
def lstm_bwd_at(
    double: bool,
    steps: tuple[int, int],
    packed: bool,
    shape: tuple[int, int, int, int],
    inputs: list[int],
    tape: list[int],
    outputs: list[int],
) -> None: ...
def gru_fwd_at(
    double: bool,
    steps: tuple[int, int],
    packed: bool,
    shape: tuple[int, int, int, int],
    inputs: list[int],
    outputs: list[int],
) -> None: ...
def gru_bwd_at(
    double: bool,
    steps: tuple[int, int],
    packed: bool,
    shape: tuple[int, int, int, int],
    inputs: list[int],
    tape: list[int],
    outputs: list[int],
) -> None: ...
def copy_rows_at(
    double: bool,
    steps: tuple[int, int],
    packed: bool,
    reverse: bool,
    shape: tuple[int, int],
    src: tuple[int, int, int],
    dst: tuple[int, int, int],
) -> None: ...
def csr_sample_subgraph_py(
    indptr: npt.NDArray[np.int64],
    indices: npt.NDArray[np.int64],
    seeds: npt.NDArray[np.int64],
    fanouts: list[int],
    replace: bool,
    rng_seed: int,
) -> list[npt.NDArray[np.int64]]: ...
def hop_seed(rng_seed: int, hop: int) -> int: ...
def last_kernel_ns() -> int: ...
def panic_for_tests(parallel: bool) -> None: ...
def gpu_built() -> bool: ...

# Present only in builds with the `gpu` feature.
def gpu_count_samples_at(
    target: tuple[int, int],
    graph: list[int],
    sizes: tuple[int, int, int],
    fanout: int,
    replace: bool,
) -> None: ...
def gpu_sample_neighbors_at(
    target: tuple[int, int],
    graph: list[int],
    num_seeds: int,
    fanout: int,
    replace: bool,
    rng_seed: int,
) -> None: ...
def gpu_mish_at(target: tuple[int, int], x: int, out: int, len: int) -> None: ...
def linear_scan_fwd_at(
    double: bool,
    complex: bool,
    steps: tuple[int, int],
    packed: bool,
    width: int,
    inputs: tuple[int, int, int],
    outputs: tuple[int, int],
) -> None: ...
def linear_scan_bwd_at(
    double: bool,
    complex: bool,
    steps: tuple[int, int],
    packed: bool,
    width: int,
    inputs: tuple[int, ...],
    outputs: tuple[int, int, int],
) -> None: ...
def complex_columns_fwd_at(
    double: bool,
    steps: tuple[int, int],
    packed: bool,
    width: int,
    inputs: tuple[int, int, int],
    outputs: tuple[int, int],
) -> None: ...
def complex_columns_bwd_at(
    double: bool,
    steps: tuple[int, int],
    packed: bool,
    width: int,
    inputs: tuple[int, ...],
    outputs: tuple[int, int, int],
) -> None: ...
def cell_fwd_at(
    double: bool,
    kind: str,
    steps: tuple[int, int],
    packed: bool,
    width: int,
    c: float,
    inputs: tuple[int, int, int, int, int],
    outputs: tuple[int, int, int],
) -> None: ...
def cell_bwd_at(
    double: bool,
    kind: str,
    steps: tuple[int, int],
    packed: bool,
    width: int,
    c: float,
    inputs: tuple[int, ...],
    outputs: tuple[int, int, int, int, int],
) -> None: ...
def glu_fwd_at(double: bool, kind: str, shape: tuple[int, int], io: tuple[int, int]) -> None: ...
def glu_bwd_at(
    double: bool, kind: str, shape: tuple[int, int], io: tuple[int, int, int]
) -> None: ...
def sparsemax_fwd_at(double: bool, shape: tuple[int, int], io: tuple[int, int]) -> None: ...
def sparsemax_bwd_at(double: bool, shape: tuple[int, int], io: tuple[int, int, int]) -> None: ...
def rms_norm_fwd_at(
    double: bool,
    shape: tuple[int, int],
    eps: float,
    weighted: bool,
    io: tuple[int, int, int, int],
) -> None: ...
def rms_norm_bwd_at(
    double: bool,
    shape: tuple[int, int],
    weighted: bool,
    io: tuple[int, int, int, int, int, int],
) -> None: ...

# B2 backfill (b2x.rs): addresses of tensors checked in _raw.py
def unary_fwd_at(
    double: bool, kind: str, p: tuple[float, float], n: int, io: tuple[int, int]
) -> None: ...
def unary_bwd_at(
    double: bool, kind: str, p: tuple[float, float], n: int, io: tuple[int, int, int]
) -> None: ...
def unary_out_bwd_at(double: bool, kind: str, n: int, io: tuple[int, int, int]) -> None: ...
def prelu_fwd_at(
    double: bool, shape: tuple[int, int, int], nw: int, io: tuple[int, int, int]
) -> None: ...
def prelu_bwd_at(
    double: bool, shape: tuple[int, int, int], nw: int, io: tuple[int, int, int, int, int]
) -> None: ...
def softmax_fwd_at(
    double: bool, shape: tuple[int, int], log: bool, scale: float, io: tuple[int, int]
) -> None: ...
def softmax_bwd_at(
    double: bool, shape: tuple[int, int], log: bool, scale: float, io: tuple[int, int, int]
) -> None: ...
def layer_norm_fwd_at(
    double: bool,
    shape: tuple[int, int],
    eps: float,
    has: tuple[bool, bool],
    io: tuple[int, int, int, int, int, int],
) -> None: ...
def layer_norm_bwd_at(
    double: bool,
    shape: tuple[int, int],
    flags: tuple[bool, bool, bool],
    io: tuple[int, int, int, int, int, int, int, int],
) -> None: ...
def group_norm_fwd_at(
    double: bool,
    shape: tuple[int, int, int, int],
    eps: float,
    has: tuple[bool, bool],
    io: tuple[int, int, int, int, int, int],
) -> None: ...
def group_norm_bwd_at(
    double: bool,
    shape: tuple[int, int, int, int],
    flags: tuple[bool, bool, bool],
    io: tuple[int, int, int, int, int, int, int, int],
) -> None: ...
def batch_norm_train_at(
    double: bool,
    shape: tuple[int, int, int],
    eps_momentum: tuple[float, float],
    has: tuple[bool, bool, bool, bool],
    io: tuple[int, int, int, int, int, int, int, int],
) -> None: ...
def batch_norm_eval_at(
    double: bool,
    shape: tuple[int, int, int],
    has: tuple[bool, bool],
    io: tuple[int, int, int, int, int, int],
) -> None: ...
def batch_norm_bwd_at(
    double: bool,
    shape: tuple[int, int, int],
    training: bool,
    flags: tuple[bool, bool, bool],
    io: tuple[int, int, int, int, int, int, int, int],
) -> None: ...
def lrn_at(
    double: bool,
    backward: bool,
    shape: tuple[int, int, int, int],
    abk: tuple[float, float, float],
    io: tuple[int, int, int],
) -> None: ...
def weight_norm_fwd_at(
    double: bool, shape: tuple[int, int], io: tuple[int, int, int, int]
) -> None: ...
def weight_norm_bwd_at(
    double: bool, shape: tuple[int, int], io: tuple[int, int, int, int, int, int]
) -> None: ...
def spectral_norm_fwd_at(
    double: bool, shape: tuple[int, int], iters: int, eps: float, io: tuple[int, int, int, int]
) -> float: ...
def spectral_norm_bwd_at(
    double: bool, shape: tuple[int, int], sigma: float, io: tuple[int, int, int, int, int]
) -> None: ...
def dropout_fwd_at(double: bool, n: int, p: float, seed: int, io: tuple[int, int, int]) -> None: ...
def dropout_bwd_at(double: bool, n: int, p: float, io: tuple[int, int, int]) -> None: ...
def scale_rows_at(double: bool, shape: tuple[int, int], io: tuple[int, int, int]) -> None: ...
def point_loss_fwd_at(
    double: bool,
    kind: str,
    p: tuple[float, float],
    n: int,
    divisor: float,
    io: tuple[int, int, int],
) -> float: ...
def point_loss_bwd_at(
    double: bool,
    kind: str,
    p: tuple[float, float],
    n: int,
    scale: float,
    io: tuple[int, int, int, int, int, int],
) -> None: ...
def class_loss_fwd_at(
    double: bool,
    kind: str,
    p: tuple[float, float],
    shape: tuple[int, int],
    divisor: float,
    io: tuple[int, int],
) -> float: ...
def class_loss_bwd_at(
    double: bool,
    kind: str,
    p: tuple[float, float],
    shape: tuple[int, int],
    scale: float,
    io: tuple[int, int, int],
) -> None: ...
def tversky_at(
    double: bool,
    backward: bool,
    shape: tuple[int, int],
    abe: tuple[float, float, float],
    io: tuple[int, int, int, int],
) -> None: ...
def cosine_embedding_at(
    double: bool,
    backward: bool,
    shape: tuple[int, int],
    margin: float,
    io: tuple[int, int, int, int, int, int],
) -> None: ...
def triplet_at(
    double: bool,
    backward: bool,
    shape: tuple[int, int],
    params: tuple[float, float, bool],
    io: tuple[int, int, int, int, int, int, int],
) -> None: ...
def vicreg_at(
    double: bool,
    shape: tuple[int, int],
    coeffs: tuple[float, ...],
    want_grad: bool,
    io: tuple[int, int, int, int],
) -> float: ...
def barlow_twins_at(
    double: bool,
    shape: tuple[int, int],
    lambd_eps: tuple[float, float],
    want_grad: bool,
    io: tuple[int, int, int, int],
) -> float: ...
def dino_at(
    double: bool,
    shape: tuple[int, int, int, int],
    temps: tuple[float, float],
    want_grad: bool,
    io: tuple[int, int, int, int],
) -> float: ...
def ctc_at(
    double: bool,
    shape: tuple[int, int, int, int],
    ntargets: int,
    zero_inf: bool,
    want_grad: bool,
    io: tuple[int, int, int, int, int, int, int],
) -> None: ...
