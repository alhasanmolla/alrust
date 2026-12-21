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
