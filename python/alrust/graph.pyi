# SPDX-License-Identifier: MIT OR Apache-2.0
from collections.abc import Sequence
from typing import NamedTuple, overload

import numpy as np
import numpy.typing as npt
import torch

@overload
def sample_neighbors(
    indptr: npt.NDArray[np.int64],
    indices: npt.NDArray[np.int64],
    seeds: npt.NDArray[np.int64],
    fanout: int,
    replace: bool = False,
    rng_seed: int = 0,
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64], npt.NDArray[np.int64]]: ...

@overload
def sample_neighbors(
    indptr: torch.Tensor,
    indices: torch.Tensor,
    seeds: torch.Tensor,
    fanout: int,
    replace: bool = False,
    rng_seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]: ...

class Subgraph(NamedTuple):
    nodes: torch.Tensor
    row: torch.Tensor
    col: torch.Tensor
    eids: torch.Tensor
    nodes_per_hop: list[int]
    edges_per_hop: list[int]

def sample_subgraph(
    indptr: torch.Tensor | npt.NDArray[np.int64],
    indices: torch.Tensor | npt.NDArray[np.int64],
    seeds: torch.Tensor | npt.NDArray[np.int64],
    fanouts: Sequence[int],
    replace: bool = False,
    rng_seed: int = 0,
) -> Subgraph: ...
