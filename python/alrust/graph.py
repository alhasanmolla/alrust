# SPDX-License-Identifier: MIT OR Apache-2.0
"""Sparse CSR graph primitives backed by alrust-core."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, NamedTuple

import numpy as np
import torch

from . import _alrust_rs, _gpu
from ._device import get_device_policy, resolve_device_mode


def _as_int64_numpy(arr: np.ndarray | torch.Tensor, name: str) -> tuple[np.ndarray, bool]:
    if isinstance(arr, torch.Tensor):
        if arr.dtype != torch.int64:
            raise TypeError(f"{name} must have dtype int64, got {arr.dtype}")
        return arr.detach().contiguous().numpy(), True
    if isinstance(arr, np.ndarray):
        if arr.dtype != np.int64:
            raise TypeError(f"{name} must have dtype int64, got {arr.dtype}")
        return np.ascontiguousarray(arr), False
    raise TypeError(f"{name} must be a numpy.ndarray or torch.Tensor, got {type(arr).__name__}")


def _import_dlpack(arr: Any) -> Any:
    """Take arrays of other libraries (CuPy, JAX, ...) without copying, as torch tensors."""
    if isinstance(arr, (np.ndarray, torch.Tensor)) or not hasattr(arr, "__dlpack__"):
        return arr
    return torch.from_dlpack(arr)


def _on_gpu(*tensors: Any) -> bool:
    """True if the GPU kernels should handle these tensors."""
    return (
        all(isinstance(t, torch.Tensor) and t.is_cuda for t in tensors)
        and _gpu.built()
        and get_device_policy() != "copy_to_cpu"
    )


def _sample_neighbors_torch_ref(
    indptr: torch.Tensor,
    indices: torch.Tensor,
    seeds: torch.Tensor,
    fanout: int,
    replace: bool,
    rng_seed: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    indptr_cpu = indptr.cpu()
    indices_cpu = indices.cpu()
    seeds_cpu = seeds.cpu()
    out_indptr, out_nbrs, out_eids = _alrust_rs.csr_sample_neighbors_py(
        indptr_cpu.numpy(),
        indices_cpu.numpy(),
        seeds_cpu.numpy(),
        fanout,
        replace,
        rng_seed,
    )
    dev = seeds.device
    return (
        torch.from_numpy(out_indptr).to(dev),
        torch.from_numpy(out_nbrs).to(dev),
        torch.from_numpy(out_eids).to(dev),
    )


def sample_neighbors(
    indptr: np.ndarray | torch.Tensor,
    indices: np.ndarray | torch.Tensor,
    seeds: np.ndarray | torch.Tensor,
    fanout: int,
    replace: bool = False,
    rng_seed: int = 0,
) -> tuple[np.ndarray | torch.Tensor, np.ndarray | torch.Tensor, np.ndarray | torch.Tensor]:
    """Sample up to ``fanout`` neighbors per seed node from a CSR graph.

    Returns ``(out_indptr, out_neighbors, out_eids)`` matching the input container type
    (``numpy.ndarray`` or ``torch.Tensor``). Any other array with ``__dlpack__`` is imported without
    a copy and gives ``torch.Tensor`` results.

    CUDA tensors are sampled on the GPU in builds with the ``gpu`` feature (fanout up to 512),
    unless the device policy is ``"copy_to_cpu"``. The same ``rng_seed`` gives the same samples on
    the CPU and the GPU.
    """
    indptr, indices, seeds = (_import_dlpack(a) for a in (indptr, indices, seeds))
    if fanout < 0:
        raise ValueError(f"fanout must be >= 0, got {fanout}")
    if rng_seed < 0:
        raise ValueError(f"rng_seed must be >= 0, got {rng_seed}")

    if (
        isinstance(indptr, torch.Tensor)
        and isinstance(indices, torch.Tensor)
        and isinstance(seeds, torch.Tensor)
    ):
        if fanout <= _gpu.MAX_FANOUT and _on_gpu(indptr, indices, seeds):
            return _gpu.sample_neighbors(indptr, indices, seeds, fanout, replace, rng_seed)
        mode, orig_dev = resolve_device_mode((indptr, indices, seeds), "sample_neighbors")
        if mode in ("fallback", "copy_to_cpu"):
            return _sample_neighbors_torch_ref(indptr, indices, seeds, fanout, replace, rng_seed)
        if (
            indptr.dtype != torch.int64
            or indices.dtype != torch.int64
            or seeds.dtype != torch.int64
        ):
            raise TypeError("indptr, indices, and seeds must have dtype int64")
        out_indptr, out_nbrs, out_eids = _alrust_rs.csr_sample_neighbors_py(
            indptr.detach().contiguous().numpy(),
            indices.detach().contiguous().numpy(),
            seeds.detach().contiguous().numpy(),
            fanout,
            replace,
            rng_seed,
        )
        return (
            torch.from_numpy(out_indptr).to(orig_dev),
            torch.from_numpy(out_nbrs).to(orig_dev),
            torch.from_numpy(out_eids).to(orig_dev),
        )

    indptr_np, is_t1 = _as_int64_numpy(indptr, "indptr")
    indices_np, is_t2 = _as_int64_numpy(indices, "indices")
    seeds_np, is_t3 = _as_int64_numpy(seeds, "seeds")
    if is_t1 or is_t2 or is_t3:
        raise TypeError("cannot mix numpy.ndarray and torch.Tensor inputs in sample_neighbors")
    return _alrust_rs.csr_sample_neighbors_py(
        indptr_np,
        indices_np,
        seeds_np,
        fanout,
        replace,
        rng_seed,
    )


class Subgraph(NamedTuple):
    """Sampled neighborhood with nodes relabelled to ``0 .. len(nodes) - 1``.

    ``(row, col)`` are local IDs of each edge's source (the sampled neighbor) and target, ready to
    be stacked into an ``edge_index``. ``nodes`` maps local to global IDs, for example
    ``features[sub.nodes]``; the seeds come first.
    """

    nodes: torch.Tensor
    row: torch.Tensor
    col: torch.Tensor
    eids: torch.Tensor
    nodes_per_hop: list[int]
    edges_per_hop: list[int]


def sample_subgraph(
    indptr: torch.Tensor | np.ndarray,
    indices: torch.Tensor | np.ndarray,
    seeds: torch.Tensor | np.ndarray,
    fanouts: Sequence[int],
    replace: bool = False,
    rng_seed: int = 0,
) -> Subgraph:
    """Sample a multi-hop neighborhood of distinct ``seeds`` in one call.

    Hop ``k`` samples up to ``fanouts[k]`` neighbors of every node first reached by hop ``k - 1``.
    Sampling, de-duplication and relabelling are fused. Inputs are used without copying; CUDA
    tensors are sampled on the GPU in builds with the ``gpu`` feature. The same ``rng_seed`` gives
    an identical result on the CPU and the GPU.
    """
    fanouts = [int(f) for f in fanouts]
    if any(f < 0 for f in fanouts):
        raise ValueError(f"fanouts must be >= 0, got {fanouts}")
    if rng_seed < 0:
        raise ValueError(f"rng_seed must be >= 0, got {rng_seed}")
    tensors = []
    for name, arr in (("indptr", indptr), ("indices", indices), ("seeds", seeds)):
        arr = _import_dlpack(arr)
        t = torch.from_numpy(arr) if isinstance(arr, np.ndarray) else arr
        if not isinstance(t, torch.Tensor) or t.dtype != torch.int64 or t.dim() != 1:
            raise TypeError(f"{name} must be a 1D int64 array or tensor")
        tensors.append(t.detach().contiguous())
    ptr, idx, sd = tensors
    if max(fanouts, default=0) <= _gpu.MAX_FANOUT and _on_gpu(ptr, idx, sd):
        return Subgraph(*_gpu.sample_subgraph(ptr, idx, sd, fanouts, replace, rng_seed))
    resolve_device_mode((ptr, idx, sd), "sample_subgraph")  # applies the device policy
    out = _alrust_rs.csr_sample_subgraph_py(
        ptr.cpu().numpy(), idx.cpu().numpy(), sd.cpu().numpy(), fanouts, replace, rng_seed
    )
    nodes, row, col, eids = (torch.from_numpy(a).to(sd.device) for a in out[:4])
    return Subgraph(nodes, row, col, eids, out[4].tolist(), out[5].tolist())
