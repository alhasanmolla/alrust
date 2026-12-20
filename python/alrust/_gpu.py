# SPDX-License-Identifier: MIT OR Apache-2.0
"""CUDA kernels (v2). Only used when the extension was built with the ``gpu`` feature.

Adopted: neighbor sampling. Not adopted: Mish, which lost to PyTorch on an RTX 3060 and is kept
only so that the benchmark can be repeated.

Like ``_raw.py`` this module owns the safety conditions of its address-based calls: inputs are
validated contiguous tensors on one CUDA device, outputs are freshly allocated, and kernels run on
PyTorch's current stream, so PyTorch's allocator and ordering rules cover their memory.
"""

from __future__ import annotations

import torch

from . import _alrust_rs

# Floyd's method scans the picks made so far, which is quadratic in the fanout.
MAX_FANOUT = 512


def built() -> bool:
    """True if this build contains the CUDA kernels."""
    return _alrust_rs.gpu_built()


def _target(device: torch.device) -> tuple[int, int]:
    stream = torch.cuda.current_stream(device)
    return stream.device_index, int(stream.cuda_stream)


def sample_neighbors(
    indptr: torch.Tensor,
    indices: torch.Tensor,
    seeds: torch.Tensor,
    fanout: int,
    replace: bool,
    rng_seed: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """CSR neighbor sampling on the GPU; returns the same samples as the CPU kernel."""
    for name, t in (("indptr", indptr), ("indices", indices), ("seeds", seeds)):
        if t.dtype != torch.int64 or t.dim() != 1:
            raise TypeError(f"{name} must be a 1D int64 tensor")
        if t.device.type != "cuda" or t.device != seeds.device:
            raise ValueError("indptr, indices and seeds must be on the same CUDA device")
    if not 0 <= fanout <= MAX_FANOUT:
        raise ValueError(f"fanout must be in [0, {MAX_FANOUT}] on the GPU, got {fanout}")
    if indptr.numel() == 0:
        raise ValueError("indptr must have length num_nodes + 1")
    indptr, indices, seeds = (t.detach().contiguous() for t in (indptr, indices, seeds))
    target = _target(seeds.device)
    n = seeds.numel()

    # work = [0, count_0, ..., count_{n-1}, error]; the prefix sum turns counts into offsets.
    work = seeds.new_zeros(n + 2)
    _alrust_rs.gpu_count_samples_at(
        target,
        [indptr.data_ptr(), seeds.data_ptr(), work.data_ptr() + 8, work.data_ptr() + 8 * (n + 1)],
        (n, indptr.numel() - 1, indices.numel()),
        fanout,
        replace,
    )
    offsets = work[: n + 1]
    offsets.cumsum_(0)
    total, error = work[n:].tolist()  # the only host synchronization
    if error == 1:
        raise IndexError(f"seed out of bounds for num_nodes = {indptr.numel() - 1}")
    if error:
        raise ValueError("CSR indptr must be non-decreasing and end at len(indices)")

    neighbors, eids = seeds.new_empty(total), seeds.new_empty(total)
    if total:
        _alrust_rs.gpu_sample_neighbors_at(
            target,
            [t.data_ptr() for t in (indptr, indices, seeds, offsets, neighbors, eids)],
            n,
            fanout,
            replace,
            rng_seed,
        )
    return offsets, neighbors, eids


def sample_subgraph(
    indptr: torch.Tensor,
    indices: torch.Tensor,
    seeds: torch.Tensor,
    fanouts: list[int],
    replace: bool,
    rng_seed: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, list[int], list[int]]:
    """Multi-hop sampling on the GPU; same nodes, order, edges and IDs as the CPU version.

    Uses two scratch arrays of ``num_nodes`` int64 values on the device. Waits for the GPU twice per
    hop, where an output size is needed, and once at the end to check the input; out-of-range IDs
    are clamped until then, so they cannot cause an invalid memory access.
    """
    num_nodes = indptr.numel() - 1
    n_seeds = seeds.numel()
    local = seeds.new_full((max(num_nodes, 1),), -1)  # global ID -> local ID
    first = torch.empty_like(local)  # scratch: first position of a node in this hop
    if n_seeds:
        ids = torch.arange(n_seeds, device=seeds.device)
        safe = seeds.clamp(0, num_nodes - 1) if num_nodes else torch.zeros_like(seeds)
        local[safe] = ids
        bad_seed = ((seeds < 0) | (seeds >= num_nodes)).any()
        repeated = (local[safe] != ids).any()
        bad_index = torch.zeros_like(bad_seed)

    nodes, frontier = [seeds], seeds
    rows, cols, all_eids = [], [], []
    nodes_per_hop, edges_per_hop = [n_seeds], []
    start, total = 0, n_seeds
    for hop, fanout in enumerate(fanouts):
        hop_seed = _alrust_rs.hop_seed(rng_seed, hop)
        offsets, nbrs, eids = sample_neighbors(
            indptr, indices, frontier, fanout, replace, hop_seed
        )
        edges = nbrs.numel()
        fresh = nbrs[:0]
        if edges:
            safe = nbrs.clamp(0, num_nodes - 1)
            pos = torch.arange(edges, device=nbrs.device)
            first[safe] = edges
            first.scatter_reduce_(0, safe, pos, "amin")
            is_new = (local[safe] < 0) & (first[safe] == pos)
            fresh = safe[is_new]
            bad_index |= ((nbrs < 0) | (nbrs >= num_nodes)).any()
            added = fresh.numel()
            local[fresh] = torch.arange(total, total + added, device=nbrs.device)
            rows.append(local[safe])
            targets = torch.arange(start, start + frontier.numel(), device=nbrs.device)
            cols.append(targets.repeat_interleave(offsets.diff(), output_size=edges))
            all_eids.append(eids)
        nodes.append(fresh)
        nodes_per_hop.append(fresh.numel())
        edges_per_hop.append(edges)
        start, total, frontier = total, total + fresh.numel(), fresh

    if n_seeds:
        errors = torch.stack([bad_seed, repeated, bad_index]).tolist()
        if errors[0]:
            raise IndexError(f"seed out of bounds for num_nodes = {num_nodes}")
        if errors[1]:
            raise ValueError("seeds must be distinct")
        if errors[2]:
            raise IndexError(f"CSR indices out of bounds for num_nodes = {num_nodes}")

    def cat(parts: list[torch.Tensor]) -> torch.Tensor:
        return torch.cat(parts) if parts else seeds.new_empty(0)

    return cat(nodes), cat(rows), cat(cols), cat(all_eids), nodes_per_hop, edges_per_hop


def mish(x: torch.Tensor) -> torch.Tensor:
    """Forward Mish for float32 CUDA tensors. Benchmark candidate; not used by ``alrust.mish``."""
    if x.dtype != torch.float32 or x.device.type != "cuda":
        raise TypeError("expected a float32 CUDA tensor")
    x = x.detach().contiguous()
    out = torch.empty_like(x)
    if x.numel():
        _alrust_rs.gpu_mish_at(_target(x.device), x.data_ptr(), out.data_ptr(), x.numel())
    return out
