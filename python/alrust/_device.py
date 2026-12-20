# SPDX-License-Identifier: MIT OR Apache-2.0
"""Device dispatch policy for alrust (v1 CPU-first with explicit CUDA/MPS fallback)."""

from __future__ import annotations

import warnings
from typing import Literal

import torch

DevicePolicy = Literal["fallback", "error", "copy_to_cpu"]

_VALID_POLICIES: tuple[str, ...] = ("fallback", "error", "copy_to_cpu")
_DEVICE_POLICY: DevicePolicy = "fallback"
_WARNED_DEVICES: set[str] = set()


def set_device_policy(policy: DevicePolicy) -> None:
    """Configure how non-CPU tensors (CUDA/MPS) are handled by ops without a GPU kernel.

    In builds with the ``gpu`` feature ``sample_neighbors`` has one, so there it runs on the GPU
    unless the policy is ``"copy_to_cpu"``.

    - ``"fallback"`` (default): emit a one-time warning and delegate to PyTorch.
    - ``"error"``: raise ``RuntimeError`` on non-CPU tensors.
    - ``"copy_to_cpu"``: copy tensors to CPU, run the Rust kernel, and move outputs back.
    """
    global _DEVICE_POLICY
    if policy not in _VALID_POLICIES:
        raise ValueError(f"invalid device policy {policy!r}; expected one of {_VALID_POLICIES}")
    _DEVICE_POLICY = policy


def get_device_policy() -> DevicePolicy:
    """Return the active device policy."""
    return _DEVICE_POLICY


def resolve_device_mode(
    tensors: tuple[torch.Tensor | None, ...], op_name: str
) -> tuple[str, torch.device]:
    """Determine execution mode ('rust', 'fallback', 'copy_to_cpu') and original device."""
    devices = {t.device for t in tensors if t is not None}
    if not devices:
        return "rust", torch.device("cpu")
    if len(devices) > 1:
        devs = sorted(map(str, devices))
        raise ValueError(
            f"{op_name}: all input tensors must reside on the same device, got {devs}"
        )
    device = next(iter(devices))
    if device.type == "cpu":
        return "rust", device

    policy = _DEVICE_POLICY
    if policy == "error":
        raise RuntimeError(
            f"{op_name}: v1 Rust kernels only support CPU tensors (got {device!s}) "
            "and device_policy='error'."
        )
    if policy == "fallback":
        if device.type not in _WARNED_DEVICES:
            _WARNED_DEVICES.add(device.type)
            warnings.warn(
                f"alrust v1 Rust kernels are CPU-only; falling back to PyTorch for {device.type!r} "
                "tensors. Call alrust.set_device_policy('error' | 'copy_to_cpu') to change this.",
                UserWarning,
                stacklevel=3,
            )
        return "fallback", device

    return "copy_to_cpu", device
