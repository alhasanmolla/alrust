# SPDX-License-Identifier: MIT OR Apache-2.0
"""Cooperation between Rayon (alrust) and PyTorch's OpenMP worker threads."""

from __future__ import annotations

import ctypes
import sys
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import torch


def set_torch_spin_ms(milliseconds: int) -> bool:
    """Set how long PyTorch's idle OpenMP workers busy-wait before they sleep, until further notice.

    Prefer :func:`torch_spin`, which limits the change to a block and restores the old value.

    Intel's and LLVM's OpenMP runtimes spin for 200 ms by default after every parallel PyTorch op.
    During that time they occupy the cores an alrust kernel wants. A small value frees the cores
    sooner, but a PyTorch op that starts after the workers went to sleep must first wake them. With
    0 that happens on every op and makes small ones several times slower.

    Applies to every parallel region the calling thread starts from now on, in PyTorch and in any
    other library that shares its OpenMP runtime (MKL does), until it is set again. Other Python
    threads keep their own value.

    Returns False, and changes nothing, if PyTorch uses a runtime without this setting (GNU
    libgomp, the default on Linux).
    """
    if milliseconds < 0:
        raise ValueError(f"milliseconds must be >= 0, got {milliseconds}")
    runtime = _openmp_runtime()
    if runtime is None:
        return False
    runtime.kmp_set_blocktime(milliseconds)
    return True


@contextmanager
def torch_spin(milliseconds: int) -> Iterator[bool]:
    """Let PyTorch's idle workers spin for ``milliseconds`` inside a ``with`` block only.

        with alrust.torch_spin(0):
            ...  # code that alternates between PyTorch ops and alrust

    The previous value comes back when the block ends, also after an exception, and blocks can be
    nested. Only the calling thread is affected, so a block must end on the thread it began on;
    otherwise ``RuntimeError`` is raised. Yields False if this OpenMP runtime has no such setting.

    This is a trade-off. On a Ryzen 7 5800X, 0 removed the slowdown of an alrust call that follows a
    PyTorch op, but made small PyTorch ops 3.4 times slower. 1 removed part of it and made them 1.4
    times slower. Measure your own program before using it (BENCHMARKS.md, "Thread scaling").
    """
    runtime = _openmp_runtime()
    before = None if runtime is None else runtime.kmp_get_blocktime()
    thread = threading.get_ident()
    changed = set_torch_spin_ms(milliseconds)
    try:
        yield changed
    finally:
        if before is not None:
            if threading.get_ident() != thread:
                raise RuntimeError("torch_spin must end on the thread it began on")
            set_torch_spin_ms(before)


torch_spin_ms = torch_spin  # its first name


def _openmp_runtime() -> ctypes.CDLL | None:
    """The OpenMP runtime loaded with PyTorch, if it has the blocktime functions."""
    for path in _openmp_runtimes():
        try:
            runtime = ctypes.CDLL(str(path))
            runtime.kmp_set_blocktime.argtypes = [ctypes.c_int]
            runtime.kmp_set_blocktime.restype = None
            runtime.kmp_get_blocktime.argtypes = []
            runtime.kmp_get_blocktime.restype = ctypes.c_int
        except (OSError, AttributeError):
            continue
        return runtime
    return None


def _openmp_runtimes() -> list[Path]:
    """Files of the OpenMP runtimes already loaded with PyTorch."""
    if sys.platform.startswith("linux"):
        maps = Path("/proc/self/maps").read_text(encoding="utf-8", errors="replace")
        files = {line.split(maxsplit=5)[5] for line in maps.splitlines() if line.count("/")}
        return sorted(Path(f) for f in files if "iomp5" in f or "libomp" in f)
    lib = Path(torch.__file__).parent / "lib"
    return [p for p in (lib / "libiomp5md.dll", lib / "libomp.dylib") if p.is_file()]
