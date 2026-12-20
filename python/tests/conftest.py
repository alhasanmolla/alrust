# SPDX-License-Identifier: MIT OR Apache-2.0
"""Shared by all test files."""

from __future__ import annotations

import sys
from collections.abc import Iterator

import pytest
import torch

from alrust import _device


@pytest.fixture(autouse=True)
def _fresh_device_warnings() -> Iterator[None]:
    """The fallback warning appears once per process; let every test see it, in any order."""
    _device._WARNED_DEVICES.clear()
    yield
    _device._WARNED_DEVICES.clear()


@pytest.fixture(autouse=True)
def _disable_mkldnn_on_macos() -> Iterator[None]:
    """Avoid PyTorch's macOS MKLDNN LSTM primitive failures."""
    if sys.platform != "darwin":
        yield
        return

    with torch.backends.mkldnn.flags(enabled=False):
        yield
