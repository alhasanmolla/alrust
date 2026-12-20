# SPDX-License-Identifier: MIT OR Apache-2.0
"""Shared by all test files."""

from __future__ import annotations

from collections.abc import Iterator

import pytest

from alrust import _device, _gated


@pytest.fixture(scope="session", autouse=True)
def macos_native_rnn_fallback() -> Iterator[None]:
    """Keep PyTorch reference RNNs usable on macOS."""
    with _gated.native_rnn_fallback():
        yield


@pytest.fixture(autouse=True)
def _fresh_device_warnings() -> Iterator[None]:
    """The fallback warning appears once per process; let every test see it, in any order."""
    _device._WARNED_DEVICES.clear()
    yield
    _device._WARNED_DEVICES.clear()
