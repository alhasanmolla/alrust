# SPDX-License-Identifier: MIT OR Apache-2.0
"""Which LSTM and GRU calls run in Rust. Separate from test_lstm.py, which forces them all to.

The rules themselves are in ``router.use_rust_gated`` and ``router.use_rust_dense_lstm``.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Any

import pytest
import torch
import torch.nn as nn
from torch.nn.utils.rnn import PackedSequence, pack_padded_sequence

from alrust import _raw, router
from alrust.gru import AlRustGRU
from alrust.lstm import AlRustLSTM


def test_routing_rule(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.backends.cpu, "get_cpu_capability", lambda: "AVX2")
    f32 = torch.float32
    yes = [(16, 16, 31, 32, f32), (30, 16, 479, 256, f32), (30, 64, 1280, 128, f32)]
    no = [
        (30, 32, 960, 64, f32),  # equal lengths: PyTorch runs its dense kernel
        (30, 15, 300, 64, f32),  # too few sequences
        (15, 16, 200, 64, f32),  # too few steps
        (30, 32, 100, 31, f32),
        (30, 32, 100, 257, f32),
        (30, 32, 100, 64, torch.float64),
    ]
    assert all(router.use_rust_gated(*case) for case in yes)
    assert not any(router.use_rust_gated(*case) for case in no)
    monkeypatch.setattr(torch.backends.cpu, "get_cpu_capability", lambda: "AVX512")
    assert not any(router.use_rust_gated(*case) for case in yes)


def _data(y: torch.Tensor | PackedSequence) -> torch.Tensor:
    return y.data if isinstance(y, PackedSequence) else y


@pytest.mark.parametrize(
    ("ref_cls", "cls", "kernel"),
    [(nn.LSTM, AlRustLSTM, "lstm_forward"), (nn.GRU, AlRustGRU, "gru_forward")],
)
def test_only_variable_length_batches_reach_rust(
    ref_cls: Any, cls: Any, kernel: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(torch.backends.cpu, "get_cpu_capability", lambda: "AVX2")
    calls: list[str] = []
    real = getattr(_raw, kernel)

    def spy(*args: Any, **kwargs: Any) -> Any:
        calls.append(kernel)
        return real(*args, **kwargs)

    monkeypatch.setattr(_raw, kernel, spy)
    ref = ref_cls(4, 40)
    ours = cls.from_torch(ref)
    x = torch.randn(20, 16, 4)
    cases: list[tuple[Any, bool]] = [
        (pack_padded_sequence(x, [20] + [4] * 15), True),
        (pack_padded_sequence(x, [20] * 15 + [19]), True),  # hardly any padding
        (pack_padded_sequence(x, [20] * 16), False),  # equal lengths
        (pack_padded_sequence(x[:15], [15] + [4] * 15), False),  # too few steps
        (pack_padded_sequence(x[:, :8], [20] + [4] * 7), False),  # too few sequences
        (x, False),  # dense
        (x[0], False),  # unbatched
    ]
    for inputs, in_rust in cases:
        calls.clear()
        got, want = _data(ours(inputs)[0]), _data(ref(inputs)[0])
        assert calls == ([kernel] if in_rust else [])
        torch.testing.assert_close(got, want, atol=1e-5, rtol=1e-5)


def test_dense_lstm_rule(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.backends.cpu, "get_cpu_capability", lambda: "AVX2")
    f32 = torch.float32
    yes = [(1, 1, 64, f32), (500, 4, 256, f32)]
    no = [(9, 5, 128, f32), (9, 1, 63, f32), (9, 1, 257, f32), (9, 1, 128, torch.float64)]
    assert all(router.use_rust_dense_lstm(*case) for case in yes)
    assert not any(router.use_rust_dense_lstm(*case) for case in no)
    monkeypatch.setattr(torch.backends.cpu, "get_cpu_capability", lambda: "AVX512")
    assert not any(router.use_rust_dense_lstm(*case) for case in yes)


@pytest.mark.parametrize("options", [{}, {"num_layers": 2, "bidirectional": True, "dropout": 0.5}])
@pytest.mark.parametrize("batch_first", [False, True])
@pytest.mark.parametrize(("steps", "batch", "hidden"), [(1, 1, 64), (40, 1, 256), (70, 3, 133)])
def test_small_dense_inference_runs_in_rust(
    steps: int,
    batch: int,
    hidden: int,
    batch_first: bool,
    options: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(torch.backends.cpu, "get_cpu_capability", lambda: "AVX2")
    calls: list[int] = []
    real = _raw.lstm_forward

    def spy(*args: Any, **kwargs: Any) -> Any:
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(_raw, "lstm_forward", spy)
    ref = nn.LSTM(20, hidden, batch_first=batch_first, **options).eval()
    ours = AlRustLSTM.from_torch(ref).eval()
    x = torch.randn(batch, steps, 20) if batch_first else torch.randn(steps, batch, 20)
    layers = ref.num_layers * (2 if ref.bidirectional else 1)
    state = (torch.randn(layers, batch, hidden), torch.randn(layers, batch, hidden))
    with torch.no_grad():
        for hx in (None, state):
            calls.clear()
            (y, (h, c)), (y2, (h2, c2)) = ours(x, hx), ref(x, hx)
            assert len(calls) == layers
            for got, want in ((y, y2), (h, h2), (c, c2)):
                torch.testing.assert_close(got, want, atol=2e-5, rtol=2e-5)

    calls.clear()
    ours(x)  # gradients are recorded: PyTorch
    gru = nn.GRU(20, hidden)
    with torch.no_grad():
        AlRustGRU.from_torch(gru)(torch.randn(steps, batch, 20))  # no gate for the dense GRU
    assert calls == []


def test_dense_inference_from_several_python_threads(monkeypatch: pytest.MonkeyPatch) -> None:
    """The kernel splits one sequence over threads that wait for each other."""
    monkeypatch.setattr(torch.backends.cpu, "get_cpu_capability", lambda: "AVX2")
    ours = AlRustLSTM(64, 256).eval()
    inputs = [torch.randn(30, 1, 64) for _ in range(6)]

    def run(x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            return _data(ours(x)[0])

    want = [run(x) for x in inputs]
    with ThreadPoolExecutor(6) as pool:
        for _ in range(20):
            got = pool.map(run, inputs, timeout=60)
            assert all(torch.equal(a, b) for a, b in zip(got, want, strict=True))
