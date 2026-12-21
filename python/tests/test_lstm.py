# SPDX-License-Identifier: MIT OR Apache-2.0
"""LSTM and GRU: parity with PyTorch, gradients, and edge cases."""

from __future__ import annotations

import copy
import io
import pickle
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import pytest
import torch
import torch.nn as nn
from hypothesis import given, settings
from hypothesis import strategies as st
from torch.nn.utils.rnn import PackedSequence, pack_padded_sequence

import alrust
from alrust import _gated, _raw, router
from alrust.gru import AlRustGRU
from alrust.lstm import AlRustLSTM

TOL = {torch.float32: 2e-5, torch.float64: 1e-11}
OURS: dict[str, Any] = {"LSTM": AlRustLSTM, "GRU": AlRustGRU}
REF: dict[str, Any] = {"LSTM": nn.LSTM, "GRU": nn.GRU}
KINDS = pytest.mark.parametrize("kind", ["LSTM", "GRU"])


@pytest.mark.parametrize("platform, enabled", [("darwin", False), ("linux", None)])
def test_native_fallback_disables_mkldnn_on_macos(
    monkeypatch: pytest.MonkeyPatch, platform: str, enabled: bool | None
) -> None:
    calls: list[bool] = []

    @contextmanager
    def flags(*, enabled: bool) -> Iterator[None]:
        calls.append(enabled)
        yield

    monkeypatch.setattr(sys, "platform", platform)
    monkeypatch.setattr(torch.backends.mkldnn, "flags", flags)
    with _gated.native_rnn_fallback():
        pass
    assert calls == ([] if enabled is None else [enabled])


@pytest.mark.parametrize("kind", [nn.LSTM, nn.GRU, nn.RNN])
def test_native_rnn_forward_is_wrapped_on_macos(
    monkeypatch: pytest.MonkeyPatch, kind: type[Any]
) -> None:
    calls: list[bool] = []

    @contextmanager
    def flags(*, enabled: bool) -> Iterator[None]:
        calls.append(enabled)
        yield

    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(torch.backends.mkldnn, "flags", flags)
    monkeypatch.setattr(_gated, "_native_rnn_forwards_installed", False)

    def original(self: Any, *args: Any, **kwargs: Any) -> torch.Tensor:
        del self, args, kwargs
        return torch.zeros(1)

    monkeypatch.setattr(kind, "forward", original)
    _gated.install_native_rnn_fallback()
    assert kind.forward is not original

    kind(1, 1)(torch.randn(1, 1, 1))
    assert calls == [False]


class _Calls:
    """Counts kernel calls, so that no test passes by comparing PyTorch with itself."""

    count = 0


def _counting(real: Any) -> Any:
    def counted(*args: Any, **kwargs: Any) -> Any:
        _Calls.count += 1
        return real(*args, **kwargs)

    return counted


@pytest.fixture(scope="module")
def rust() -> Iterator[type[_Calls]]:
    """Send every supported call to Rust, whatever the routing rule says."""
    patch = pytest.MonkeyPatch()
    patch.setattr(router, "use_rust_gated", lambda *_: True)
    for name in ("lstm_forward", "gru_forward"):
        patch.setattr(_raw, name, _counting(getattr(_raw, name)))
    yield _Calls
    patch.undo()


def _states(
    kind: str, batch: int, hidden: int, dtype: torch.dtype, count: int = 1
) -> list[torch.Tensor]:
    """``count`` is the number of layers times the number of directions."""
    size = count, batch, hidden
    return [torch.randn(size, dtype=dtype) for _ in range(2 if kind == "LSTM" else 1)]


def _hx(states: list[torch.Tensor]) -> Any:
    return None if not states else states[0] if len(states) == 1 else tuple(states)


def _flat(y: Any, state: Any) -> list[torch.Tensor]:
    data = y.data if isinstance(y, PackedSequence) else y
    return [data, *((state,) if isinstance(state, torch.Tensor) else state)]


def _run(
    model: Any, x: torch.Tensor, lengths: list[int] | None, states: list[torch.Tensor]
) -> list[torch.Tensor]:
    """Outputs, then the gradients of a fixed random projection of them."""
    x = x.clone().requires_grad_()
    states = [s.clone().requires_grad_() for s in states]
    inputs: Any = x
    if lengths is not None:
        inputs = pack_padded_sequence(x, lengths, model.batch_first, enforce_sorted=False)
    out = _flat(*model(inputs, _hx(states)))
    gen = torch.Generator().manual_seed(1)
    parts = [(o * torch.randn(o.shape, generator=gen, dtype=o.dtype)).sum() for o in out]
    grads = torch.autograd.grad(torch.stack(parts).sum(), [x, *states, *model.parameters()])
    return [*out, *grads]


def _compare(
    kind: str,
    dtype: torch.dtype,
    shape: tuple[int, int, int, int],
    lengths: list[int] | None = None,
    bias: bool = True,
    batch_first: bool = False,
    with_state: bool = True,
    **options: Any,
) -> None:
    steps, batch, n_in, hidden = shape
    ref = REF[kind](n_in, hidden, bias=bias, batch_first=batch_first, dtype=dtype, **options)
    ours = OURS[kind].from_torch(ref)
    x = torch.randn((batch, steps, n_in) if batch_first else (steps, batch, n_in), dtype=dtype)
    count = ref.num_layers * (2 if ref.bidirectional else 1)
    states = _states(kind, batch, hidden, dtype, count) if with_state else []
    before = _Calls.count
    for got, want in zip(
        _run(ours, x, lengths, states), _run(ref, x, lengths, states), strict=True
    ):
        assert got.shape == want.shape
        scale = max(1.0, float(want.detach().abs().max()))
        torch.testing.assert_close(got, want, rtol=0, atol=TOL[dtype] * scale)
    with torch.no_grad():  # the inference path has its own code
        inputs: list[Any] = [x]
        if lengths is not None:
            inputs.append(pack_padded_sequence(x, lengths, batch_first, enforce_sorted=False))
        for data in inputs:
            for got, want in zip(
                _flat(*ours(data, _hx(states))), _flat(*ref(data, _hx(states))), strict=True
            ):
                torch.testing.assert_close(got, want, rtol=0, atol=TOL[dtype])
    assert _Calls.count == before + count * (1 + len(inputs))


@KINDS
@pytest.mark.parametrize("hidden", [32, 100, 256])
@pytest.mark.parametrize(
    "lengths",
    [[40] * 19 + [39], [18, 17, 18, 16] * 5, [60] + [2] * 19],
    ids=["one shorter", "nearly equal", "one long"],
)
def test_packed_batches_at_the_edges_of_the_rule(
    rust: type[_Calls], kind: str, hidden: int, lengths: list[int]
) -> None:
    shape = max(lengths), len(lengths), 24, hidden
    _compare(kind, torch.float32, shape, lengths)


@KINDS
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("bias", [True, False])
@pytest.mark.parametrize("batch_first", [False, True])
@pytest.mark.parametrize("lengths", [None, [5, 2, 7]])
def test_matches_torch(
    rust: type[_Calls],
    kind: str,
    dtype: torch.dtype,
    bias: bool,
    batch_first: bool,
    lengths: list[int] | None,
) -> None:
    for with_state in (True, False):
        _compare(kind, dtype, (7, 3, 4, 9), lengths, bias, batch_first, with_state)


@KINDS
@pytest.mark.parametrize(
    "shape", [(1, 1, 3, 5), (1, 6, 8, 16), (170, 1, 12, 33), (40, 24, 64, 96), (3, 100, 30, 64)]
)
def test_matches_torch_in_every_engine_path(
    rust: type[_Calls], kind: str, shape: tuple[int, int, int, int]
) -> None:
    _compare(kind, torch.float32, shape)


@KINDS
@settings(max_examples=40, deadline=None)
@given(
    lengths=st.lists(st.integers(1, 14), min_size=1, max_size=9),
    n_in=st.integers(1, 20),
    hidden=st.integers(1, 20),
)
def test_random_variable_lengths_match_torch(
    rust: type[_Calls], kind: str, lengths: list[int], n_in: int, hidden: int
) -> None:
    _compare(kind, torch.float32, (max(lengths), len(lengths), n_in, hidden), lengths)


@KINDS
@pytest.mark.parametrize("lengths", [[1], [3, 1, 2]])
@pytest.mark.parametrize("bias", [True, False])
def test_gradcheck(rust: type[_Calls], kind: str, lengths: list[int], bias: bool) -> None:
    model = OURS[kind](2, 3, bias=bias).double()
    x = torch.randn(max(lengths), len(lengths), 2, dtype=torch.float64, requires_grad=True)
    states = [s.requires_grad_() for s in _states(kind, len(lengths), 3, torch.float64)]

    def fn(x: torch.Tensor, *rest: torch.Tensor) -> list[torch.Tensor]:
        packed = pack_padded_sequence(x, lengths, enforce_sorted=False)
        return _flat(*model(packed, _hx(list(rest[: len(states)]))))

    assert torch.autograd.gradcheck(fn, (x, *states, *model.parameters()))


@KINDS
def test_unused_outputs_and_frozen_inputs(rust: type[_Calls], kind: str) -> None:
    ref = REF[kind](4, 6)
    ours = OURS[kind].from_torch(ref)
    x = torch.randn(5, 3, 4)
    for model in (ref, ours):
        model.weight_hh_l0.requires_grad_(False)
        torch.autograd.backward(_flat(*model(x))[-1].sum())  # only the last state is used
    assert ours.weight_hh_l0.grad is None
    for name in ("weight_ih_l0", "bias_ih_l0", "bias_hh_l0"):
        torch.testing.assert_close(getattr(ours, name).grad, getattr(ref, name).grad)
    assert ours.bias_ih_l0.grad.data_ptr() != ours.bias_hh_l0.grad.data_ptr()


@KINDS
def test_training_a_few_steps_follows_torch(rust: type[_Calls], kind: str) -> None:
    ref = REF[kind](5, 8)
    ours = OURS[kind].from_torch(ref)
    x, target = torch.randn(6, 4, 5), torch.randn(6, 4, 8)
    for model in (ref, ours):
        opt = torch.optim.SGD(model.parameters(), lr=0.1)
        for _ in range(5):
            opt.zero_grad()
            ((model(x)[0] - target) ** 2).mean().backward()
            opt.step()
    for a, b in zip(ours.parameters(), ref.parameters(), strict=True):
        torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-5)


@KINDS
def test_unbatched_empty_and_bad_inputs(rust: type[_Calls], kind: str) -> None:
    ref = REF[kind](4, 5)
    ours = OURS[kind].from_torch(ref)
    x = torch.randn(6, 4)
    for states in ([], [s.squeeze(0) for s in _states(kind, 1, 5, torch.float32)]):
        for a, b in zip(_flat(*ours(x, _hx(states))), _flat(*ref(x, _hx(states))), strict=True):
            torch.testing.assert_close(a, b)
    empty = torch.randn(3, 0, 4)
    assert ours(empty)[0].shape == ref(empty)[0].shape
    wrong_batch = _hx(_states(kind, 3, 5, torch.float32))
    wrong_size = _hx(_states(kind, 2, 6, torch.float32))
    bad: list[tuple[torch.Tensor, Any]] = [
        (torch.randn(0, 2, 4), None),
        (torch.randn(3, 2, 7), None),
        (torch.randn(3, 2, 4), wrong_batch),
        (torch.randn(3, 2, 4), wrong_size),
        (torch.randn(3, 2, 4, dtype=torch.float64), None),
    ]
    for args in bad:
        for model in (ref, ours):
            with pytest.raises((RuntimeError, ValueError, TypeError)):
                model(*args)


def test_lstm_projections_run_in_pytorch(rust: type[_Calls]) -> None:
    """No Rust kernel has ``proj_size``: such an LSTM must behave exactly like PyTorch's."""
    ref = nn.LSTM(4, 5, proj_size=2, num_layers=2, bidirectional=True)
    ours = AlRustLSTM.from_torch(ref)
    assert ours.proj_size == 2
    x = torch.randn(6, 3, 4)
    packed = pack_padded_sequence(x, [6, 4, 2])
    before = _Calls.count
    for data in (x, packed):
        got, want = _flat(*ours(data)), _flat(*ref(data))
        for a, b in zip(got, want, strict=True):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
    assert _Calls.count == before


SHAPES = pytest.mark.parametrize(
    ("layers", "bidirectional"), [(1, True), (2, False), (2, True), (3, True)]
)


@KINDS
@SHAPES
@pytest.mark.parametrize("bias", [True, False])
@pytest.mark.parametrize("lengths", [[5, 2, 7], [40] * 19 + [39], [60] + [2] * 19, None])
def test_stacked_matches_torch(
    rust: type[_Calls],
    kind: str,
    layers: int,
    bidirectional: bool,
    bias: bool,
    lengths: list[int] | None,
) -> None:
    shape = (max(lengths), len(lengths), 11, 37) if lengths else (6, 4, 5, 9)
    for dtype in (torch.float32, torch.float64):
        for with_state in (True, False):
            _compare(
                kind,
                dtype,
                shape,
                lengths,
                bias,
                with_state=with_state,
                num_layers=layers,
                bidirectional=bidirectional,
            )


@KINDS
@settings(max_examples=40, deadline=None)
@given(
    lengths=st.lists(st.integers(1, 30), min_size=1, max_size=20),
    n_in=st.integers(1, 20),
    hidden=st.integers(1, 40),
    layers=st.integers(1, 3),
    bidirectional=st.booleans(),
)
def test_random_stacks_match_torch(
    rust: type[_Calls],
    kind: str,
    lengths: list[int],
    n_in: int,
    hidden: int,
    layers: int,
    bidirectional: bool,
) -> None:
    shape = max(lengths), len(lengths), n_in, hidden
    _compare(
        kind,
        torch.float32,
        shape,
        lengths,
        num_layers=layers,
        bidirectional=bidirectional,
    )


@KINDS
@pytest.mark.parametrize(("layers", "bidirectional"), [(1, True), (2, False), (2, True)])
def test_stacked_gradcheck(rust: type[_Calls], kind: str, layers: int, bidirectional: bool) -> None:
    lengths = [3, 1, 2]
    model = OURS[kind](2, 2, num_layers=layers, bidirectional=bidirectional).double()
    x = torch.randn(3, 3, 2, dtype=torch.float64, requires_grad=True)
    count = layers * (2 if bidirectional else 1)
    states = [s.requires_grad_() for s in _states(kind, 3, 2, torch.float64, count)]

    def fn(x: torch.Tensor, *rest: torch.Tensor) -> list[torch.Tensor]:
        packed = pack_padded_sequence(x, lengths, enforce_sorted=False)
        return _flat(*model(packed, _hx(list(rest[: len(states)]))))

    assert torch.autograd.gradcheck(fn, (x, *states, *model.parameters()))


@KINDS
@pytest.mark.parametrize("bidirectional", [False, True])
def test_dropout_draws_the_same_masks_as_torch(
    rust: type[_Calls], kind: str, bidirectional: bool
) -> None:
    ref = REF[kind](7, 33, num_layers=3, bidirectional=bidirectional, dropout=0.4)
    ours = OURS[kind].from_torch(ref)
    lengths = [30, 4, 17, 30, 1]
    x = torch.randn(30, 5, 7)
    results = []
    for model in (ours, ref):
        torch.manual_seed(3)
        results.append(_run(model, x, lengths, []))
    for got, want in zip(*results, strict=True):
        torch.testing.assert_close(got, want, atol=2e-5, rtol=2e-5)
    torch.manual_seed(4)
    other = _run(ours, x, lengths, [])
    assert not torch.allclose(other[0], results[0][0])
    with torch.no_grad():  # no dropout in eval mode
        packed = pack_padded_sequence(x, lengths, enforce_sorted=False)
        got, want = (model.eval()(packed)[0].data for model in (ours, ref))
    torch.testing.assert_close(got, want, atol=2e-5, rtol=2e-5)


@KINDS
def test_stacked_state_dict_and_frozen_layers(rust: type[_Calls], kind: str) -> None:
    ref = REF[kind](4, 6, num_layers=2, bidirectional=True, dropout=0.1)
    ours = OURS[kind].from_torch(ref)
    assert (ours.num_layers, ours.bidirectional, ours.dropout) == (2, True, 0.1)
    assert list(ours.state_dict()) == list(ref.state_dict())
    packed = pack_padded_sequence(torch.randn(6, 3, 4), [6, 2, 5], enforce_sorted=False)
    for model in (ref.eval(), ours.eval()):
        for name, p in model.named_parameters():
            p.requires_grad_("l1" in name)
        model(packed)[0].data.sum().backward()
    for (name, a), b in zip(ours.named_parameters(), ref.parameters(), strict=True):
        assert (a.grad is None) == ("l0" in name)
        if a.grad is not None and b.grad is not None:
            torch.testing.assert_close(a.grad, b.grad, atol=1e-5, rtol=1e-5)


@KINDS
@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
def test_non_finite_inputs_behave_like_torch(rust: type[_Calls], kind: str, bad: float) -> None:
    ref = REF[kind](6, 17)
    ours = OURS[kind].from_torch(ref)
    x = torch.randn(9, 4, 6)
    x[3, 2, 1] = bad
    packed = pack_padded_sequence(x, [9] * 4)
    with torch.no_grad():
        got, want = ours(packed)[0].data, ref(packed)[0].data
    torch.testing.assert_close(got, want, equal_nan=True, atol=1e-5, rtol=1e-5)


@KINDS
def test_strided_inputs_threads_and_copies(rust: type[_Calls], kind: str) -> None:
    model = OURS[kind](8, 48)
    x = torch.randn(40, 32, 16)[:, :, ::2]
    assert not x.is_contiguous()
    want = model(x.contiguous())[0]
    try:
        for threads in (1, 2, 3):
            alrust.set_num_threads(threads)
            torch.testing.assert_close(model(x)[0], want, atol=1e-6, rtol=1e-6)
    finally:
        alrust.set_num_threads(0)
    buffer = io.BytesIO()
    torch.save(model.state_dict(), buffer)
    buffer.seek(0)
    loaded = OURS[kind](8, 48)
    loaded.load_state_dict(torch.load(buffer))
    for clone in (copy.deepcopy(model), pickle.loads(pickle.dumps(model)), loaded):
        assert torch.equal(clone(x)[0], want)


@KINDS
def test_second_order_gradients_raise(rust: type[_Calls], kind: str) -> None:
    model = OURS[kind](3, 4)
    x = torch.randn(2, 2, 3, requires_grad=True)
    (g,) = torch.autograd.grad(model(x)[0].sum(), x, create_graph=True)
    with pytest.raises(RuntimeError):
        torch.autograd.backward(g.sum())


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@KINDS
@pytest.mark.parametrize("options", [{}, {"num_layers": 2, "bidirectional": True}])
def test_cuda_uses_torch_and_can_copy_to_cpu(
    rust: type[_Calls], kind: str, options: dict[str, Any]
) -> None:
    ref = REF[kind](4, 6, **options)
    ours = OURS[kind].from_torch(ref).cuda()
    x = torch.randn(5, 3, 4)
    want = ref(x)[0]
    try:
        policies: list[alrust.DevicePolicy] = ["fallback", "copy_to_cpu"]
        for policy in policies:
            alrust.set_device_policy(policy)
            y = ours(x.cuda())[0]
            assert y.is_cuda
            torch.testing.assert_close(y.cpu(), want, atol=1e-5, rtol=1e-5)
    finally:
        alrust.set_device_policy("fallback")


@KINDS
def test_both_names_and_load_from_torch(kind: str) -> None:
    assert getattr(alrust.nn, kind) is OURS[kind] is getattr(alrust, f"AlRust{kind}")
    ref = REF[kind](3, 5, num_layers=2)
    ours = getattr(alrust.nn, kind)(3, 5, num_layers=2)
    assert ours.load_from_torch(ref) is ours
    for a, b in zip(ours.parameters(), ref.parameters(), strict=True):
        assert torch.equal(a, b) and a.data_ptr() != b.data_ptr()
    with pytest.raises(RuntimeError):
        ours.load_from_torch(REF[kind](3, 6, num_layers=2))


def test_every_pytorch_name_exists() -> None:
    for name in ("GELU", "GRU", "LSTM", "Mish", "RNN", "SiLU"):
        assert getattr(alrust.nn, name) is getattr(alrust, f"AlRust{name}")
        assert hasattr(torch.nn, name)
