# SPDX-License-Identifier: MIT OR Apache-2.0
"""Batch B1: element-wise recurrences (alrust.scan), their layers (alrust.cells), alrust.optimize
and the calibration cache.

Ladder: NumPy float64 loops -> Rust against the PyTorch version of each layer, values and
gradients -> torch.autograd.gradcheck in float64 through the Rust kernels.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Iterator
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn as nn
from hypothesis import given, settings
from hypothesis import strategies as st
from torch.nn.utils.rnn import PackedSequence, pack_padded_sequence

import alrust
from alrust import _raw, router, scan
from alrust.cells import LRU, QRNN, RGLRU, SRU, IndRNN, MinGRU, MinLSTM, previous_rows

KERNELS = ("linear_scan_forward", "cell_forward", "complex_columns_forward")


class _Calls:
    """Counts Rust kernel calls, so that no test passes by comparing PyTorch with itself."""

    count = 0


@pytest.fixture
def route(monkeypatch: pytest.MonkeyPatch) -> Iterator[Any]:
    """``route(True)`` sends every call to Rust, ``route(False)`` to PyTorch."""
    for name in KERNELS:
        real = getattr(_raw, name)

        def counted(*args: Any, _real: Any = real, **kwargs: Any) -> Any:
            _Calls.count += 1
            return _real(*args, **kwargs)

        monkeypatch.setattr(_raw, name, counted)

    def set_route(rust: bool) -> None:
        monkeypatch.setattr(router, "use_rust_scan", lambda *_: rust)

    yield set_route


LAYERS: dict[str, Any] = {
    "MinGRU": lambda i, h, **k: MinGRU(i, h, **k),
    "MinLSTM": lambda i, h, **k: MinLSTM(i, h, **k),
    "QRNN1": lambda i, h, **k: QRNN(i, h, window=1, **k),
    "QRNN2": lambda i, h, **k: QRNN(i, h, window=2, **k),
    "RGLRU": lambda i, h, **k: RGLRU(i, **k),
    "LRU": lambda i, h, **k: LRU(i, h, **k),
    "IndRNN-relu": lambda i, h, **k: IndRNN(i, h, nonlinearity="relu", **k),
    "IndRNN-tanh": lambda i, h, **k: IndRNN(i, h, nonlinearity="tanh", **k),
    "SRU-same": lambda i, h, **k: SRU(i, i, **k),
    "SRU-proj": lambda i, h, **k: SRU(i, h, **k),
}
TOL = {torch.float32: 3e-5, torch.float64: 1e-11}


def _state(layer: nn.Module, batch: int, dtype: torch.dtype) -> torch.Tensor:
    size = int(getattr(layer, "hidden_size"))  # noqa: B009
    if isinstance(layer, LRU):
        return torch.randn(
            1, batch, size, dtype=torch.complex128 if dtype is torch.float64 else torch.complex64
        )
    return torch.randn(1, batch, size, dtype=dtype)


def _outputs(layer: nn.Module, inputs: Any, hx: torch.Tensor | None) -> list[torch.Tensor]:
    """Outputs, then gradients of a fixed random projection for the input, hx and parameters."""
    x = inputs.data if isinstance(inputs, PackedSequence) else inputs
    x = x.detach().clone().requires_grad_()
    hx = None if hx is None else hx.detach().clone().requires_grad_()
    if isinstance(inputs, PackedSequence):
        inputs = PackedSequence(
            x, inputs.batch_sizes, inputs.sorted_indices, inputs.unsorted_indices
        )
    else:
        inputs = x
    y, h_n = layer(inputs, hx)
    y = y.data if isinstance(y, PackedSequence) else y
    outs = [y, torch.view_as_real(h_n) if h_n.is_complex() else h_n]
    gen = torch.Generator().manual_seed(7)
    loss = torch.stack(
        [(o * torch.randn(o.shape, generator=gen, dtype=o.dtype)).sum() for o in outs]
    ).sum()
    wrt = [x, *([hx] if hx is not None else []), *layer.parameters()]
    grads = torch.autograd.grad(loss, wrt)
    return [o.detach() for o in outs] + [
        torch.view_as_real(g) if g.is_complex() else g for g in grads
    ]


def _compare(
    route: Any, name: str, inputs_fn: Any, dtype: torch.dtype, with_state: bool, **kw: Any
) -> None:
    torch.manual_seed(3)
    layer = LAYERS[name](6, 5, dtype=dtype, **kw)
    inputs, batch = inputs_fn(dtype)
    hx = _state(layer, batch, dtype) if with_state else None
    route(False)
    want = _outputs(layer, inputs, hx)
    route(True)
    before = _Calls.count
    got = _outputs(layer, inputs, hx)
    assert _Calls.count == before + 1, "the Rust kernel did not run"
    for g, w in zip(got, want, strict=True):
        assert g.shape == w.shape
        scale = max(1.0, float(w.abs().max())) if w.numel() else 1.0
        torch.testing.assert_close(g, w, rtol=0, atol=TOL[dtype] * scale)
    with torch.no_grad():  # inference
        route(True)
        y = layer(inputs, hx)[0]
    assert isinstance(y, type(inputs))


def _dense(dtype: torch.dtype) -> tuple[torch.Tensor, int]:
    return torch.randn(7, 3, 6, dtype=dtype), 3


def _batch_first(dtype: torch.dtype) -> tuple[torch.Tensor, int]:
    return torch.randn(3, 7, 6, dtype=dtype), 3


def _packed(dtype: torch.dtype) -> tuple[PackedSequence, int]:
    x = torch.randn(7, 4, 6, dtype=dtype)
    return pack_padded_sequence(x, [4, 7, 1, 5], enforce_sorted=False), 4


def _unbatched(dtype: torch.dtype) -> tuple[torch.Tensor, int]:
    return torch.randn(5, 6, dtype=dtype), 1


@pytest.mark.parametrize("name", list(LAYERS))
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("with_state", [False, True])
@pytest.mark.parametrize("layout", ["dense", "packed"])
def test_rust_matches_pytorch(
    route: Any, name: str, dtype: torch.dtype, with_state: bool, layout: str
) -> None:
    _compare(route, name, _dense if layout == "dense" else _packed, dtype, with_state)


@pytest.mark.parametrize("name", list(LAYERS))
def test_batch_first_and_unbatched(route: Any, name: str) -> None:
    _compare(route, name, _batch_first, torch.float32, True, batch_first=True)
    torch.manual_seed(3)
    layer = LAYERS[name](6, 5)
    x, _ = _unbatched(torch.float32)
    route(False)
    want = layer(x)
    route(True)
    got = layer(x)
    assert got[0].shape == want[0].shape and got[1].shape == want[1].shape
    torch.testing.assert_close(got[0], want[0], atol=3e-5, rtol=0)
    batched = layer(x.unsqueeze(1))
    torch.testing.assert_close(got[0], batched[0].squeeze(1), atol=0, rtol=0)


# ---------------------------------------------------------------------------------------------
# Step 1 of the ladder: independent NumPy float64 loops for the three kernels
# ---------------------------------------------------------------------------------------------


def _np_loop(
    sizes: list[int], width: int, state: np.ndarray, step: Any
) -> tuple[np.ndarray, np.ndarray]:
    out = np.zeros((sum(sizes), width))
    state = state.copy()
    first = 0
    for rows in sizes:
        for b in range(rows):
            out[first + b] = state[b] = step(first + b, state[b])
        first += rows
    return out, state


def _np(t: torch.Tensor) -> np.ndarray:
    return np.asarray(t.detach().numpy(), dtype=np.float64)


def test_kernels_match_numpy_float64(route: Any) -> None:
    route(True)
    sizes = [4, 4, 3, 1]
    steps = torch.tensor(sizes)
    rng = torch.Generator().manual_seed(0)
    n, w = sum(sizes), 6
    a, b, x = (torch.randn(n, w, dtype=torch.float64, generator=rng) for _ in range(3))
    u3 = torch.randn(n, 3 * w, dtype=torch.float64, generator=rng)
    h0 = torch.randn(4, w, dtype=torch.float64, generator=rng)
    vec = torch.randn(w, dtype=torch.float64, generator=rng)
    vec2 = torch.randn(w, dtype=torch.float64, generator=rng)

    h, hn = scan.linear_scan(a, b, h0, steps)
    rh, rn = _np_loop(sizes, w, _np(h0), lambda i, p: _np(a)[i] * p + _np(b)[i])
    np.testing.assert_allclose(_np(h), rh, atol=1e-14)
    np.testing.assert_allclose(_np(hn), rn, atol=1e-14)

    h, hn = scan.cell_scan("indrnn_tanh", x, h0, steps, p1=vec)
    rh, rn = _np_loop(sizes, w, _np(h0), lambda i, p: np.tanh(_np(x)[i] + _np(vec) * p))
    np.testing.assert_allclose(_np(h), rh, atol=1e-14)

    def sig(v: np.ndarray) -> np.ndarray:
        return np.asarray(1 / (1 + np.exp(-v)))

    uu = _np(u3)

    def cell(i: int, p: np.ndarray) -> np.ndarray:
        f = sig(uu[i, w : 2 * w] + _np(vec) * p)
        return np.asarray(f * p + (1 - f) * uu[i, :w])

    rc, rn = _np_loop(sizes, w, _np(h0), cell)
    h, cn = scan.cell_scan("sru", u3, h0, steps, x=x, p1=vec, p2=vec2)
    np.testing.assert_allclose(_np(cn), rn, atol=1e-14)
    prev = np.concatenate([_np(h0), rc])[np.r_[0:4, 4:8, 8:11, 12:13]]  # c_{t-1} of every row
    r = sig(uu[:, 2 * w :] + _np(vec2) * prev)
    np.testing.assert_allclose(_np(h), r * rc + (1 - r) * _np(x), atol=1e-14)

    # minGRU, from its equation
    u2 = torch.randn(n, 2 * w, dtype=torch.float64, generator=rng)
    z = sig(_np(u2)[:, :w])
    h, hn = scan.cell_scan("mingru", u2, h0, steps)
    rh, rn = _np_loop(sizes, w, _np(h0), lambda i, p: (1 - z[i]) * p + z[i] * _np(u2)[i, w:])
    np.testing.assert_allclose(_np(h), rh, atol=1e-14)
    np.testing.assert_allclose(_np(hn), rn, atol=1e-14)

    # Complex scan with one a per column
    a_col = torch.rand(w, dtype=torch.float64, generator=rng) - 0.5
    h, hn = scan.complex_columns(a_col, b, h0, steps)
    ac = _np(a_col).reshape(-1, 2)
    ca = ac[:, 0] + 1j * ac[:, 1]

    def rot(i: int, p: np.ndarray) -> np.ndarray:
        pc = p.reshape(-1, 2)
        out = ca * (pc[:, 0] + 1j * pc[:, 1]) + (_np(b)[i, 0::2] + 1j * _np(b)[i, 1::2])
        return np.stack([out.real, out.imag], -1).reshape(-1)

    rh, rn = _np_loop(sizes, w, _np(h0), rot)
    np.testing.assert_allclose(_np(h), rh, atol=1e-14)


# ---------------------------------------------------------------------------------------------
# gradcheck in float64, through Rust
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("packed", [False, True])
def test_gradcheck_kernels(route: Any, packed: bool) -> None:
    route(True)
    steps: Any = torch.tensor([3, 3, 2, 1]) if packed else (3, 2)
    n = int(steps.sum()) if packed else 6
    batch = 3 if packed else 2
    w = 4

    def rand(*shape: int) -> torch.Tensor:
        return torch.randn(*shape, dtype=torch.float64, requires_grad=True)

    a, b, h0 = rand(n, w), rand(n, w), rand(batch, w)
    assert torch.autograd.gradcheck(lambda a, b, h: scan.linear_scan(a, b, h, steps), (a, b, h0))
    assert torch.autograd.gradcheck(
        lambda a, b, h: scan.linear_scan(a, b, h, steps, complex=True), (a, b, h0)
    )
    a_col = rand(w)
    assert torch.autograd.gradcheck(
        lambda a, b, h: scan.complex_columns(a, b, h, steps), (a_col, b, h0)
    )
    x, p1, p2 = rand(n, w), rand(w), rand(w)
    for kind, (k, _, needs_x, params) in _raw.CELLS.items():
        u = torch.randn(n, k * w, dtype=torch.float64)
        if kind == "indrnn_relu":
            u = u + 0.3 * torch.sign(u)  # keep relu away from its kink
        u.requires_grad_()
        extra = {"x": x} if needs_x else {}
        ps = {"p1": p1, "p2": p2} if params == 2 else {"p1": p1} if params == 1 else {}

        def fn(
            u: torch.Tensor,
            h: torch.Tensor,
            *rest: torch.Tensor,
            kind: Any = kind,
            extra: Any = extra,
            ps: Any = ps,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            named: dict[str, Any] = dict(zip([*extra, *ps], rest, strict=True))
            return scan.cell_scan(kind, u, h, steps, **named)

        inputs = (u, h0, *extra.values(), *ps.values())
        assert torch.autograd.gradcheck(fn, inputs), kind


@pytest.mark.parametrize("name", list(LAYERS))
def test_gradcheck_layers(route: Any, name: str) -> None:
    route(True)
    torch.manual_seed(1)
    layer = LAYERS[name](3, 4, dtype=torch.float64)
    x = torch.randn(4, 2, 3, dtype=torch.float64, requires_grad=True)
    params = list(layer.parameters())

    def fn(x: torch.Tensor, *p: torch.Tensor) -> torch.Tensor:
        y = torch.func.functional_call(
            layer, dict(zip(dict(layer.named_parameters()), p, strict=True)), (x,)
        )
        out: torch.Tensor = y[0]
        return out

    assert torch.autograd.gradcheck(fn, (x, *params))


# ---------------------------------------------------------------------------------------------
# Random lengths and sizes
# ---------------------------------------------------------------------------------------------


@settings(max_examples=60, deadline=None)
@given(
    lengths=st.lists(st.integers(1, 12), min_size=1, max_size=7),
    width=st.integers(1, 9),
    kind=st.sampled_from(["linear", "complex", "columns", *_raw.CELLS]),
)
def test_random_layouts_match_pytorch(lengths: list[int], width: int, kind: str) -> None:
    patch = pytest.MonkeyPatch()
    try:
        x = torch.randn(max(lengths), len(lengths), 1)
        sizes = pack_padded_sequence(x, lengths, enforce_sorted=False).batch_sizes
        n, batch = int(sizes.sum()), int(sizes[0])
        w = 2 * width if kind in ("complex", "columns") else width
        a, b = torch.rand(n, w) * 2 - 1, torch.randn(n, w)
        h0 = torch.randn(batch, w)
        u3 = torch.randn(n, 3 * w)

        def run() -> tuple[torch.Tensor, torch.Tensor]:
            if kind in ("linear", "complex"):
                return scan.linear_scan(a, b, h0, sizes, complex=kind == "complex")
            if kind == "columns":
                return scan.complex_columns(a[0], b, h0, sizes)
            k, _, needs_x, params = _raw.CELLS[kind]
            extra = {"x": b} if needs_x else {}
            ps = {"p1": a[0], "p2": a[-1]} if params == 2 else {"p1": a[0]} if params == 1 else {}
            return scan.cell_scan(kind, u3[:, : k * w], h0, sizes, **extra, **ps)  # type: ignore[arg-type]

        patch.setattr(router, "use_rust_scan", lambda *_: False)
        want = run()
        patch.setattr(router, "use_rust_scan", lambda *_: True)
        got = run()
        for g, wt in zip(got, want, strict=True):
            torch.testing.assert_close(g, wt, atol=1e-5, rtol=1e-5)
    finally:
        patch.undo()


# ---------------------------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------------------------


def test_non_finite_values_behave_like_pytorch(route: Any) -> None:
    for bad in (float("nan"), float("inf"), -float("inf")):
        a, b = torch.rand(6, 2, 3), torch.randn(6, 2, 3)
        b[2, 1, 0] = bad
        route(False)
        want = scan.linear_scan(a, b)
        route(True)
        got = scan.linear_scan(a, b)
        for g, w in zip(got, want, strict=True):
            torch.testing.assert_close(g, w, equal_nan=True)


def test_strided_inputs_and_threads(route: Any) -> None:
    route(True)
    torch.manual_seed(0)
    big_a = torch.rand(80, 64, 200)[:, :, ::2]  # not contiguous, enough work for several threads
    big_b = torch.randn(80, 64, 100)
    assert not big_a.is_contiguous()
    want = scan.linear_scan_torch(
        big_a.reshape(-1, 100), big_b.reshape(-1, 100), torch.zeros(64, 100), (80, 64)
    )
    try:
        for threads in (1, 2, 3):
            alrust.set_num_threads(threads)
            got = scan.linear_scan(big_a, big_b)
            torch.testing.assert_close(got[0].reshape(-1, 100), want[0], atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(got[1], want[1], atol=1e-5, rtol=1e-5)
    finally:
        alrust.set_num_threads(0)


def test_bad_inputs_are_errors(route: Any) -> None:
    route(True)
    a = torch.rand(6, 4)
    with pytest.raises(ValueError):
        scan.linear_scan(a, torch.rand(6, 3), torch.zeros(2, 4), (3, 2))
    with pytest.raises(ValueError):
        scan.linear_scan(a, a, torch.zeros(2, 4), (4, 2))  # 8 rows expected
    with pytest.raises(ValueError):
        scan.linear_scan(a, a, torch.zeros(2, 4), torch.tensor([2, 3, 1]))  # increasing
    with pytest.raises(ValueError):
        scan.linear_scan(
            torch.rand(6, 3), torch.rand(6, 3), torch.zeros(2, 3), (3, 2), complex=True
        )
    with pytest.raises(ValueError):
        _raw.linear_scan_forward(a, a, torch.zeros(3, 4), (3, 2))  # wrong state rows
    with pytest.raises(ValueError):
        scan.cell_scan("indrnn_relu", a, torch.zeros(2, 4), (3, 2), p1=torch.rand(3))
    with pytest.raises(ValueError):
        scan.cell_scan("gru", a, torch.zeros(2, 4), (3, 2))  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        scan.cell_scan("mingru", a, torch.zeros(2, 4), (3, 2))  # needs 2 blocks of 4
    with pytest.raises(ValueError):
        scan.cell_scan(
            "sru", torch.rand(6, 12), torch.zeros(2, 4), (3, 2), p1=torch.rand(4), p2=torch.rand(4)
        )  # no x
    with pytest.raises(ValueError):
        scan.complex_columns(torch.rand(3), torch.rand(6, 4), torch.zeros(2, 4), (3, 2))
    with pytest.raises(ValueError):
        MinGRU(4, 5)(torch.randn(3, 2, 6))
    with pytest.raises(ValueError):
        MinGRU(4, 5)(torch.randn(3, 2, 4), torch.zeros(1, 3, 5))
    with pytest.raises(ValueError):
        LRU(4, 5)(torch.randn(3, 2, 4), torch.zeros(1, 2, 5))  # LRU states are complex


def test_mixed_dtypes_run_in_pytorch(route: Any) -> None:
    """Mixed dtypes never reach Rust; PyTorch promotes them as usual."""
    route(True)
    before = _Calls.count
    a, b = torch.rand(3, 2, 4), torch.rand(3, 2, 4, dtype=torch.float64)
    h, _ = scan.linear_scan(a, b)
    assert _Calls.count == before and h.dtype is torch.float64
    torch.testing.assert_close(h, scan.linear_scan(a.double(), b)[0])


def test_default_rule(monkeypatch: pytest.MonkeyPatch) -> None:
    """The B1 routing rule (DECISIONS.md, "Batch B1, routing"), boundary by boundary."""
    assert "mingru" in router.SCAN_KINDS and "indrnn" in router.SCAN_KINDS
    with pytest.raises(ValueError):
        router.use_rust_scan("gru", 1, 1, torch.float32)
    assert frozenset({"AVX2"}) == router.SCAN_CAPABILITIES
    f32 = torch.float32

    def rule(kind: str, width: int, steps: Any, training: bool = False, dtype: Any = f32) -> bool:
        return router.use_rust_scan(kind, 0, width, dtype, steps, training)

    for cap, dtype, want in (
        ("AVX2", f32, True),
        ("AVX2", torch.float64, False),
        ("AVX512", f32, False),
        ("DEFAULT", f32, False),
    ):
        monkeypatch.setattr(torch.backends.cpu, "get_cpu_capability", lambda c=cap: c)
        assert rule("sru", 64, (512, 8), dtype=dtype) is want
    monkeypatch.setattr(torch.backends.cpu, "get_cpu_capability", lambda: "AVX2")
    assert router.use_rust_scan("sru", 100, 64, f32) is False  # shape unknown
    assert rule("linear_scan", 64, (512, 8)) is False  # not gated on its own
    # Dense input: at least 256 steps (shorter was not compared with torch.compile).
    assert [rule("mingru", 64, (t, 8)) for t in (16, 128, 255, 256, 512, 4096)] == [
        False, False, False, True, True, True,
    ]  # fmt: skip
    # Measured range: hidden size up to 256, up to 64 sequences; LRU counts (re, im) pairs.
    assert rule("rglru", 256, (512, 64)) and not rule("rglru", 257, (512, 8))
    assert not rule("rglru", 64, (512, 65))
    assert rule("complex_scan", 512, (512, 8)) and not rule("complex_scan", 514, (512, 8))
    # Packed input: any length; batch_sizes[0] is the batch.
    packed = torch.tensor([8] * 12 + [5] * 4)  # T=16, B=8
    for kind in ("mingru", "qrnn", "rglru", "indrnn", "sru", "complex_scan"):
        assert rule(kind, 64 * (2 if kind == "complex_scan" else 1), packed), kind
    assert not rule("sru", 64, torch.tensor([65] * 4))
    # MinLSTM: short, narrow, small-batch packed inference stays in PyTorch, training does not.
    assert not rule("minlstm", 64, packed) and rule("minlstm", 64, packed, training=True)
    assert rule("minlstm", 128, packed)  # hidden 128 and up
    assert rule("minlstm", 64, torch.tensor([23] * 16))  # 23 sequences and up
    assert rule("minlstm", 64, torch.tensor([8] * 45))  # 45 steps and up
    assert rule("minlstm", 64, (512, 8))  # dense is not affected


def test_layers_follow_the_rule(route: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """Without forcing, a layer runs Rust exactly where the rule says so."""
    del route  # counts kernel calls; the shipped rule stays in place
    monkeypatch.setattr(torch.backends.cpu, "get_cpu_capability", lambda: "AVX2")
    torch.manual_seed(0)
    gru, lstm = MinGRU(4, 8), MinLSTM(4, 8)
    for layer, x, want in (
        (gru, torch.randn(256, 2, 4), True),
        (gru, torch.randn(128, 2, 4), False),
        (gru, torch.randn(256, 2, 4).double(), False),
        (lstm, pack_padded_sequence(torch.randn(16, 3, 4), [16, 9, 4]), False),
        (lstm, pack_padded_sequence(torch.randn(64, 3, 4), [64, 40, 9]), True),
    ):
        data = x.data if isinstance(x, PackedSequence) else x
        layer = layer.double() if data.dtype is torch.float64 else layer.float()
        before = _Calls.count
        with torch.no_grad():
            layer(x)
        assert (_Calls.count > before) is want, (type(layer).__name__, want)


def test_single_step_and_single_sequence(route: Any) -> None:
    for t, b in ((1, 1), (1, 5), (9, 1)):
        _compare(
            route,
            "SRU-same",
            lambda d, t=t, b=b: (torch.randn(t, b, 6, dtype=d), b),
            torch.float32,
            True,
        )


def test_previous_rows() -> None:
    sizes = torch.tensor([3, 2, 2, 1])
    assert previous_rows(sizes, 8, torch.device("cpu")).tolist() == [8, 8, 8, 0, 1, 3, 4, 5]
    assert previous_rows((3, 2), 6, torch.device("cpu")).tolist() == [6, 6, 0, 1, 2, 3]


def test_layers_are_modules() -> None:
    layer = MinGRU(4, 8)
    state = copy.deepcopy(layer.state_dict())
    other = MinGRU(4, 8)
    other.load_state_dict(state)
    x = torch.randn(5, 2, 4)
    torch.testing.assert_close(layer(x)[0], other(x)[0])
    assert "4, 8" in repr(layer)
    assert all(math.isfinite(float(p.detach().sum())) for p in LRU(4, 6).parameters())
    assert alrust.nn.SRU is SRU and alrust.nn.MinLSTM is MinLSTM


# ---------------------------------------------------------------------------------------------
# alrust.optimize
# ---------------------------------------------------------------------------------------------


class _Model(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.lstm = nn.LSTM(8, 16, num_layers=2, bidirectional=True)
        self.proj = nn.LSTM(32, 8, proj_size=4)
        self.gru = nn.GRU(4, 8)
        self.rnn = nn.RNN(8, 8)
        self.rnn2 = nn.RNN(8, 8, num_layers=2)  # not supported by AlRustRNN: stays
        self.head = nn.Sequential(
            nn.Linear(8, 8), nn.GELU(approximate="tanh"), nn.SiLU(), nn.Mish()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.proj(self.lstm(x)[0])[0]
        y = self.gru(y)[0]
        y = self.rnn2(self.rnn(y)[0])[0]
        out: torch.Tensor = self.head(y)
        return out


class _MyLSTM(nn.LSTM):
    pass


def test_optimize_keeps_results() -> None:
    torch.manual_seed(0)
    model = _Model().eval()
    fast = alrust.optimize(model)
    assert fast is not model and type(model.lstm) is nn.LSTM  # a copy by default
    assert sorted(alrust.optimize.__module__.split(".")) == ["alrust", "optimize"]
    from alrust.optimize import replaced_layers

    assert replaced_layers(fast) == ["lstm", "proj", "gru", "rnn", "head.1", "head.2", "head.3"]
    assert type(fast.rnn2) is nn.RNN and not fast.training
    x = torch.randn(6, 3, 8)
    with torch.no_grad():
        torch.testing.assert_close(fast(x), model(x), atol=1e-5, rtol=1e-5)
    assert alrust.optimize(model, inplace=True) is model and type(model.gru) is alrust.AlRustGRU


def test_optimize_layer_itself_and_subclasses() -> None:
    lstm = nn.LSTM(3, 4).train()
    new = alrust.optimize(lstm)
    assert isinstance(new, alrust.AlRustLSTM) and new.training
    mine = _MyLSTM(3, 4)
    assert type(alrust.optimize(mine)) is _MyLSTM
    linear = nn.Linear(3, 3)
    assert type(alrust.optimize(linear)) is nn.Linear


# ---------------------------------------------------------------------------------------------
# Calibration cache
# ---------------------------------------------------------------------------------------------


def test_calibrate_cached(monkeypatch: pytest.MonkeyPatch, tmp_path: Any) -> None:
    calls = []

    def fake(**kw: Any) -> router.Table:
        calls.append(kw)
        table = router.Table(
            fingerprint=router._fingerprint(),
            torch_threads=torch.get_num_threads(),
            alrust_threads=alrust.get_num_threads(),
            gate=router.GATE,
            activations=dict(router.BUILTIN),
        )
        router._table = table
        return table

    monkeypatch.setattr(router, "calibrate", fake)
    monkeypatch.setenv("ALRUST_CACHE_DIR", str(tmp_path))
    try:
        path = router.cache_path()
        assert path.parent == tmp_path and not path.exists()
        router.calibrate_cached()
        assert len(calls) == 1 and path.is_file()
        router.reset()
        router.calibrate_cached()  # from the file
        assert len(calls) == 1 and router.calibrated()
        path.write_text("{broken", encoding="utf-8")
        router.reset()
        router.calibrate_cached()
        assert len(calls) == 2
        old = torch.get_num_threads()
        torch.set_num_threads(max(1, old - 1) if old > 1 else 2)
        try:
            assert router.cache_path() != path
        finally:
            torch.set_num_threads(old)
    finally:
        router.reset()
