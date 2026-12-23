# SPDX-License-Identifier: MIT OR Apache-2.0
"""Batch B2: gated linear units and sparsemax, Rust against PyTorch and independent references."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from hypothesis import given, settings
from hypothesis import strategies as st

import alrust
from alrust import _b2_routes, _raw, router
from alrust.glu import GLU, GeGLU, ReGLU, SwiGLU, gated, geglu, glu, reglu, swiglu
from alrust.rms_norm import RMSNorm, rms_norm
from alrust.sparsemax import Sparsemax, sparsemax, sparsemax_torch

KINDS = ("glu", "swiglu", "geglu", "geglu_tanh", "reglu")
KERNELS = (
    "glu_forward",
    "glu_backward",
    "sparsemax_forward",
    "sparsemax_backward",
    "rms_norm_forward",
    "rms_norm_backward",
)


class _Calls:
    count = 0


@pytest.fixture
def rust(monkeypatch: pytest.MonkeyPatch) -> Any:
    """Counts Rust calls; ``rust(True)`` forces Rust, ``rust(False)`` PyTorch."""
    for name in KERNELS:
        real = getattr(_raw, name)

        def counted(*args: Any, _real: Any = real, **kwargs: Any) -> Any:
            _Calls.count += 1
            return _real(*args, **kwargs)

        monkeypatch.setattr(_raw, name, counted)

    def force(on: bool) -> None:
        monkeypatch.setattr(router, "use_rust_b2", lambda *_: on)

    return force


def reference(kind: str, x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    a, b = x.chunk(2, dim)
    acts: dict[str, Callable[[torch.Tensor], torch.Tensor]] = {
        "glu": torch.sigmoid,
        "swiglu": F.silu,
        "geglu": F.gelu,
        "geglu_tanh": lambda t: F.gelu(t, approximate="tanh"),
        "reglu": F.relu,
    }
    return a * acts[kind](b)  # activation on the second half, as F.glu


def sparsemax_numpy(z: np.ndarray) -> np.ndarray:
    """Row-wise sparsemax by bisection on the threshold: independent of the sort formula."""
    out = np.empty_like(z, dtype=np.float64)
    for i, row in enumerate(z.astype(np.float64)):
        lo, hi = row.max() - 1.0, row.max()
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if np.maximum(row - mid, 0).sum() > 1.0 else (lo, mid)
        out[i] = np.maximum(row - 0.5 * (lo + hi), 0)
    return out


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("shape,dim", [((5, 8), -1), ((3, 4, 6), 1), ((6, 3), 0), ((2, 2, 64), -1)])
def test_glu_matches_pytorch(
    rust: Any, kind: str, dtype: torch.dtype, shape: Any, dim: int
) -> None:
    rust(True)
    torch.manual_seed(0)
    x = torch.randn(*shape, dtype=dtype, requires_grad=True)
    before = _Calls.count
    y = gated(kind, x, dim)
    g = torch.randn_like(y)
    (gx,) = torch.autograd.grad(y, x, g)
    assert _Calls.count == before + 2  # forward and backward in Rust
    x2 = x.detach().clone().requires_grad_()
    want = reference(kind, x2, dim)
    (want_gx,) = torch.autograd.grad(want, x2, g)
    atol, rtol = (1e-6, 1e-5) if dtype is torch.float32 else (1e-12, 1e-10)
    torch.testing.assert_close(y, want, atol=atol, rtol=rtol)
    torch.testing.assert_close(gx, want_gx, atol=atol, rtol=rtol)


@pytest.mark.parametrize("kind", KINDS)
def test_glu_gradcheck(rust: Any, kind: str) -> None:
    rust(True)
    torch.manual_seed(1)
    x = torch.randn(4, 10, dtype=torch.float64)
    x = torch.where(x.abs() < 1e-2, x + 0.05, x).requires_grad_()  # away from ReLU's kink
    before = _Calls.count
    assert torch.autograd.gradcheck(lambda t: gated(kind, t), (x,))
    assert _Calls.count > before


def test_glu_public_names_and_modules(rust: Any) -> None:
    rust(True)
    x = torch.randn(3, 8)
    torch.testing.assert_close(glu(x), F.glu(x, -1))
    torch.testing.assert_close(swiglu(x), reference("swiglu", x))
    torch.testing.assert_close(reglu(x), reference("reglu", x))
    torch.testing.assert_close(geglu(x), reference("geglu", x), atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(
        geglu(x, approximate="tanh"), reference("geglu_tanh", x), atol=1e-6, rtol=1e-5
    )
    for module, kind in (
        (GLU(), "glu"),
        (SwiGLU(), "swiglu"),
        (ReGLU(), "reglu"),
        (GeGLU(), "geglu"),
    ):
        torch.testing.assert_close(module(x), reference(kind, x), atol=1e-6, rtol=1e-5)
    assert "dim=0" in repr(SwiGLU(0)) and "tanh" in repr(GeGLU(approximate="tanh"))
    assert alrust.nn.SwiGLU is SwiGLU and alrust.nn.sparsemax is sparsemax


def test_glu_inference_and_views(rust: Any) -> None:
    rust(True)
    base = torch.randn(6, 16)
    x = base[:, ::2]  # not contiguous
    with torch.no_grad():
        before = _Calls.count
        y = swiglu(x)
        assert _Calls.count == before + 1
    torch.testing.assert_close(y, reference("swiglu", x))
    torch.testing.assert_close(swiglu(-base), reference("swiglu", -base))  # negative view


def test_glu_errors_and_empty() -> None:
    with pytest.raises(ValueError, match="halves"):
        swiglu(torch.randn(3, 5))
    with pytest.raises(ValueError, match="unknown"):
        gated("tanhglu", torch.randn(2, 4))
    with pytest.raises(ValueError, match="approximate"):
        geglu(torch.randn(2, 4), approximate="erf")  # type: ignore[arg-type]
    assert swiglu(torch.randn(0, 4)).shape == (0, 2)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("shape,dim", [((7, 5), -1), ((3, 1), -1), ((4, 6, 9), 1), ((300, 40), -1)])
def test_sparsemax_matches_references(rust: Any, dtype: torch.dtype, shape: Any, dim: int) -> None:
    rust(True)
    torch.manual_seed(2)
    z = (torch.randn(*shape, dtype=dtype) * 3).requires_grad_()
    before = _Calls.count
    y = sparsemax(z, dim)
    g = torch.randn_like(y)
    (gz,) = torch.autograd.grad(y, z, g)
    assert _Calls.count == before + 2
    z2 = z.detach().clone().requires_grad_()
    want = sparsemax_torch(z2, dim)
    (want_gz,) = torch.autograd.grad(want, z2, g)
    atol, rtol = (1e-5, 1e-5) if dtype is torch.float32 else (1e-10, 1e-9)
    torch.testing.assert_close(y, want, atol=atol, rtol=rtol)
    torch.testing.assert_close(gz, want_gz, atol=atol, rtol=rtol)
    rows = y.detach().movedim(dim, -1).reshape(-1, shape[dim]).double().numpy()
    zs = z.detach().movedim(dim, -1).reshape(-1, shape[dim]).numpy()
    np.testing.assert_allclose(
        rows, sparsemax_numpy(zs), atol=1e-5 if dtype is torch.float32 else 1e-9
    )
    np.testing.assert_allclose(rows.sum(-1), 1.0, atol=1e-5)


def test_sparsemax_gradcheck_and_module(rust: Any) -> None:
    rust(True)
    torch.manual_seed(3)
    z = (torch.randn(5, 7, dtype=torch.float64) * 2).requires_grad_()
    assert torch.autograd.gradcheck(sparsemax, (z,))
    torch.testing.assert_close(Sparsemax(0)(z.detach()), sparsemax_torch(z.detach(), 0))
    assert "dim=0" in repr(Sparsemax(0))


def test_sparsemax_special_rows(rust: Any) -> None:
    rust(True)
    z = torch.tensor([[1.0, float("nan")], [0.0, float("inf")], [1.0, float("-inf")], [2.0, 2.0]])
    y = sparsemax(z)
    assert torch.isnan(y[0]).all() and torch.isnan(y[1]).all()
    assert y[2].tolist() == [1.0, 0.0] and y[3].tolist() == [0.5, 0.5]


@settings(max_examples=30, deadline=None)
@given(
    rows=st.integers(1, 6),
    width=st.integers(1, 40),
    scale=st.sampled_from([0.01, 1.0, 50.0]),
    seed=st.integers(0, 10_000),
)
def test_sparsemax_hypothesis(rows: int, width: int, scale: float, seed: int) -> None:
    gen = torch.Generator().manual_seed(seed)
    z = torch.randn(rows, width, generator=gen, dtype=torch.float64) * scale
    y = _raw.sparsemax_forward(z)
    np.testing.assert_allclose(y.numpy(), sparsemax_numpy(z.numpy()), atol=1e-9 * max(scale, 1))


def test_routing_follows_the_gate(monkeypatch: pytest.MonkeyPatch) -> None:
    """DECISIONS.md, "Batch B2, routing": AVX2 and float32 only, the gate's HERO and ADOPT
    points only, nothing outside the measured range, and nothing for what was not gated."""
    assert frozenset({"AVX2"}) == router.B2_CAPABILITIES
    with pytest.raises(ValueError):
        router.use_rust_b2("no_such_op", 1, 1, torch.float32, False)
    monkeypatch.setattr(torch.backends.cpu, "get_cpu_capability", lambda: "AVX2")
    table = _b2_routes.TABLE
    kinds = {"glu", "swiglu", "geglu", "reglu", "sparsemax", "rms_norm"}
    assert {k for k, _ in table} == kinds
    opened = 0
    for (kind, training), (rs, ws, open_points) in table.items():
        assert len(rs) * len(ws) == 12
        for r in rs:
            for w in ws:
                want = (r, w) in open_points
                opened += want
                assert router.use_rust_b2(kind, r, w, torch.float32, training) is want
                assert not router.use_rust_b2(kind, r, w, torch.float64, training)
        assert not router.use_rust_b2(kind, rs[-1] + 1, ws[-1], torch.float32, training)
        assert not router.use_rust_b2(kind, rs[0], ws[-1] * 2, torch.float32, training)
        assert not router.use_rust_b2(kind, rs[0], ws[0] - 1, torch.float32, training)
    assert opened == 65  # 57 HERO and 8 ADOPT rows of the 144 on the reference machine
    # examples from the gate: Sparsemax 64 x 1024 inference (25.9x) is open, its 1 x 1024
    # inference row (DELEGATE on its p95 bound) is not; GLU 1 x 256 (0.59x) is not
    assert router.use_rust_b2("sparsemax", 64, 1024, torch.float32, False)
    assert not router.use_rust_b2("sparsemax", 1, 1024, torch.float32, False)
    assert not router.use_rust_b2("glu", 1, 256, torch.float32, False)
    # a cell runs halfway (log scale) to the next measured value: 64 x 1024 holds 64 x 362
    assert router.use_rust_b2("sparsemax", 64, 362, torch.float32, False)
    for kind in ("geglu_tanh", "rms_norm_plain"):  # not gated
        assert all(
            not router.use_rust_b2(kind, r, w, torch.float32, t)
            for r in (1, 16, 256, 4096)
            for w in (256, 1024, 4096)
            for t in (False, True)
        )
    for cap in ("AVX512", "DEFAULT"):
        monkeypatch.setattr(torch.backends.cpu, "get_cpu_capability", lambda c=cap: c)
        assert not any(
            router.use_rust_b2(k, r, w, torch.float32, t)
            for (k, t), (_, _, pts) in table.items()
            for r, w in pts
        )


def _asked(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, int, int, bool]]:
    """Records what the modules ask the router, and lets PyTorch run."""
    asked: list[tuple[str, int, int, bool]] = []

    def spy(kind: str, rows: int, width: int, dtype: torch.dtype, training: bool) -> bool:
        asked.append((kind, rows, width, training))
        return False

    monkeypatch.setattr(router, "use_rust_b2", spy)
    return asked


def test_modules_ask_the_router_with_the_gate_shapes(monkeypatch: pytest.MonkeyPatch) -> None:
    asked = _asked(monkeypatch)
    with torch.no_grad():
        swiglu(torch.randn(16, 2048))
        sparsemax(torch.randn(64, 128))
        rms_norm(torch.randn(3, 5, 256), 256, torch.ones(256))
        rms_norm(torch.randn(4, 256), 256)
        geglu(torch.randn(2, 512), approximate="tanh")
    assert asked == [
        ("swiglu", 16, 1024, False),
        ("sparsemax", 64, 128, False),
        ("rms_norm", 15, 256, False),
        ("rms_norm_plain", 4, 256, False),
        ("geglu_tanh", 2, 256, False),
    ]


def test_a_weight_with_a_gradient_makes_a_training_call(monkeypatch: pytest.MonkeyPatch) -> None:
    """RMSNorm straight on the data: the input needs no gradient, the weight does, so the
    backward pass runs and the training row of the table applies."""
    asked = _asked(monkeypatch)
    rms_norm(torch.randn(4, 256), 256, torch.ones(256, requires_grad=True))
    with torch.no_grad():
        rms_norm(torch.randn(4, 256), 256, torch.ones(256, requires_grad=True))
    assert [a[3] for a in asked] == [True, False]


def test_shipped_rule_runs_pytorch_outside_the_gate(
    rust: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    del rust  # counts only; the shipped rule decides
    monkeypatch.setattr(torch.backends.cpu, "get_cpu_capability", lambda: "AVX2")
    before = _Calls.count
    swiglu(torch.randn(4, 8))  # width 4: below the measured widths
    sparsemax(torch.randn(4, 8))
    assert _Calls.count == before
    sparsemax(torch.randn(64, 1024))  # an open point
    assert _Calls.count == before + 1


def test_raw_kernels_reject_bad_tensors() -> None:
    with pytest.raises(TypeError):
        _raw.glu_forward("swiglu", torch.randn(4, 8)[:, ::2])
    with pytest.raises(ValueError):
        _raw.glu_forward("swiglu", torch.randn(4, 7))
    with pytest.raises(ValueError):
        _raw.sparsemax_backward(torch.randn(3, 4), torch.randn(3, 5))
    with pytest.raises(ValueError, match="unknown"):
        _raw.glu_forward("softplus", torch.randn(2, 4))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("weighted", [True, False])
@pytest.mark.parametrize(
    "shape,norm", [((5, 16), (16,)), ((2, 3, 8), (8,)), ((4, 3, 5), (3, 5)), ((2, 1000), (1000,))]
)
@pytest.mark.parametrize("eps", [None, 1e-5])
def test_rms_norm_matches_pytorch(
    rust: Any, dtype: torch.dtype, weighted: bool, shape: Any, norm: Any, eps: float | None
) -> None:
    rust(True)
    torch.manual_seed(4)
    x = torch.randn(*shape, dtype=dtype, requires_grad=True)
    w = (torch.rand(norm, dtype=dtype) + 0.5).requires_grad_() if weighted else None
    before = _Calls.count
    y = rms_norm(x, norm, w, eps)
    g = torch.randn_like(y)
    grads = torch.autograd.grad(y, [x] + ([w] if w is not None else []), g)
    assert _Calls.count == before + 2
    x2 = x.detach().clone().requires_grad_()
    w2 = None if w is None else w.detach().clone().requires_grad_()
    want = F.rms_norm(x2, norm, w2, eps)
    want_grads = torch.autograd.grad(want, [x2] + ([w2] if w2 is not None else []), g)
    atol, rtol = (1e-5, 1e-5) if dtype is torch.float32 else (1e-11, 1e-10)
    torch.testing.assert_close(y, want, atol=atol, rtol=rtol)
    for a, b in zip(grads, want_grads, strict=True):
        torch.testing.assert_close(a, b, atol=atol, rtol=rtol)


def test_rms_norm_gradcheck_module_and_errors(rust: Any) -> None:
    rust(True)
    torch.manual_seed(5)
    x = torch.randn(3, 6, dtype=torch.float64, requires_grad=True)
    w = (torch.rand(6, dtype=torch.float64) + 0.5).requires_grad_()
    assert torch.autograd.gradcheck(lambda a, b: rms_norm(a, 6, b, 1e-6), (x, w))
    ours, theirs = RMSNorm(6), torch.nn.RMSNorm(6)
    assert ours.state_dict().keys() == theirs.state_dict().keys()
    assert repr(ours).replace("RMSNorm", "") == repr(theirs).replace("RMSNorm", "")
    assert RMSNorm(6, elementwise_affine=False).weight is None
    xs = torch.randn(4, 6)
    torch.testing.assert_close(ours(xs), theirs(xs))
    with pytest.raises(ValueError, match="normalized_shape"):
        rms_norm(xs, 5)
    with pytest.raises(ValueError, match="weight"):
        rms_norm(xs, 6, torch.ones(5))
    with torch.no_grad():
        before = _Calls.count
        torch.testing.assert_close(rms_norm(xs, 6), F.rms_norm(xs, (6,)))
        assert _Calls.count == before + 1
    assert alrust.nn.RMSNorm is RMSNorm and alrust.nn.rms_norm is rms_norm


def test_rms_norm_shipped_rule_runs_pytorch(rust: Any) -> None:
    del rust
    before = _Calls.count
    rms_norm(torch.randn(4, 8), 8)
    assert _Calls.count == before
