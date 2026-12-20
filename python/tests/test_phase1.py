# SPDX-License-Identifier: MIT OR Apache-2.0
"""Phase 1 test suite: PyTorch parity, edge cases, Hypothesis, device policy, and gradcheck."""

from __future__ import annotations

import copy
import io
import pickle
import warnings
from collections.abc import Callable, Iterator

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from hypothesis import given, settings
from hypothesis import strategies as st
from torch.autograd import gradcheck
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

import alrust


def _make_torch_and_alrust_rnn(
    input_size: int,
    hidden_size: int,
    bias: bool,
    batch_first: bool,
    dtype: torch.dtype,
    backend: str = "auto",
) -> tuple[nn.RNN, alrust.AlRustRNN]:
    torch_rnn = nn.RNN(
        input_size=input_size,
        hidden_size=hidden_size,
        num_layers=1,
        nonlinearity="tanh",
        bias=bias,
        batch_first=batch_first,
        dtype=dtype,
    )
    rust_rnn = alrust.AlRustRNN.from_torch(torch_rnn, backend=backend)  # type: ignore[arg-type]
    return torch_rnn, rust_rnn


@pytest.fixture(autouse=True)
def _rust_kernels(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Test the Rust kernels themselves, not the routing to PyTorch."""
    monkeypatch.setattr(alrust.router, "use_rust_rnn", lambda *_: True)
    alrust.set_activation_policy("rust")
    yield
    alrust.set_activation_policy("auto")


# ---------------------------------------------------------------------------
# 1. RNN Forward & Backward Parity (Dense + Packed + PreparedRnn + Backends)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "dtype,atol,rtol", [(torch.float32, 1e-5, 1e-5), (torch.float64, 1e-10, 1e-10)]
)
@pytest.mark.parametrize("bias", [True, False])
@pytest.mark.parametrize("batch_first", [False, True])
@pytest.mark.parametrize("backend", ["auto", "faer", "matrixmultiply"])
def test_rnn_dense_parity_fwd_bwd(
    dtype: torch.dtype,
    atol: float,
    rtol: float,
    bias: bool,
    batch_first: bool,
    backend: str,
) -> None:
    torch.manual_seed(123)
    B, T, in_dim, H = 3, 5, 4, 6
    shape = (B, T, in_dim) if batch_first else (T, B, in_dim)
    x_ref = torch.randn(shape, dtype=dtype, requires_grad=True)
    h0_ref = torch.randn((1, B, H), dtype=dtype, requires_grad=True)
    x_al = x_ref.detach().clone().requires_grad_(True)
    h0_al = h0_ref.detach().clone().requires_grad_(True)

    torch_rnn, rust_rnn = _make_torch_and_alrust_rnn(in_dim, H, bias, batch_first, dtype, backend)

    y_ref, hn_ref = torch_rnn(x_ref, h0_ref)
    y_al, hn_al = rust_rnn(x_al, h0_al)

    torch.testing.assert_close(y_al, y_ref, atol=atol, rtol=rtol)
    torch.testing.assert_close(hn_al, hn_ref, atol=atol, rtol=rtol)

    w_y = torch.randn_like(y_ref)
    w_hn = torch.randn_like(hn_ref)
    (y_ref * w_y).sum().add((hn_ref * w_hn).sum()).backward()
    (y_al * w_y).sum().add((hn_al * w_hn).sum()).backward()

    assert x_al.grad is not None and x_ref.grad is not None
    assert h0_al.grad is not None and h0_ref.grad is not None
    torch.testing.assert_close(x_al.grad, x_ref.grad, atol=atol, rtol=rtol)
    torch.testing.assert_close(h0_al.grad, h0_ref.grad, atol=atol, rtol=rtol)
    for (n_ref, p_ref), (n_al, p_al) in zip(
        torch_rnn.named_parameters(), rust_rnn.named_parameters(), strict=True
    ):
        assert n_ref == n_al
        assert p_ref.grad is not None and p_al.grad is not None
        torch.testing.assert_close(p_al.grad, p_ref.grad, atol=atol, rtol=rtol)


@pytest.mark.parametrize("enforce_sorted", [False, True])
@pytest.mark.parametrize(
    "dtype,atol,rtol", [(torch.float32, 1e-5, 1e-5), (torch.float64, 1e-10, 1e-10)]
)
def test_rnn_packed_variable_length_parity(
    enforce_sorted: bool, dtype: torch.dtype, atol: float, rtol: float
) -> None:
    torch.manual_seed(99)
    lengths = torch.tensor(
        [5, 3, 4, 1] if not enforce_sorted else [5, 4, 3, 1], dtype=torch.int64
    )
    B, T_max, in_dim, H = 4, 5, 5, 7
    x_ref = torch.randn((B, T_max, in_dim), dtype=dtype, requires_grad=True)
    x_al = x_ref.detach().clone().requires_grad_(True)
    h0_ref = torch.randn((1, B, H), dtype=dtype, requires_grad=True)
    h0_al = h0_ref.detach().clone().requires_grad_(True)

    torch_rnn, rust_rnn = _make_torch_and_alrust_rnn(in_dim, H, True, True, dtype)

    packed_ref = pack_padded_sequence(
        x_ref, lengths, batch_first=True, enforce_sorted=enforce_sorted
    )
    packed_al = pack_padded_sequence(
        x_al, lengths, batch_first=True, enforce_sorted=enforce_sorted
    )

    out_ref, hn_ref = torch_rnn(packed_ref, h0_ref)
    out_al, hn_al = rust_rnn(packed_al, h0_al)

    unpacked_ref, lens_ref = pad_packed_sequence(out_ref, batch_first=True)
    unpacked_al, lens_al = pad_packed_sequence(out_al, batch_first=True)
    assert torch.equal(lens_al, lens_ref)
    torch.testing.assert_close(unpacked_al, unpacked_ref, atol=atol, rtol=rtol)
    torch.testing.assert_close(hn_al, hn_ref, atol=atol, rtol=rtol)

    (unpacked_ref.sum() + hn_ref.sum()).backward()
    (unpacked_al.sum() + hn_al.sum()).backward()
    assert x_al.grad is not None and x_ref.grad is not None
    assert h0_al.grad is not None and h0_ref.grad is not None
    torch.testing.assert_close(x_al.grad, x_ref.grad, atol=atol, rtol=rtol)
    torch.testing.assert_close(h0_al.grad, h0_ref.grad, atol=atol, rtol=rtol)


def test_rnn_edge_cases_and_cache_invalidation() -> None:
    # B=1, T=1, hx=None, non-contiguous input
    torch_rnn, rust_rnn = _make_torch_and_alrust_rnn(4, 3, True, False, torch.float64)
    x_raw = torch.randn((3, 1, 4), dtype=torch.float64)
    x_noncontig = x_raw.transpose(0, 1)[:, :1, :]  # non-contiguous [1, 1, 4]
    y_ref, hn_ref = torch_rnn(x_noncontig)
    y_al, hn_al = rust_rnn(x_noncontig)
    torch.testing.assert_close(y_al, y_ref, atol=1e-10, rtol=1e-10)
    torch.testing.assert_close(hn_al, hn_ref, atol=1e-10, rtol=1e-10)

    # Inference PreparedRnn cache invalidation after parameter mutation
    with torch.no_grad():
        y1, _ = rust_rnn(x_noncontig)
        rust_rnn.weight_ih_l0.zero_()
        rust_rnn.weight_hh_l0.zero_()
        assert rust_rnn.bias_ih_l0 is not None and rust_rnn.bias_hh_l0 is not None
        rust_rnn.bias_ih_l0.zero_()
        rust_rnn.bias_hh_l0.zero_()
        y2, _ = rust_rnn(x_noncontig)
        assert not torch.allclose(y1, y2)
        torch.testing.assert_close(y2, torch.zeros_like(y2), atol=1e-12, rtol=1e-12)

    # Mixed/unsupported dtype raises TypeError cleanly
    with pytest.raises(TypeError):
        rust_rnn(torch.ones((2, 1, 4), dtype=torch.float16))


@given(
    lengths=st.lists(st.integers(min_value=1, max_value=6), min_size=1, max_size=5),
    input_size=st.integers(min_value=1, max_value=6),
    hidden_size=st.integers(min_value=1, max_value=6),
    bias=st.booleans(),
)
@settings(max_examples=20, deadline=None)
def test_hypothesis_packed_rnn_matches_torch(
    lengths: list[int], input_size: int, hidden_size: int, bias: bool
) -> None:
    B = len(lengths)
    T_max = max(lengths)
    x = torch.randn((B, T_max, input_size), dtype=torch.float64)
    lens_t = torch.tensor(lengths, dtype=torch.int64)
    torch_rnn, rust_rnn = _make_torch_and_alrust_rnn(
        input_size, hidden_size, bias, True, torch.float64
    )
    packed = pack_padded_sequence(x, lens_t, batch_first=True, enforce_sorted=False)
    y_ref, hn_ref = torch_rnn(packed)
    with torch.no_grad():
        y_al, hn_al = rust_rnn(packed)
    torch.testing.assert_close(y_al.data, y_ref.data, atol=1e-10, rtol=1e-10)
    torch.testing.assert_close(hn_al, hn_ref, atol=1e-10, rtol=1e-10)


# ---------------------------------------------------------------------------
# 2. Custom Activations (GELU, SiLU, Mish) Parity & Edge Cases
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "dtype,atol,rtol", [(torch.float32, 1e-5, 1e-5), (torch.float64, 1e-10, 1e-10)]
)
@pytest.mark.parametrize(
    "shape",
    [
        (1, 8),
        (256, 256),  # AVX2, single-threaded
        (600, 500),  # >= 262_144 elements: AVX2 + Rayon
        (0, 4),      # empty tensor
        (2, 3, 5),
    ],
)
def test_activations_parity_and_edges(
    dtype: torch.dtype, atol: float, rtol: float, shape: tuple[int, ...]
) -> None:
    torch.manual_seed(7)
    x_ref = torch.randn(shape, dtype=dtype, requires_grad=True)
    x_al = x_ref.detach().clone().requires_grad_(True)

    pairs: list[tuple[Callable[[torch.Tensor], torch.Tensor], nn.Module]] = [
        (lambda t: F.gelu(t, approximate="none"), alrust.AlRustGELU(approximate="none")),
        (lambda t: F.gelu(t, approximate="tanh"), alrust.AlRustGELU(approximate="tanh")),
        (F.silu, alrust.AlRustSiLU()),
        (F.mish, alrust.AlRustMish()),
    ]
    for ref_fn, mod in pairs:
        x_r = x_ref.detach().clone().requires_grad_(True)
        x_a = x_al.detach().clone().requires_grad_(True)
        y_r: torch.Tensor = ref_fn(x_r)
        y_a: torch.Tensor = mod(x_a)
        torch.testing.assert_close(y_a, y_r, atol=atol, rtol=rtol)
        if y_r.numel() > 0:
            w = torch.randn_like(y_r)
            (y_r * w).sum().backward()  # type: ignore[no-untyped-call]
            (y_a * w).sum().backward()  # type: ignore[no-untyped-call]
            assert x_a.grad is not None and x_r.grad is not None
            torch.testing.assert_close(x_a.grad, x_r.grad, atol=atol, rtol=rtol)


def test_activations_noncontig_and_nan_inf() -> None:
    # Non-contiguous view
    x_base = torch.randn((4, 6), dtype=torch.float64)
    x_nc = x_base.t()
    torch.testing.assert_close(alrust.silu(x_nc), F.silu(x_nc), atol=1e-10, rtol=1e-10)

    # NaN / Inf does not panic
    x_special = torch.tensor(
        [float("nan"), float("inf"), float("-inf"), -30.0, 30.0], dtype=torch.float64
    )
    y_mish = alrust.mish(x_special)
    assert torch.isnan(y_mish[0])
    assert torch.isfinite(y_mish[3:]).all()


# ---------------------------------------------------------------------------
# 3. GNN CSR Neighbor Sampling
# ---------------------------------------------------------------------------


def test_csr_sample_neighbors_numpy_and_torch() -> None:
    indptr = np.array([0, 0, 2, 6, 9], dtype=np.int64)
    indices = np.array([1, 2, 0, 1, 2, 3, 0, 1, 2], dtype=np.int64)
    seeds = np.array([0, 1, 2, 3], dtype=np.int64)

    out_indptr, out_nbrs, out_eids = alrust.sample_neighbors(
        indptr, indices, seeds, fanout=3, replace=False, rng_seed=42
    )
    assert out_indptr.tolist() == [0, 0, 2, 5, 8]
    for i, u in enumerate(seeds):
        s, e = int(out_indptr[i]), int(out_indptr[i + 1])
        row_nbrs = out_nbrs[s:e]
        row_eids = out_eids[s:e]
        assert len(set(row_nbrs.tolist())) == len(row_nbrs)
        assert np.array_equal(indices[row_eids], row_nbrs)
        valid = set(indices[indptr[u] : indptr[u + 1]].tolist())
        assert set(row_nbrs.tolist()).issubset(valid)

    # PyTorch tensor container & determinism across repeated calls (including >=512 Rayon path)
    many_seeds = torch.arange(0, 4, dtype=torch.int64).repeat(200)  # 800 seeds
    o1 = alrust.sample_neighbors(
        torch.from_numpy(indptr),
        torch.from_numpy(indices),
        many_seeds,
        fanout=2,
        replace=False,
        rng_seed=7,
    )
    o2 = alrust.sample_neighbors(
        torch.from_numpy(indptr),
        torch.from_numpy(indices),
        many_seeds,
        fanout=2,
        replace=False,
        rng_seed=7,
    )
    assert isinstance(o1[0], torch.Tensor)
    assert torch.equal(o1[0], o2[0])
    assert torch.equal(o1[1], o2[1])
    assert torch.equal(o1[2], o2[2])

    # Out-of-bounds seed raises IndexError
    with pytest.raises(IndexError):
        alrust.sample_neighbors(indptr, indices, np.array([4], dtype=np.int64), fanout=2)


# ---------------------------------------------------------------------------
# 4. Step 4 of Verification Ladder: torch.autograd.gradcheck (float64)
# ---------------------------------------------------------------------------


def test_gradcheck_packed_tanh_rnn() -> None:
    torch.manual_seed(0)
    batch_sizes = torch.tensor([3, 2, 1], dtype=torch.int64)
    total_tokens = int(batch_sizes.sum())
    B, in_dim, H = 3, 4, 3

    x = torch.randn((total_tokens, in_dim), dtype=torch.float64, requires_grad=True)
    h0 = torch.randn((B, H), dtype=torch.float64, requires_grad=True)
    w_ih = torch.randn((H, in_dim), dtype=torch.float64, requires_grad=True)
    w_hh = torch.randn((H, H), dtype=torch.float64, requires_grad=True)
    b_ih = torch.randn((H,), dtype=torch.float64, requires_grad=True)
    b_hh = torch.randn((H,), dtype=torch.float64, requires_grad=True)

    assert gradcheck(
        lambda x_, h0_, wih_, whh_, bih_, bhh_: alrust.packed_tanh_rnn(
            x_, batch_sizes, h0_, wih_, whh_, bih_, bhh_
        ),
        (x, h0, w_ih, w_hh, b_ih, b_hh),
        eps=1e-6,
        atol=1e-5,
        rtol=1e-4,
    )


def test_gradcheck_activations() -> None:
    torch.manual_seed(1)
    x = torch.randn((3, 5), dtype=torch.float64, requires_grad=True)
    for fn in [
        lambda t: alrust.gelu(t, approximate="none"),
        lambda t: alrust.gelu(t, approximate="tanh"),
        alrust.silu,
        alrust.mish,
    ]:
        assert gradcheck(fn, (x,), eps=1e-6, atol=1e-5, rtol=1e-4)


# ---------------------------------------------------------------------------
# 5. v1 Device Policy Tests (CUDA if available)
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU not available")
def test_v1_device_policy_cuda() -> None:
    x = torch.randn((2, 4), device="cuda", dtype=torch.float32, requires_grad=True)
    try:
        alrust.set_device_policy("fallback")
        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            y = alrust.silu(x)
            assert y.device.type == "cuda"
            torch.testing.assert_close(y, F.silu(x))
            assert any("CPU-only" in str(w.message) for w in rec)

        alrust.set_device_policy("error")
        with pytest.raises(RuntimeError, match="CPU"):
            alrust.silu(x)

        alrust.set_device_policy("copy_to_cpu")
        y_cpu_copy = alrust.silu(x)
        assert y_cpu_copy.device.type == "cuda"
        torch.testing.assert_close(y_cpu_copy, F.silu(x))
    finally:
        alrust.set_device_policy("fallback")


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU not available")
def test_v1_rnn_cuda_fallback_matches_native() -> None:
    torch_rnn, rust_rnn = _make_torch_and_alrust_rnn(4, 6, True, True, torch.float32)
    torch_rnn, rust_rnn = torch_rnn.cuda(), rust_rnn.cuda()
    x = torch.randn((3, 5, 4), device="cuda")
    packed = pack_padded_sequence(x, torch.tensor([2, 5, 3]), True, enforce_sorted=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        y, hn = rust_rnn(x)
        yp, hnp = rust_rnn(packed)
    y_ref, hn_ref = torch_rnn(x)
    yp_ref, hnp_ref = torch_rnn(packed)
    assert y.device.type == "cuda"
    torch.testing.assert_close(y, y_ref, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(hn, hn_ref, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(yp.data, yp_ref.data, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(hnp, hnp_ref, atol=1e-5, rtol=1e-5)


# ---------------------------------------------------------------------------
# 6. Regressions
# ---------------------------------------------------------------------------


def _set_data_inplace(m: nn.Module) -> None:
    m.weight_ih_l0.data.add_(1.0)  # type: ignore[operator]


def _swap_data(m: nn.Module) -> None:
    m.weight_hh_l0.data = torch.full((3, 3), 0.3)


def _to_float64(m: nn.Module) -> None:
    m.double()


def _sgd_step(m: nn.Module) -> None:
    with torch.enable_grad():
        m(torch.ones(2, 1, 4))[0].sum().backward()
    torch.optim.SGD(m.parameters(), lr=0.5).step()


@pytest.mark.parametrize("mutate", [_set_data_inplace, _swap_data, _to_float64, _sgd_step])
def test_inference_cache_never_serves_stale_weights(mutate: Callable[[nn.Module], None]) -> None:
    torch_rnn, rust_rnn = _make_torch_and_alrust_rnn(4, 3, True, False, torch.float32)
    x = torch.randn(5, 2, 4)
    with torch.no_grad():
        rust_rnn(x)  # fill the cache
        mutate(torch_rnn)
        mutate(rust_rnn)
        x = x.to(rust_rnn.weight_ih_l0.dtype)
        torch.testing.assert_close(rust_rnn(x)[0], torch_rnn(x)[0], atol=1e-5, rtol=1e-5)


def _save_load(m: nn.Module) -> nn.Module:
    buf = io.BytesIO()
    torch.save(m, buf)
    buf.seek(0)
    loaded: nn.Module = torch.load(buf, weights_only=False)
    return loaded


def _deepcopy(m: nn.Module) -> nn.Module:
    return copy.deepcopy(m)


def _pickle(m: nn.Module) -> nn.Module:
    clone: nn.Module = pickle.loads(pickle.dumps(m))
    return clone


@pytest.mark.parametrize("clone", [_deepcopy, _pickle, _save_load])
def test_module_is_copyable_after_inference(clone: Callable[[nn.Module], nn.Module]) -> None:
    _, rust_rnn = _make_torch_and_alrust_rnn(4, 3, True, False, torch.float32)
    x = torch.randn(5, 2, 4)
    with torch.no_grad():
        y = rust_rnn(x)[0]
        torch.testing.assert_close(clone(rust_rnn)(x)[0], y)


def test_rnn_built_in_inference_mode() -> None:
    with torch.inference_mode():
        torch_rnn, rust_rnn = _make_torch_and_alrust_rnn(4, 3, True, False, torch.float64)
        x = torch.randn(5, 2, 4, dtype=torch.float64)
        torch.testing.assert_close(rust_rnn(x)[0], torch_rnn(x)[0])


@pytest.mark.parametrize("grad", [True, False])
@pytest.mark.parametrize("batch_first", [True, False])
@pytest.mark.parametrize("with_hx", [True, False])
def test_rnn_unbatched_and_empty_batch(grad: bool, batch_first: bool, with_hx: bool) -> None:
    torch_rnn, rust_rnn = _make_torch_and_alrust_rnn(4, 3, True, batch_first, torch.float64)
    empty = (0, 5, 4) if batch_first else (5, 0, 4)
    cases = [
        (torch.randn(5, 4, dtype=torch.float64), torch.randn(1, 3, dtype=torch.float64)),
        (torch.randn(empty, dtype=torch.float64), torch.randn(1, 0, 3, dtype=torch.float64)),
    ]
    with torch.set_grad_enabled(grad):
        for x, hx in cases:
            y_ref, hn_ref = torch_rnn(x, hx if with_hx else None)
            y, hn = rust_rnn(x, hx if with_hx else None)
            torch.testing.assert_close(y, y_ref)
            torch.testing.assert_close(hn, hn_ref)


@pytest.mark.parametrize("grad", [True, False])
def test_rnn_rejects_bad_shapes(grad: bool) -> None:
    _, rnn = _make_torch_and_alrust_rnn(4, 3, True, False, torch.float32)
    with torch.set_grad_enabled(grad):
        for x, hx in [
            (torch.ones(5, 2, 7), None),
            (torch.ones(5, 4, 2), None),
            (torch.ones(0, 2, 4), None),
            (torch.ones(5, 2, 4), torch.ones(2, 2, 3)),
            (torch.ones(5, 2, 4), torch.ones(1, 3, 3)),
        ]:
            with pytest.raises(ValueError):
                rnn(x, hx)


def test_rnn_propagates_nan() -> None:
    _, rnn = _make_torch_and_alrust_rnn(4, 16, True, False, torch.float32)
    x = torch.ones(3, 1, 4)
    x[1] = float("nan")
    with torch.no_grad():
        y = rnn(x)[0]
    assert torch.isfinite(y[0]).all()
    assert torch.isnan(y[1:]).all()


def test_second_order_gradients_raise_instead_of_being_wrong() -> None:
    x = torch.randn(4, dtype=torch.float64, requires_grad=True)
    (g,) = torch.autograd.grad((alrust.silu(x) * x).sum(), x, create_graph=True)
    with pytest.raises(RuntimeError, match="once_differentiable"):
        (g**2).sum().backward()  # type: ignore[no-untyped-call]


def test_native_fallback_helper_matches_kernel() -> None:
    """The function used for CUDA tensors is checked on CPU so CI covers it without a GPU."""
    from alrust.nn import _native_rnn_tanh  # type: ignore[attr-defined]

    torch_rnn, rust_rnn = _make_torch_and_alrust_rnn(4, 3, True, False, torch.float64)
    packed = pack_padded_sequence(
        torch.randn(5, 3, 4, dtype=torch.float64), torch.tensor([5, 3, 1])
    )
    h_0 = torch.randn(3, 3, dtype=torch.float64)
    weights: list[torch.Tensor] = list(rust_rnn.parameters())
    y, hn = _native_rnn_tanh(packed.data, packed.batch_sizes, h_0, weights, True, False)
    y_al, hn_al = rust_rnn(packed, h_0.unsqueeze(0))
    torch.testing.assert_close(y_al.data, y, atol=1e-10, rtol=1e-10)
    torch.testing.assert_close(hn_al.squeeze(0), hn, atol=1e-10, rtol=1e-10)


def test_absurd_fanout_raises_value_error() -> None:
    indptr, indices = np.array([0, 2], dtype=np.int64), np.array([0, 0], dtype=np.int64)
    with pytest.raises(ValueError):
        alrust.sample_neighbors(
            indptr, indices, np.array([0], dtype=np.int64), fanout=2**62, replace=True
        )


def test_results_do_not_depend_on_thread_count() -> None:
    _, rnn = _make_torch_and_alrust_rnn(64, 64, True, False, torch.float32)
    big, small = torch.randn(64, 16, 64), torch.randn(2, 1, 64)
    flat = torch.randn(300_000)

    def run() -> list[torch.Tensor]:
        with torch.no_grad():
            return [rnn(big)[0], rnn(small)[0], alrust.mish(flat), alrust.mish(flat[:9])]

    want = run()
    try:
        for n in (1, 2, 3):
            alrust.set_num_threads(n)
            assert alrust.get_num_threads() == n
            for got, ref in zip(run(), want, strict=True):
                torch.testing.assert_close(got, ref, atol=1e-5, rtol=1e-5)
    finally:
        alrust.set_num_threads(0)


@pytest.mark.parametrize("n", [1, 600, 5000, 20_000])
@pytest.mark.parametrize("grad", [True, False])
def test_auto_policy_gives_the_same_results(n: int, grad: bool) -> None:
    alrust.set_activation_policy("auto")
    x = torch.randn(n)
    pairs: list[tuple[Callable[..., torch.Tensor], Callable[..., torch.Tensor]]] = [
        (alrust.silu, F.silu),
        (alrust.gelu, F.gelu),
        (lambda t: alrust.gelu(t, "tanh"), lambda t: F.gelu(t, approximate="tanh")),
        (alrust.mish, F.mish),
    ]
    for ours, ref in pairs:
        a, b = x.clone().requires_grad_(grad), x.clone().requires_grad_(grad)
        y, y_ref = ours(a), ref(b)
        torch.testing.assert_close(y, y_ref, atol=1e-5, rtol=1e-5)
        if grad:
            y.sum().backward()  # type: ignore[no-untyped-call]
            y_ref.sum().backward()  # type: ignore[no-untyped-call]
            torch.testing.assert_close(a.grad, b.grad, atol=1e-5, rtol=1e-5)
    with pytest.raises(ValueError):
        alrust.set_activation_policy("fast")  # type: ignore[arg-type]


def test_lazily_negated_view_is_read_correctly() -> None:
    """`x.conj().imag` stores the un-negated values; reading its memory directly is wrong."""
    z = torch.randn(64, dtype=torch.complex64)
    x = z.conj().resolve_conj().imag if not z.conj().imag.is_neg() else z.conj().imag
    torch.testing.assert_close(alrust.silu(x), F.silu(-z.imag), atol=1e-5, rtol=1e-5)


def test_only_requested_gradients_are_returned() -> None:
    torch_rnn, rust_rnn = _make_torch_and_alrust_rnn(5, 7, True, False, torch.float32)
    x = torch.randn(6, 3, 5)
    for frozen in ["weight_ih_l0", "weight_hh_l0", "bias_ih_l0", "bias_hh_l0"]:
        for m in (torch_rnn, rust_rnn):
            m.zero_grad(set_to_none=True)
            for name, p in m.named_parameters():
                p.requires_grad_(name != frozen)
            m(x)[0].square().sum().backward()
        for (name, p), q in zip(
            rust_rnn.named_parameters(), torch_rnn.parameters(), strict=True
        ):
            if name == frozen:
                assert p.grad is None
            else:
                torch.testing.assert_close(p.grad, q.grad, atol=1e-5, rtol=1e-4)
    for p in rust_rnn.parameters():
        p.requires_grad_(True)
    rust_rnn.zero_grad(set_to_none=True)
    rust_rnn(x)[0].sum().backward()
    b1, b2 = rust_rnn.bias_ih_l0, rust_rnn.bias_hh_l0
    assert b1 is not None and b2 is not None and b1.grad is not None and b2.grad is not None
    assert b1.grad.data_ptr() != b2.grad.data_ptr()


def test_large_rnn_matches_torch() -> None:
    """Big enough to use threads and more than one cache block (hidden size > 256)."""
    torch_rnn, rust_rnn = _make_torch_and_alrust_rnn(96, 300, True, True, torch.float32)
    lens = torch.randint(1, 60, (40,))
    packed = pack_padded_sequence(torch.randn(40, 60, 96), lens, True, enforce_sorted=False)
    for m in (torch_rnn, rust_rnn):
        m(packed)[0].data.square().mean().backward()
    for p, q in zip(rust_rnn.parameters(), torch_rnn.parameters(), strict=True):
        assert p.grad is not None and q.grad is not None
        scale = float(q.grad.abs().max())
        torch.testing.assert_close(p.grad, q.grad, atol=2e-5 * scale, rtol=1e-5)
