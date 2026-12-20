# SPDX-License-Identifier: MIT OR Apache-2.0
"""Build hygiene, FFI safety, device policy, routing, jagged sequences and multi-hop sampling."""

from __future__ import annotations

import threading
import warnings
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from hypothesis import given, settings
from hypothesis import strategies as st
from torch.nn.utils.rnn import pack_sequence, pad_packed_sequence

import alrust
from alrust import _alrust_rs, _build, _device, _gpu, _threads, router


@pytest.fixture(autouse=True)
def _clean_router() -> Iterator[None]:
    yield
    router.reset()
    alrust.set_num_threads(0)
    alrust.set_device_policy("fallback")


# --------------------------------------------------------------------------------- build and FFI


def test_only_one_extension_build_is_importable(tmp_path: Path) -> None:
    folder = Path(_build.__file__).parent
    assert _build.extension_files(folder) == [Path(_alrust_rs.__file__ or "").name]
    for name in ("_alrust_rs.pyd", "_alrust_rs.cp312-win_amd64.pyd"):
        _build.check(tmp_path)
        (tmp_path / name).touch()
    with pytest.raises(ImportError, match="several alrust extension builds"):
        _build.check(tmp_path)


@pytest.mark.parametrize("parallel", [False, True])
def test_a_rust_panic_becomes_an_exception(parallel: bool) -> None:
    with pytest.raises(RuntimeError, match="internal panic"):
        _alrust_rs.panic_for_tests(parallel)
    x = torch.randn(300_000)
    torch.testing.assert_close(alrust.mish(x), F.mish(x), atol=1e-5, rtol=1e-5)


# --------------------------------------------------------------------------------- device policy


def test_fallback_warns_once_per_device_type() -> None:
    _device._WARNED_DEVICES.discard("meta")
    x = torch.empty(4, device="meta")
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        assert alrust.silu(x).device.type == "meta"
        assert alrust.mish(x).device.type == "meta"
    assert len([w for w in seen if "CPU-only" in str(w.message)]) == 1
    alrust.set_device_policy("error")
    with pytest.raises(RuntimeError, match="CPU"):
        alrust.silu(x)


def test_spin_setting_is_safe_everywhere() -> None:
    assert alrust.set_torch_spin_ms(1) in (True, False)
    a = torch.randn(200, 200)
    torch.testing.assert_close(a @ a, a.mm(a))
    alrust.set_torch_spin_ms(200)  # the runtime's default
    with pytest.raises(ValueError):
        alrust.set_torch_spin_ms(-1)


def test_spin_context_restores_the_previous_value() -> None:
    runtime = _threads._openmp_runtime()
    before = None if runtime is None else runtime.kmp_get_blocktime()
    with pytest.raises(KeyError), alrust.torch_spin(3) as changed:
        assert changed is (runtime is not None)
        if runtime is not None:
            assert runtime.kmp_get_blocktime() == 3
        raise KeyError
    if runtime is not None:
        assert runtime.kmp_get_blocktime() == before


def test_spin_context_nests_and_refuses_to_end_on_another_thread() -> None:
    runtime = _threads._openmp_runtime()
    if runtime is None:
        return  # nothing to set or restore with this OpenMP runtime
    before = runtime.kmp_get_blocktime()
    with alrust.torch_spin(5):
        with alrust.torch_spin(0):
            assert runtime.kmp_get_blocktime() == 0
        assert runtime.kmp_get_blocktime() == 5
    assert runtime.kmp_get_blocktime() == before

    block = alrust.torch_spin(5)
    errors: list[BaseException] = []

    def leave() -> None:
        try:
            block.__exit__(None, None, None)
        except RuntimeError as exc:
            errors.append(exc)

    block.__enter__()
    worker = threading.Thread(target=leave)
    worker.start()
    worker.join()
    alrust.set_torch_spin_ms(before)
    assert len(errors) == 1


def test_spin_setting_reaches_only_the_calling_thread() -> None:
    runtime = _threads._openmp_runtime()
    if runtime is None:
        assert not alrust.set_torch_spin_ms(1)  # nothing to set with this OpenMP runtime
        return
    seen: list[int] = []
    with alrust.torch_spin(7):
        worker = threading.Thread(target=lambda: seen.append(runtime.kmp_get_blocktime()))
        worker.start()
        worker.join()
    assert seen != [7]


# ---------------------------------------------------------------------------------------- router


def test_builtin_cutoffs() -> None:
    cases = {
        "silu": {64: False, 4096: False, 16_384: True, 65_536: False, 262_144: False, 2**20: True},
        "gelu_exact": {64: True, 4096: True, 16_384: False, 65_536: False, 2**20: False},
        "gelu_tanh": {64: False, 4096: True, 16_384: True, 16_385: False, 2**18: True},
        "mish": {64: False, 4096: True, 65_536: True, 2**20: True},
    }
    for kind, sizes in cases.items():
        for n, rust in sizes.items():
            assert router.use_rust_activation(kind, n, training=False) is rust, (kind, n)
    for kind in cases:
        assert router.use_rust_activation(kind, 2**20, training=True) is (kind != "gelu_exact")
        assert not router.use_rust_activation(kind, 4096, training=True)


def test_builtin_rnn_rule() -> None:
    assert router.use_rust_rnn(1, 1, 64, training=False)
    assert not router.use_rust_rnn(1, 1, 64, training=True)
    assert not router.use_rust_rnn(1, 64, 64, training=False)
    assert not router.use_rust_rnn(1, 1, 512, training=False)
    assert router.use_rust_rnn(1, 8, 128, training=False)
    assert router.use_rust_rnn(32, 64, 256, training=True)
    assert not router.use_rust_rnn(32, 64, 512, training=True)
    assert not router.use_rust_rnn(2, 64, 64, training=True)


@pytest.mark.parametrize("calibrated", [False, True])
def test_empty_batch_is_routed(calibrated: bool) -> None:
    if calibrated:
        router.calibrate(activations=False, cell_budget_s=0.0)
    y, h_n = alrust.AlRustRNN(4, 8)(torch.randn(3, 0, 4))
    assert y.shape == (3, 0, 8)
    assert h_n.shape == (1, 0, 8)


def test_ranges_end_between_measured_points() -> None:
    sizes = [64, 256, 1024, 4096]
    assert router.to_ranges(sizes, [False] * 4) == []
    assert router.to_ranges(sizes, [True] * 4) == [(0, None)]
    assert router.to_ranges(sizes, [True, False, True, False]) == [(0, 128), (512, 2048)]
    assert router.to_ranges(sizes, [False, True, True, False]) == [(128, 2048)]


def test_calibration_measures_rust_even_where_the_builtin_rule_avoids_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from alrust import nn as alrust_nn

    def fail(*args: Any) -> None:
        raise AssertionError("calibration timed PyTorch instead of the Rust kernel")

    monkeypatch.setattr(alrust_nn, "_native_rnn_tanh", fail)
    table = router.calibrate(activations=False, cell_budget_s=0.0)
    assert any(row[0] == 1 for row in table.rnn)
    assert table.activations == router.BUILTIN


def test_calibrate_save_load_and_thread_change(tmp_path: Path) -> None:
    table = router.calibrate(cell_budget_s=0.0)
    assert router.active() is table
    assert set(table.activations) == set(router.BUILTIN)
    assert len(table.rnn) == 2 * 5 * 3 * 4
    path = tmp_path / "router.json"
    router.save(path)
    router.reset()
    assert router.active() is None
    router.load(path)
    assert router.active() == table

    threads = torch.get_num_threads()
    torch.set_num_threads(threads + 1)
    try:
        assert router.active() is None  # measured for other thread counts
    finally:
        torch.set_num_threads(threads)
    path.write_text(path.read_text().replace(torch.__version__, "0.0"))
    with pytest.raises(ValueError, match="was measured for"):
        router.load(path)


@pytest.mark.parametrize("rust_wins", [True, False])
@pytest.mark.parametrize("grad", [True, False])
def test_routing_never_changes_results(rust_wins: bool, grad: bool) -> None:
    ref = nn.RNN(5, 7, batch_first=True)
    ours = alrust.AlRustRNN.from_torch(ref)
    x = torch.randn(3, 6, 5, requires_grad=grad)
    speed = 2.0 if rust_wins else 0.5
    router._table = router.Table(
        router._fingerprint(),
        torch.get_num_threads(),
        alrust.get_num_threads(),
        router.GATE,
        {k: ([(0, None)], [(0, None)]) if rust_wins else ([], []) for k in router.BUILTIN},
        [(32, 8, 128, t, speed) for t in (True, False)],
    )
    assert router.use_rust_rnn(6, 3, 7, grad) is rust_wins
    with torch.set_grad_enabled(grad):
        for hx in (None, torch.randn(1, 3, 7)):
            y, h_n = ours(x, hx)
            y_ref, h_n_ref = ref(x, hx)
            torch.testing.assert_close(y, y_ref, atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(h_n, h_n_ref, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(alrust.mish(x), F.mish(x), atol=1e-5, rtol=1e-5)


# ------------------------------------------------------------------------------ jagged sequences


@given(
    lengths=st.lists(st.integers(1, 9), min_size=1, max_size=8),
    grad=st.booleans(),
    with_hx=st.booleans(),
    double=st.booleans(),
)
@settings(max_examples=40, deadline=None)
def test_jagged_matches_torch_packing(
    lengths: list[int], grad: bool, with_hx: bool, double: bool
) -> None:
    dtype, tol = (torch.float64, 1e-10) if double else (torch.float32, 1e-5)
    ref = nn.RNN(4, 6, dtype=dtype)
    ours = alrust.AlRustRNN.from_torch(ref)
    seqs = [torch.randn(n, 4, dtype=dtype) for n in lengths]
    values = torch.cat(seqs).requires_grad_(grad)
    hx = torch.randn(1, len(lengths), 6, dtype=dtype) if with_hx else None
    with torch.set_grad_enabled(grad):
        y, h_n = ours.forward_jagged(values, torch.tensor(lengths), hx)
        packed = pack_sequence(list(torch.split(values, lengths)), enforce_sorted=False)
        out, h_n_ref = ref(packed, hx)
        padded, _ = pad_packed_sequence(out)
        y_ref = torch.cat([padded[:n, s] for s, n in enumerate(lengths)])
        torch.testing.assert_close(y, y_ref, atol=tol, rtol=tol)
        torch.testing.assert_close(h_n, h_n_ref, atol=tol, rtol=tol)
        if grad:
            params = [values, *ours.parameters()]
            got = torch.autograd.grad((y.sin().sum() + h_n.square().sum()), params)
            loss_ref = y_ref.sin().sum() + h_n_ref.square().sum()
            want = torch.autograd.grad(loss_ref, [values, *ref.parameters()])
            for g, w in zip(got, want, strict=True):
                torch.testing.assert_close(g, w, atol=20 * tol, rtol=20 * tol)


def test_jagged_rejects_bad_lengths() -> None:
    rnn = alrust.AlRustRNN(4, 3)
    values = torch.randn(6, 4)
    for grad in (True, False):
        with torch.set_grad_enabled(grad):
            for lengths in ([3, 2], [], [6, 0], [7, -1]):
                with pytest.raises(ValueError):
                    rnn.forward_jagged(values, torch.tensor(lengths, dtype=torch.int64))
            with pytest.raises(ValueError):
                rnn.forward_jagged(torch.randn(6, 5), torch.tensor([6]))


# ---------------------------------------------------------------------------- multi-hop sampling


def _random_graph(num_nodes: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    rng = np.random.default_rng(seed)
    degrees = rng.integers(0, 12, size=num_nodes)
    indptr = np.concatenate([[0], np.cumsum(degrees)]).astype(np.int64)
    indices = rng.integers(0, num_nodes, size=int(indptr[-1]), dtype=np.int64)
    return torch.from_numpy(indptr), torch.from_numpy(indices)


def _assert_same(a: alrust.Subgraph, b: alrust.Subgraph) -> None:
    for name in ("nodes", "row", "col", "eids"):
        assert torch.equal(getattr(a, name).cpu(), getattr(b, name).cpu()), name
    assert (a.nodes_per_hop, a.edges_per_hop) == (b.nodes_per_hop, b.edges_per_hop)


@given(
    num_nodes=st.integers(1, 60),
    n_seeds=st.integers(0, 10),
    fanouts=st.lists(st.integers(0, 15), max_size=4),
    replace=st.booleans(),
    rng_seed=st.integers(0, 2**64 - 1),
)
@settings(max_examples=80, deadline=None)
def test_gpu_relabelling_logic_matches_the_rust_version(
    num_nodes: int, n_seeds: int, fanouts: list[int], replace: bool, rng_seed: int
) -> None:
    """Runs the GPU code path on CPU tensors, with the CPU sampler in place of the CUDA kernel."""
    indptr, indices = _random_graph(num_nodes, rng_seed % 1000)
    seeds = torch.randperm(num_nodes)[:n_seeds]
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(_gpu, "sample_neighbors", alrust.sample_neighbors)
        gpu = _gpu.sample_subgraph(indptr, indices, seeds, fanouts, replace, rng_seed)
    cpu = alrust.sample_subgraph(indptr, indices, seeds, fanouts, replace, rng_seed)
    _assert_same(alrust.Subgraph(*gpu), cpu)


def test_subgraph_input_errors() -> None:
    indptr, indices = _random_graph(30, 0)
    one = torch.tensor([1])
    with pytest.raises(ValueError, match="distinct"):
        alrust.sample_subgraph(indptr, indices, torch.tensor([1, 1]), [2])
    with pytest.raises(IndexError):
        alrust.sample_subgraph(indptr, indices, torch.tensor([30]), [2])
    with pytest.raises(ValueError):
        alrust.sample_subgraph(indptr, indices, one, [-1])
    with pytest.raises(ValueError):
        alrust.sample_subgraph(indptr, indices, one, [1], rng_seed=-1)
    with pytest.raises(TypeError):
        alrust.sample_subgraph(indptr.int(), indices, one, [1])
    with pytest.raises(IndexError):
        alrust.sample_subgraph(torch.tensor([0, 1]), torch.tensor([5]), torch.tensor([0]), [1])


class _ForeignArray:
    """An array of some other library that only speaks DLPack."""

    def __init__(self, data: torch.Tensor) -> None:
        self._data = data

    def __dlpack__(self, **kwargs: Any) -> Any:
        return self._data.__dlpack__(**kwargs)

    def __dlpack_device__(self) -> Any:
        return self._data.__dlpack_device__()


def test_dlpack_arrays_are_accepted() -> None:
    indptr, indices = _random_graph(50, 3)
    seeds = torch.arange(50)
    foreign: list[Any] = [_ForeignArray(t) for t in (indptr, indices, seeds)]
    got = alrust.sample_neighbors(foreign[0], foreign[1], foreign[2], 4, rng_seed=5)
    want = alrust.sample_neighbors(indptr, indices, seeds, 4, rng_seed=5)
    for g, w in zip(got, want, strict=True):
        assert torch.equal(torch.as_tensor(g), w)
    _assert_same(
        alrust.sample_subgraph(foreign[0], foreign[1], foreign[2], [4, 4]),
        alrust.sample_subgraph(indptr, indices, seeds, [4, 4]),
    )


@pytest.mark.gpu
@pytest.mark.skipif(
    not (torch.cuda.is_available() and _gpu.built()),
    reason="needs CUDA and a build with --features gpu",
)
@pytest.mark.parametrize("replace", [False, True])
def test_gpu_subgraph_is_identical_to_cpu(replace: bool) -> None:
    for seed in range(8):
        indptr, indices = _random_graph(5000, seed)
        seeds = torch.randperm(5000)[:300]
        dev = [t.cuda() for t in (indptr, indices, seeds)]
        got = alrust.sample_subgraph(dev[0], dev[1], dev[2], [10, 5, 3], replace, seed)
        assert got.nodes.is_cuda
        want = alrust.sample_subgraph(indptr, indices, seeds, [10, 5, 3], replace, seed)
        _assert_same(got, want)
    with pytest.raises(IndexError):
        alrust.sample_subgraph(dev[0], dev[1], torch.tensor([-1]).cuda(), [2])
    with pytest.raises(ValueError, match="distinct"):
        alrust.sample_subgraph(dev[0], dev[1], torch.tensor([3, 3]).cuda(), [2])


# -------------------------------------------------------------------------------------- edge cases


@pytest.mark.parametrize("lengths", [[1], [3, 1], [2, 4, 2]])
def test_gradcheck_jagged_rnn(lengths: list[int]) -> None:
    """Includes one sequence of one step (T=1, B=1)."""
    rnn = alrust.AlRustRNN(3, 2).double()
    values = torch.randn(sum(lengths), 3, dtype=torch.float64, requires_grad=True)
    hx = torch.randn(1, len(lengths), 2, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(
        lambda v, h, *_: rnn.forward_jagged(v, torch.tensor(lengths), h),
        (values, hx, *rnn.parameters()),
    )


@pytest.mark.parametrize("grad", [False, True])
def test_strided_inputs_match_contiguous_ones(grad: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(router, "use_rust_rnn", lambda *_: True)
    rnn = alrust.AlRustRNN(4, 5)
    base = torch.randn(12, 6, 8)
    strided = base[::2, :, ::2].requires_grad_(grad)
    flipped = base.transpose(0, 1)[:, ::3, 4:]
    for x in (strided, flipped):
        assert not x.is_contiguous()
        for a, b in zip(rnn(x), rnn(x.contiguous()), strict=True):
            assert torch.equal(a, b)
    indptr, indices = _random_graph(40, 2)
    wide = [torch.stack([t, -t], dim=1)[:, 0] for t in (indptr, indices, torch.arange(40))]
    _assert_same(
        alrust.sample_subgraph(wide[0], wide[1], wide[2], [3, 2]),
        alrust.sample_subgraph(indptr, indices, torch.arange(40), [3, 2]),
    )


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
def test_non_finite_rnn_inputs_behave_like_torch(
    bad: float, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(router, "use_rust_rnn", lambda *_: True)
    ref = nn.RNN(6, 20)
    ours = alrust.AlRustRNN.from_torch(ref)
    x = torch.randn(9, 5, 6)
    x[3, 2, 1] = bad
    with torch.no_grad():
        torch.testing.assert_close(ours(x)[0], ref(x)[0], equal_nan=True, atol=1e-5, rtol=1e-5)


def test_sampling_does_not_depend_on_the_thread_count() -> None:
    indptr, indices = _random_graph(20_000, 1)
    seeds = torch.arange(0, 20_000, 2)
    results = []
    for threads in (1, 2, 3):
        alrust.set_num_threads(threads)
        results.append(
            (
                alrust.sample_neighbors(indptr, indices, seeds, 5, rng_seed=9),
                alrust.sample_subgraph(indptr, indices, seeds, [5, 3], rng_seed=9),
            )
        )
    for hop, sub in results[1:]:
        assert all(torch.equal(a, b) for a, b in zip(hop, results[0][0], strict=True))
        _assert_same(sub, results[0][1])


def test_mixed_dtypes_are_rejected() -> None:
    rnn = alrust.AlRustRNN(4, 5)
    with pytest.raises((TypeError, ValueError)):
        rnn(torch.randn(3, 2, 4, dtype=torch.float64))
    with pytest.raises((TypeError, ValueError)):
        rnn.forward_jagged(torch.randn(3, 4, dtype=torch.float64), torch.tensor([3]))
