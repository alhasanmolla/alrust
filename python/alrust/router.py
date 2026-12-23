# SPDX-License-Identifier: MIT OR Apache-2.0
"""Adaptive routing between the Rust kernels and PyTorch.

Policy: Rust runs where it was measured at least :data:`GATE` times faster than PyTorch, PyTorch
everywhere else. Without calibration the built-in table applies; its activation cutoffs were
measured on a Ryzen 7 5800X (BENCHMARKS.md). :func:`calibrate` measures this machine instead, with
the current thread counts. A calibrated table is used only while those thread counts stay the same.

    import alrust
    alrust.router.calibrate()            # about 15 seconds
    alrust.router.save("router.json")    # reuse later with alrust.router.load("router.json")

Both libraries are timed alternately, the way they are used in a real program, so the cost of
PyTorch's worker threads still spinning when a Rust kernel starts is part of the measurement.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import statistics
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch

from . import _alrust_rs, _b2_routes, _b2x_routes

GATE = 1.3

# [low, high) element counts; high = None means unbounded.
Ranges = list[tuple[int, int | None]]

# Inference and training cutoffs from a Ryzen 7 5800X with PyTorch 2.14. PyTorch runs GELU on
# several threads above 16,384 elements.
BUILTIN: dict[str, tuple[Ranges, Ranges]] = {
    "silu": ([(8192, 32_768), (524_288, None)], [(524_288, 2_097_152)]),
    "gelu_exact": ([(0, 8192)], []),
    "gelu_tanh": ([(2048, 16_385), (131_072, None)], [(8192, 16_385), (131_072, None)]),
    "mish": ([(512, None)], [(8192, None)]),
}

# 64 ... 4,194,304, and one size just past PyTorch's GELU threading threshold.
_SIZES = sorted([4**k for k in range(3, 12)] + [20_480])
_STEPS, _BATCHES, _HIDDEN = (1, 2, 4, 8, 32), (1, 8, 64), (32, 128, 256, 512)


@dataclass
class Table:
    """Measured routing decisions for one machine and one pair of thread counts."""

    fingerprint: dict[str, str]
    torch_threads: int
    alrust_threads: int
    gate: float
    activations: dict[str, tuple[Ranges, Ranges]] = field(default_factory=dict)
    # (steps, batch, hidden, training) -> speedup of Rust over PyTorch for dense RNN batches
    rnn: list[tuple[int, int, int, bool, float]] = field(default_factory=list)


_table: Table | None = None
_calibrating = False  # dense RNNs always use Rust while they are being measured


def _fingerprint() -> dict[str, str]:
    return {
        "alrust": _alrust_rs.version(),
        "torch": torch.__version__,
        "machine": f"{platform.system()} {platform.machine()} {platform.processor()}",
    }


def calibrated() -> bool:
    """True after :func:`calibrate` or :func:`load`."""
    return _table is not None


def active() -> Table | None:
    """The calibrated table in use, or ``None`` for the built-in rules."""
    if (
        _table is not None
        and torch.get_num_threads() == _table.torch_threads
        and _alrust_rs.get_num_threads() == _table.alrust_threads
    ):
        return _table
    return None


def reset() -> None:
    """Go back to the built-in rules."""
    global _table
    _table = None


def save(path: str | Path) -> None:
    """Write the calibrated table to ``path`` as JSON."""
    if _table is None:
        raise RuntimeError("nothing to save: call alrust.router.calibrate() first")
    Path(path).write_text(json.dumps(asdict(_table), indent=2), encoding="utf-8")


def load(path: str | Path) -> None:
    """Use a table written by :func:`save` on this machine with the same library versions."""
    global _table
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data["fingerprint"] != _fingerprint():
        raise ValueError(f"{path} was measured for {data['fingerprint']}, not {_fingerprint()}")

    def ranges(raw: list[list[int | None]]) -> Ranges:
        return [(int(low or 0), None if high is None else int(high)) for low, high in raw]

    data["activations"] = {k: (ranges(a), ranges(b)) for k, (a, b) in data["activations"].items()}
    data["rnn"] = [(int(t), int(b), int(h), bool(g), float(s)) for t, b, h, g, s in data["rnn"]]
    _table = Table(**data)


def use_rust_activation(kind: str, n: int, training: bool) -> bool:
    """True if activation ``kind`` on ``n`` elements should run in Rust."""
    table = active() if _table is not None else None
    rules = BUILTIN if table is None else table.activations
    return any(low <= n and (high is None or n < high) for low, high in rules[kind][training])


def use_rust_rnn(steps: int, batch: int, hidden: int, training: bool) -> bool:
    """True if a dense tanh RNN batch should run in Rust.

    Built-in rule, from the Ryzen 7 5800X: at 32 steps, hidden sizes up to 256 passed and most cases
    with 512 did not; single steps passed only for inference with little work. Limits lie halfway
    (in log scale) between passing and failing measurements.
    """
    if _calibrating or batch == 0:
        return True
    table = active() if _table is not None else None
    if table is None or not table.rnn:
        small = batch * hidden * hidden <= 2**17
        return hidden <= 362 and (steps >= 6 or (small and not training))

    def distance(row: tuple[int, int, int, bool, float]) -> float:
        pairs = zip(row[:3], (steps, batch, hidden), strict=True)
        return sum(math.log(a / b) ** 2 for a, b in pairs)

    nearest = min((r for r in table.rnn if r[3] == training), key=distance)
    return nearest[4] >= table.gate


def use_rust_gated(steps: int, batch: int, tokens: int, hidden: int, dtype: torch.dtype) -> bool:
    """True if an LSTM or GRU batch with ``tokens`` real time steps should run in Rust.

    Only a ``PackedSequence`` whose lengths differ: PyTorch then works step by step. If all lengths
    are equal, its LSTM runs the fast dense kernel, like for a plain tensor. Also required:
    ``float32``, at least 16 steps and 16 sequences, and ``hidden`` from 32 to 256. Only on CPUs
    where PyTorch uses AVX2; AVX-512 was not measured. Gate and results are in BENCHMARKS.md.
    """
    return (
        tokens < steps * batch
        and steps >= 16
        and batch >= 16
        and 32 <= hidden <= 256
        and dtype is torch.float32
        and torch.backends.cpu.get_cpu_capability() == "AVX2"
    )


def use_rust_dense_lstm(steps: int, batch: int, hidden: int, dtype: torch.dtype) -> bool:
    """True if an LSTM call without gradients on ``batch`` sequences of equal length should run in
    Rust: ``float32``, at most 4 sequences, ``hidden`` from 64 to 256, on CPUs where PyTorch uses
    AVX2. With more sequences PyTorch's dense kernel is about as fast, and above 256 the weights of
    one thread no longer fit into a 512 KB cache. Gate in BENCHMARKS.md.
    """
    return (
        steps >= 1
        and 1 <= batch <= 4
        and 64 <= hidden <= 256
        and dtype is torch.float32
        and torch.backends.cpu.get_cpu_capability() == "AVX2"
    )


# CPU capabilities (``torch.backends.cpu.get_cpu_capability()``) on which the element-wise
# recurrences of ``alrust.scan`` passed their speed gate: the tiered B1 gate on a Ryzen 7 5800X,
# 2026-12-22 (BENCHMARKS.md, "B1"). Elsewhere they run their PyTorch version.
SCAN_CAPABILITIES: frozenset[str] = frozenset({"AVX2"})
SCAN_KINDS = (
    "linear_scan",
    "complex_scan",
    "mingru",
    "minlstm",
    "qrnn",
    "rglru",
    "indrnn",
    "sru",
)
# The kinds the gate measured through their layers. ``linear_scan`` on its own was not gated.
SCAN_GATED = frozenset(SCAN_KINDS) - {"linear_scan"}
# Measured range (DECISIONS.md, "Batch B1, routing"): hidden size up to 256, up to 64 sequences.
SCAN_MAX_HIDDEN = 256
SCAN_MAX_BATCH = 64
# Dense input with fewer steps was not compared with ``torch.compile`` (not available on the
# reference machine), so it stays in PyTorch. 256 lies halfway, in log scale, between 128
# (not compared) and 512 (passed).
SCAN_DENSE_MIN_STEPS = 256


def use_rust_scan(
    kind: str,
    tokens: int,
    width: int,
    dtype: torch.dtype,
    steps: tuple[int, int] | torch.Tensor | None = None,
    training: bool | None = None,
) -> bool:
    """True if an element-wise recurrence of ``alrust.scan`` should run in Rust.

    ``kind`` is one of :data:`SCAN_KINDS`; ``steps`` is ``(T, B)`` for dense input or the batch
    sizes of packed input; ``training`` says whether gradients are needed. Rule written after the
    tiered gate and before it shipped (DECISIONS.md, "Batch B1, routing"): ``float32`` on CPUs in
    :data:`SCAN_CAPABILITIES`, a gated kind, hidden size at most 256, at most 64 sequences; dense
    input needs at least 256 steps; MinLSTM keeps short, narrow, packed inference in PyTorch.
    Without ``steps`` the shape is unknown and the answer is no.
    """
    if kind not in SCAN_KINDS:
        raise ValueError(f"unknown recurrence {kind!r}")
    if _calibrating:
        return True
    del tokens
    if (
        dtype is not torch.float32
        or torch.backends.cpu.get_cpu_capability() not in SCAN_CAPABILITIES
        or kind not in SCAN_GATED
        or steps is None
    ):
        return False
    hidden = width // 2 if kind == "complex_scan" else width  # (real, imaginary) pairs
    if isinstance(steps, tuple):
        dense, time, batch = True, steps[0], steps[1]
    else:
        dense, time, batch = False, int(steps.numel()), int(steps[0]) if steps.numel() else 0
    if hidden > SCAN_MAX_HIDDEN or batch > SCAN_MAX_BATCH:
        return False
    if dense and time < SCAN_DENSE_MIN_STEPS:
        return False
    # One gate row, MinLSTM packed T=16 B=8 H=64 inference, was not a significant win on p95. Its
    # region ends halfway (log scale) to the passing neighbours T=128, B=64 and H=256.
    return not (
        kind == "minlstm"
        and not dense
        and not training
        and time < 45
        and batch < 23
        and hidden < 128
    )


# Batch B2 (gated linear units, sparsemax, RMSNorm): the CPU on which its gate ran (Ryzen 7 5800X,
# AVX2), and a shape table per operation from that gate (DECISIONS.md, "Batch B2, routing").
# "geglu_tanh" and "rms_norm_plain" (no weight) were not gated, so they are in no table.
B2_CAPABILITIES: frozenset[str] = frozenset({"AVX2"})
B2_KINDS = (
    "glu",
    "swiglu",
    "geglu",
    "geglu_tanh",
    "reglu",
    "sparsemax",
    "rms_norm",
    "rms_norm_plain",
)
# B2 backfill (the rest of section 2.13): the CPU on which its gate ran (Ryzen 7 5800X, AVX2), and a
# shape table per operation from that gate (DECISIONS.md, "B2 backfill, routing").
B2X_CAPABILITIES: frozenset[str] = frozenset({"AVX2"})
B2X_KINDS = (
    "relu",
    "leaky_relu",
    "elu",
    "selu",
    "celu",
    "hardswish",
    "hardsigmoid",
    "softplus",
    "softsign",
    "tanh",
    "sigmoid",
    "logsigmoid",
    "prelu",
    "softmax",
    "log_softmax",
    "gumbel_softmax",
    "layer_norm",
    "group_norm",
    "batch_norm",
    "lrn",
    "weight_norm",
    "spectral_norm",
    "dropout",
    "scale_rows",
    "mse",
    "l1",
    "smooth_l1",
    "huber",
    "bce",
    "bce_logits",
    "quantile",
    "kl",
    "poisson_nll",
    "gaussian_nll",
    "margin_ranking",
    "hinge_embedding",
    "sigmoid_focal",
    "cross_entropy",
    "nll",
    "focal",
    "multi_margin",
    "cosine_embedding",
    "triplet",
    "ctc",
    "tversky",
    "vicreg",
    "barlow",
    "dino",
)


def use_rust_b2(kind: str, rows: int, width: int, dtype: torch.dtype, training: bool) -> bool:
    """True if a B2 operation should run in Rust: ``float32`` on a CPU in
    :data:`B2_CAPABILITIES` (or :data:`B2X_CAPABILITIES`), at a shape its gate opened.

    ``width`` is the output width (half the input width for the gated linear units).
    """
    if kind in B2_KINDS:
        if _calibrating:
            return True
        if (
            dtype is not torch.float32
            or torch.backends.cpu.get_cpu_capability() not in B2_CAPABILITIES
        ):
            return False
        return b2_open(kind, rows, width, training)
    if kind not in B2X_KINDS:
        raise ValueError(f"unknown operation {kind!r}")
    if _calibrating:
        return True
    if (
        dtype is not torch.float32
        or torch.backends.cpu.get_cpu_capability() not in B2X_CAPABILITIES
    ):
        return False
    return b2x_open(kind, rows, width, training)


def _measured_cell(value: int, measured: tuple[int, ...]) -> int | None:
    """The measured value whose cell holds ``value``: cells end halfway (log scale) between
    measured values, as in :func:`to_ranges`; outside the measured range, ``None``."""
    if not measured or value < measured[0] or value > measured[-1]:
        return None
    for here, above in zip(measured, measured[1:], strict=False):
        if value < math.sqrt(here * above):
            return here
    return measured[-1]


def b2x_open(kind: str, rows: int, width: int, training: bool) -> bool:
    """Whether the B2 backfill gate opened this operation, mode and shape to Rust (the router's
    own ``rows`` and ``width``, as the modules pass them)."""
    return _open(_b2x_routes.TABLE, kind, rows, width, training)


def b2_open(kind: str, rows: int, width: int, training: bool) -> bool:
    """Whether the B2 gate opened this operation, mode and shape to Rust."""
    return _open(_b2_routes.TABLE, kind, rows, width, training)


_Entry = tuple[tuple[int, ...], tuple[int, ...], frozenset[tuple[int, int]]]


def _open(
    table: dict[tuple[str, bool], _Entry], kind: str, rows: int, width: int, training: bool
) -> bool:
    entry = table.get((kind, training))
    if entry is None:
        return False
    measured_rows, measured_widths, open_points = entry
    r = _measured_cell(rows, measured_rows)
    w = _measured_cell(width, measured_widths)
    return r is not None and w is not None and (r, w) in open_points


def _speedup(ours: Callable[[], object], ref: Callable[[], object], budget_s: float) -> float:
    """PyTorch time / Rust time, from alternating single calls (medians)."""
    for _ in range(3):
        ours()
        ref()
    times: tuple[list[float], list[float]] = ([], [])
    deadline = time.perf_counter() + budget_s
    while len(times[0]) < 5 or time.perf_counter() < deadline:
        for fn, out in zip((ours, ref), times, strict=True):
            t0 = time.perf_counter()
            fn()
            out.append(time.perf_counter() - t0)
    return statistics.median(times[1]) / statistics.median(times[0])


def to_ranges(sizes: list[int], passed: list[bool]) -> Ranges:
    """Merge passing grid points into ranges that end halfway (in log scale) to failing ones."""
    out: Ranges = []
    for i, ok in enumerate(passed):
        if not ok:
            continue
        low = 0 if i == 0 else round(math.sqrt(sizes[i - 1] * sizes[i]))
        high = None if i == len(sizes) - 1 else round(math.sqrt(sizes[i] * sizes[i + 1]))
        if out and out[-1][1] == low:
            out[-1] = (out[-1][0], high)
        else:
            out.append((low, high))
    return out


def calibrate(*, activations: bool = True, rnn: bool = True, cell_budget_s: float = 0.03) -> Table:
    """Measure this machine and route by the result until :func:`reset`."""
    global _table, _calibrating
    _table, _calibrating = None, True
    try:
        _table = _measure(activations, rnn, cell_budget_s)
    finally:
        _calibrating = False
    return _table


def cache_path() -> Path:
    """Where :func:`calibrate_cached` keeps the table for this machine, these library versions and
    the current thread counts. ``ALRUST_CACHE_DIR`` overrides the folder."""
    folder = os.environ.get("ALRUST_CACHE_DIR")
    if not folder:
        if platform.system() == "Windows":
            folder = os.path.join(os.environ.get("LOCALAPPDATA", os.path.expanduser("~")), "alrust")
        else:
            base = os.environ.get("XDG_CACHE_HOME") or os.path.join(
                os.path.expanduser("~"), ".cache"
            )
            folder = os.path.join(base, "alrust")
    key = json.dumps(
        [_fingerprint(), torch.get_num_threads(), _alrust_rs.get_num_threads()], sort_keys=True
    )
    return Path(folder) / f"router-{hashlib.sha256(key.encode()).hexdigest()[:16]}.json"


def calibrate_cached(path: str | Path | None = None, *, cell_budget_s: float = 0.03) -> Table:
    """Use this machine's stored table, or :func:`calibrate` once and store the result.

    The file name depends on the machine, the alrust and PyTorch versions and the thread counts, so
    a change of any of them measures again. A damaged file is measured again too.
    """
    file = Path(path) if path is not None else cache_path()
    if file.is_file():
        try:
            load(file)
            table = active()
            if table is not None:
                return table
        except (ValueError, KeyError, TypeError, OSError):
            pass  # measured for something else, or damaged: measure again
    table = calibrate(cell_budget_s=cell_budget_s)
    file.parent.mkdir(parents=True, exist_ok=True)
    save(file)
    return table


def _measure(activations: bool, rnn: bool, cell_budget_s: float) -> Table:
    import torch.nn.functional as F

    from . import nn

    table = Table(
        fingerprint=_fingerprint(),
        torch_threads=torch.get_num_threads(),
        alrust_threads=_alrust_rs.get_num_threads(),
        gate=GATE,
    )
    refs: dict[str, Callable[[torch.Tensor], torch.Tensor]] = {
        "silu": F.silu,
        "gelu_exact": F.gelu,
        "gelu_tanh": lambda t: F.gelu(t, approximate="tanh"),
        "mish": F.mish,
    }

    def run(fn: Callable[[torch.Tensor], torch.Tensor], x: torch.Tensor) -> Callable[[], object]:
        if not x.requires_grad:
            return lambda: fn(x)
        g = torch.ones_like(x)
        return lambda: torch.autograd.grad(fn(x), x, g)

    if activations:
        for kind, ref in refs.items():
            by_mode: list[Ranges] = []
            for training in (False, True):
                passed = []
                for n in _SIZES:
                    x = torch.randn(n, requires_grad=training)
                    ours = run(lambda t, k=kind: nn.rust_activation(t, k), x)  # type: ignore[misc]
                    passed.append(_speedup(ours, run(ref, x), cell_budget_s) >= GATE)
                by_mode.append(to_ranges(_SIZES, passed))
            table.activations[kind] = (by_mode[0], by_mode[1])
    else:
        table.activations = dict(BUILTIN)

    if rnn:
        for hidden in _HIDDEN:
            theirs = torch.nn.RNN(hidden, hidden)
            ours_rnn = nn.AlRustRNN.from_torch(theirs)
            for steps in _STEPS:
                for batch in _BATCHES:
                    for training in (False, True):
                        x = torch.randn(steps, batch, hidden)

                        def step(
                            m: torch.nn.Module, x: torch.Tensor = x, training: bool = training
                        ) -> None:
                            with torch.set_grad_enabled(training):
                                y = m(x)[0]
                                if training:
                                    y.sum().backward()

                        ratio = _speedup(
                            lambda m=ours_rnn: step(m),  # type: ignore[misc]
                            lambda m=theirs: step(m),  # type: ignore[misc]
                            cell_budget_s,
                        )
                        table.rnn.append((steps, batch, hidden, training, round(ratio, 3)))
    return table
