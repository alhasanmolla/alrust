# SPDX-License-Identifier: MIT OR Apache-2.0
"""Raw kernel timings of the B2 backfill optimization round: alrust's kernel against PyTorch's.

    python python/benchmarks/kernels_b2x.py [--ops softmax,tanh,...] [--threads N]

Calls the Rust kernels through ``alrust._raw`` directly (no autograd, no routing) and PyTorch's
matching ATen operations, on float32 inputs of 256 x 256, 4096 x 256, 256 x 4096 and 4096 x 4096,
and prints the median time of each and the ratio PyTorch / alrust (above 1: alrust is faster).
For comparing two versions of the kernels on one machine, not a speed gate: the gate is
``bench_b2x.py``.
"""

from __future__ import annotations

import argparse
import statistics
import time
from collections.abc import Callable

import torch
import torch.nn.functional as F

import alrust
from alrust import _raw

SHAPES = [(256, 256), (4096, 256), (256, 4096), (4096, 4096)]
OPS = [
    "softmax",
    "softmax_bwd",
    "tanh",
    "tanh_bwd",
    "softplus",
    "logsigmoid",
    "layer_norm",
    "layer_norm_bwd",
    "batch_norm",
    "mse",
    "mse_bwd",
    "bce_logits",
    "ce",
    "ce_bwd",
    "dino",
]


def median_us(fn: Callable[[], object], budget_s: float = 0.4) -> float:
    for _ in range(3):
        fn()
    start = time.perf_counter()
    fn()
    once = max(time.perf_counter() - start, 1e-6)
    reps = max(5, min(2000, int(budget_s / once)))
    times = []
    for _ in range(reps):
        start = time.perf_counter()
        fn()
        times.append(time.perf_counter() - start)
    return statistics.median(times) * 1e6


def pair(op: str, rows: int, width: int) -> tuple[Callable[[], object], Callable[[], object]]:
    """(alrust, PyTorch) for one operation and shape."""
    gen = torch.Generator().manual_seed(0)
    x = torch.randn(rows, width, generator=gen)
    y = torch.randn(rows, width, generator=gen)
    g = torch.randn(rows, width, generator=gen)
    bits = (torch.rand(rows, width, generator=gen) > 0.5).float()
    target = torch.randint(0, width, (rows,), generator=gen)
    w = torch.randn(width, generator=gen)
    b = torch.randn(width, generator=gen)
    one = torch.tensor(1.0)
    if op == "softmax":
        return (lambda: _raw.softmax_forward(x, False, 1.0), lambda: torch.softmax(x, -1))
    if op == "softmax_bwd":
        p = torch.softmax(x, -1)
        return (
            lambda: _raw.softmax_backward(p, g, False, 1.0),
            lambda: torch.ops.aten._softmax_backward_data(g, p, -1, torch.float32),
        )
    if op in ("tanh", "softplus", "logsigmoid"):
        p0, p1 = (1.0, 20.0) if op == "softplus" else (0.0, 0.0)
        refs: dict[str, Callable[[torch.Tensor], torch.Tensor]] = {
            "tanh": torch.tanh,
            "softplus": F.softplus,
            "logsigmoid": F.logsigmoid,
        }
        ref = refs[op]
        return (lambda: _raw.unary_forward(op, x, p0, p1), lambda: ref(x))
    if op == "tanh_bwd":
        t = torch.tanh(x)
        return (
            lambda: _raw.unary_backward_from_output("tanh", t, g),
            lambda: torch.ops.aten.tanh_backward(g, t),
        )
    if op == "layer_norm":
        return (
            lambda: _raw.layer_norm_forward(x, w, b, 1e-5),
            lambda: torch.native_layer_norm(x, (width,), w, b, 1e-5),
        )
    if op == "layer_norm_bwd":
        _, m, r = _raw.layer_norm_forward(x, w, None, 1e-5)
        _, m2, r2 = torch.native_layer_norm(x, (width,), w, None, 1e-5)
        return (
            lambda: _raw.layer_norm_backward(x, w, m, r, g, True, True),
            lambda: torch.ops.aten.native_layer_norm_backward(
                g, x, (width,), m2, r2, w, None, [True, True, False]
            ),
        )
    if op == "batch_norm":
        x3 = x.view(rows, width, 1)
        return (
            lambda: _raw.batch_norm_train(x3, w, b, None, None, 1e-5, 0.1),
            lambda: F.batch_norm(x, None, None, w, b, True),
        )
    if op == "mse":
        return (
            lambda: _raw.point_loss_forward("mse", x, y, None, 0, 0, x.numel()),
            lambda: F.mse_loss(x, y),
        )
    if op == "mse_bwd":
        return (
            lambda: _raw.point_loss_backward("mse", x, y, None, 0, 0, 1.0, (True, False, False)),
            lambda: torch.ops.aten.mse_loss_backward(one, x, y, 1),
        )
    if op == "bce_logits":
        return (
            lambda: _raw.point_loss_forward("bce_logits", x, bits, None, 0, 0, x.numel()),
            lambda: F.binary_cross_entropy_with_logits(x, bits),
        )
    if op == "ce":
        return (
            lambda: _raw.class_loss_forward("cross_entropy", x, target, 0, 0, rows),
            lambda: F.cross_entropy(x, target),
        )
    if op == "ce_bwd":
        lsm = torch.log_softmax(x, -1)

        def torch_ce_bwd() -> torch.Tensor:
            gl = torch.ops.aten.nll_loss_backward(one, lsm, target, None, 1, -100, one)
            return torch._log_softmax_backward_data(gl, lsm, -1, torch.float32)

        return (
            lambda: _raw.class_loss_backward("cross_entropy", x, target, 0, 0, 1.0),
            torch_ce_bwd,
        )
    if op == "dino":
        s3 = torch.randn(2, rows, width, generator=gen)
        t3 = torch.randn(2, rows, width, generator=gen)
        c = torch.zeros(width)

        def torch_dino() -> None:
            s = s3.detach().requires_grad_()
            tp = torch.softmax((t3 - c) / 0.04, -1)
            lp = torch.log_softmax(s / 0.1, -1)
            loss = -(tp[0] * lp[1]).sum(-1).mean() - (tp[1] * lp[0]).sum(-1).mean()
            torch.autograd.backward(loss / 2)

        return (lambda: _raw.dino(s3, t3, c, 0.1, 0.04, True), torch_dino)
    raise SystemExit(f"unknown operation {op!r}; choose from {', '.join(OPS)}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ops", default=",".join(OPS))
    ap.add_argument(
        "--threads", type=int, default=0, help="PyTorch and alrust threads (0: default)"
    )
    a = ap.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
        alrust.set_num_threads(a.threads)
    ops = a.ops.split(",")
    print(
        f"alrust {alrust.__version__}, PyTorch {torch.__version__}, "
        f"{torch.get_num_threads()} threads, CPU capability "
        f"{torch.backends.cpu.get_cpu_capability()}"
    )
    print(f"{'operation':16} {'shape':>10} {'alrust us':>11} {'torch us':>11} {'torch/alrust':>13}")
    for rows, width in SHAPES:
        for op in ops:
            ours, theirs = pair(op, rows, width)
            t_ours, t_theirs = median_us(ours), median_us(theirs)
            print(
                f"{op:16} {f'{rows}x{width}':>10} {t_ours:11.1f} {t_theirs:11.1f} "
                f"{t_theirs / t_ours:12.2f}x",
                flush=True,
            )


if __name__ == "__main__":
    main()
