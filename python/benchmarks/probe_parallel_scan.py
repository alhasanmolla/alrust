# SPDX-License-Identifier: MIT OR Apache-2.0
"""Information only: is the log-space parallel scan a faster PyTorch baseline than the loop?

    python python/benchmarks/probe_parallel_scan.py

The recurrence is ``h_t = a_t * h_{t-1} + b_t`` with ``0 < a < 1``. The parallel form of Feng et
al. (2024, "Were RNNs all we needed?") computes it with ``cumsum`` and ``logcumsumexp`` in log
space, splitting ``b`` into its positive and negative parts. If it were faster than the step loop,
the B1 gate would have to use it as the baseline. RESEARCH_LOG.md, R6, records the result.
"""

from __future__ import annotations

import torch
from _common import machine, time_all

from alrust import router, scan


def parallel(
    a: torch.Tensor, b: torch.Tensor, h0: torch.Tensor, steps: int, batch: int
) -> torch.Tensor:
    """All states ``(steps * batch, width)`` of the recurrence, by the log-space scan."""
    width = a.shape[1]
    log_a = torch.log(a.reshape(steps, batch * width))
    star = torch.cumsum(torch.cat([log_a.new_zeros(1, batch * width), log_a]), 0)
    values = torch.cat([h0.reshape(1, -1), b.reshape(steps, batch * width)])
    out = torch.zeros_like(star)
    for sign in (1.0, -1.0):
        log_v = torch.log(torch.relu(sign * values).clamp_min(1e-30))
        out = out + sign * torch.exp(star + torch.logcumsumexp(log_v - star, 0))
    return out[1:].reshape(steps * batch, width)


def row(steps: int, batch: int, hidden: int) -> str:
    """One table row: the error of the parallel scan and the three timings."""
    a = torch.rand(steps * batch, hidden) * 0.98 + 0.01
    b = torch.randn(steps * batch, hidden)
    h0 = torch.randn(batch, hidden)
    shape = (steps, batch)
    reference = scan.linear_scan_torch(a, b, h0, shape)[0]
    error = (parallel(a, b, h0, steps, batch) - reference).abs().max().item()
    original = router.use_rust_scan
    router.use_rust_scan = lambda *_args, **_kw: True  # type: ignore[assignment]
    try:
        ms = time_all(
            {
                "loop": lambda: scan.linear_scan_torch(a, b, h0, shape),
                "parallel": lambda: parallel(a, b, h0, steps, batch),
                "rust": lambda: scan.linear_scan(a, b, h0, shape),
            }
        )
    finally:
        router.use_rust_scan = original  # type: ignore[assignment]
    loop, par, rust = ms["loop"], ms["parallel"], ms["rust"]
    return (
        f"| {steps} | {batch} | {hidden} | {error:.1e} | {loop:.3f} | {par:.3f}"
        f" | {par / loop:.1f}x | {rust:.3f} |"
    )


def main() -> None:
    torch.manual_seed(0)
    print(machine("python python/benchmarks/probe_parallel_scan.py"))
    print("| T | B | H | max error | loop (ms) | parallel (ms) | parallel / loop | Rust (ms) |")
    print("| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |")
    for steps, batch, hidden in ((16, 8, 64), (128, 8, 256), (512, 64, 256)):
        print(row(steps, batch, hidden))


if __name__ == "__main__":
    main()
