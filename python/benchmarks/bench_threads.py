# SPDX-License-Identifier: MIT OR Apache-2.0
"""How alrust's RNN scales with threads, alone and right after a PyTorch op.

Question: a mid-size RNN was slower with 8 threads than with 4 on a Ryzen 7 5800X. Hypothesis:
PyTorch's OpenMP workers, which busy-wait for up to 200 ms after each parallel op, occupied the
cores. ``alrust.set_torch_spin_ms`` shortens that wait; the second table shows what this costs
PyTorch's own work. Each setting runs in its own process.

Run:
    python python/benchmarks/bench_threads.py --update-benchmarks
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from typing import Any

import torch
import torch.nn as nn
from _common import REPORTS, SPIN_S, Fn, machine, set_threads, table, update_section

import alrust

SHAPES = {"B=16 T=32 H=128": (32, 16, 128), "B=64 T=64 H=256": (64, 64, 256)}


def measure(threads: int) -> dict[str, dict[str, float]]:
    """Median ms per call, alone and immediately after a parallel PyTorch op."""
    set_threads(threads)
    out: dict[str, dict[str, float]] = {}
    a = torch.randn(512, 512)
    for name, (t, b, h) in SHAPES.items():
        rnn = alrust.AlRustRNN.from_torch(nn.RNN(h, h))
        x = torch.randn(t, b, h)
        with torch.no_grad():
            time.sleep(SPIN_S)
            alone, mixed = [], []
            for k in range(130):
                t0 = time.perf_counter()
                rnn(x)
                if k >= 30:
                    alone.append(time.perf_counter() - t0)
            for k in range(130):
                a.mm(a)
                t0 = time.perf_counter()
                rnn(x)
                if k >= 30:
                    mixed.append(time.perf_counter() - t0)
        out[name] = {
            "alone": statistics.median(alone) * 1e3,
            "after torch": statistics.median(mixed) * 1e3,
        }
    return out


def torch_only() -> dict[str, float]:
    """Median ms of work that never leaves PyTorch, calls back to back unless noted."""
    small, large = torch.randn(40_000), torch.randn(4_000_000)
    a, x = torch.randn(512, 512), torch.randn(32, 64, 128)
    lstm = nn.LSTM(128, 128)
    net = nn.Sequential(nn.Linear(256, 512), nn.ReLU(), nn.Linear(512, 256))
    batch = torch.randn(256, 256)
    opt = torch.optim.Adam(net.parameters())

    def train() -> None:
        opt.zero_grad()
        net(batch).square().mean().backward()
        opt.step()

    def pause_then_exp() -> None:
        time.sleep(0.003)  # longer than 0 and 1 ms, so the workers are asleep in both

    cases: dict[str, tuple[Fn, Fn | None, int]] = {
        "exp, 40k elements": (lambda: small.exp(), None, 2000),
        "exp, 40k elements, after a 3 ms pause": (lambda: small.exp(), pause_then_exp, 200),
        "exp, 4M elements": (lambda: large.exp(), None, 200),
        "matrix product 512x512": (lambda: a.mm(a), None, 300),
        "nn.LSTM, T=32 B=64 H=128": (lambda: lstm(x), None, 100),
        "MLP training step with Adam": (train, None, 300),
    }
    out = {}
    for name, (fn, before, calls) in cases.items():
        times = []
        for k in range(calls + 30):
            if before:
                before()
            t0 = time.perf_counter()
            fn()
            if k >= 30:
                times.append(time.perf_counter() - t0)
        out[name] = statistics.median(times) * 1e3
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--child", type=int)
    parser.add_argument("--spin", type=int)
    parser.add_argument("--torch-only", action="store_true")
    parser.add_argument("--update-benchmarks", action="store_true")
    args = parser.parse_args()
    if args.child:
        applied = args.spin is None or alrust.set_torch_spin_ms(args.spin)
        result: dict[str, object] = {"applied": applied}
        if args.torch_only:
            set_threads(args.child)
            result["ms"] = torch_only()
        else:
            result["ms"] = measure(args.child)
        print(json.dumps(result))
        return

    cores, logical = torch.get_num_threads(), os.cpu_count() or 1
    counts = sorted({1, 2, 4, max(1, cores * 3 // 4), cores, logical} & set(range(1, logical + 1)))
    applied = True

    def run(*options: str) -> dict[str, Any]:
        nonlocal applied
        cmd = [sys.executable, __file__, *options]
        done = subprocess.run(cmd, capture_output=True, text=True, check=True)
        result = json.loads(done.stdout.strip().splitlines()[-1])
        applied &= result["applied"]
        return result["ms"]  # type: ignore[no-any-return]

    spins: dict[str, list[str]] = {"default": [], "1 ms": ["--spin", "1"], "0 ms": ["--spin", "0"]}
    results: dict[str, dict[int, dict[str, dict[str, float]]]] = {}
    for label, options in spins.items():
        results[label] = {n: run("--child", str(n), *options) for n in counts}
        print(label, results[label], flush=True)
    own = {k: run("--child", str(cores), "--torch-only", *options) for k, options in spins.items()}
    print("PyTorch only", own, flush=True)

    columns = ["Shape", "Threads", "Alone (ms)", "Right after a PyTorch op (ms)"]
    columns += ["Same, spin set to 1 ms (ms)", "Same, spin set to 0 (ms)"]
    rows = []
    for shape in SHAPES:
        for n in counts:
            mixed = [f"{results[k][n][shape]['after torch']:.3f}" for k in spins]
            rows.append([shape, str(n), f"{results['default'][n][shape]['alone']:.3f}", *mixed])
    torch_rows = [
        [name, *(f"{own[k][name]:.4f}" for k in spins)]
        + [f"{own[k][name] / own['default'][name]:.2f}x" for k in ("1 ms", "0 ms")]
        for name in own["default"]
    ]
    torch_columns = ["PyTorch's own work", "Default spin (ms)", "1 ms spin (ms)", "0 spin (ms)"]
    torch_columns += ["1 ms / default", "0 / default"]
    command = "python python/benchmarks/bench_threads.py --update-benchmarks"
    header = machine(command, f", {cores} physical and {logical} logical cores")
    body = f"{header}\n\n{table(columns, rows)}\n\n"
    body += f"The same setting and work that never leaves PyTorch, {cores} threads:\n\n"
    body += table(torch_columns, torch_rows)
    if not applied:
        body += "\n\nThis OpenMP runtime has no spin setting, so the columns only differ by noise."
    print(body)
    REPORTS.mkdir(exist_ok=True)
    payload = {"header": header, "results": results, "torch_only": own, "applied": applied}
    (REPORTS / "threads.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    if args.update_benchmarks:
        update_section("threads", body)


if __name__ == "__main__":
    main()
