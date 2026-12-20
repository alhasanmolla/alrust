# SPDX-License-Identifier: MIT OR Apache-2.0
"""Peak extra memory of one call: alrust vs PyTorch, on the CPU (RSS) and the GPU (VRAM).

Every measurement runs in a fresh process that imports both libraries and builds the inputs first.
"Extra" is the highest resident memory during the calls minus the resident memory just before them,
so it contains outputs, saved tensors and scratch buffers, not the inputs or the libraries.

Run:
    python python/benchmarks/bench_memory.py --update-benchmarks
"""

from __future__ import annotations

import argparse
import ctypes
import json
import statistics
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from _common import REPORTS, Fn, machine, table, update_section
from bench_phase1_gpu import torch_subgraph
from torch.nn.utils.rnn import pack_padded_sequence

import alrust
from alrust import _gpu, router
from alrust.gru import AlRustGRU
from alrust.lstm import AlRustLSTM

RUNS = 3  # processes per measurement; the median is reported


class _Counters(ctypes.Structure):
    _fields_ = [
        ("cb", ctypes.c_uint32),
        ("PageFaultCount", ctypes.c_uint32),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("other", ctypes.c_size_t * 6),
    ]


def rss() -> tuple[int, int]:
    """Current and peak resident memory of this process in bytes."""
    if sys.platform == "win32":
        counters = _Counters(cb=ctypes.sizeof(_Counters))
        kernel = ctypes.windll.kernel32
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        query = kernel.K32GetProcessMemoryInfo
        query.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32]
        if not query(kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
            raise OSError("K32GetProcessMemoryInfo failed")
        return counters.WorkingSetSize, counters.PeakWorkingSetSize
    status = Path("/proc/self/status").read_text(encoding="ascii")
    kib = {line.split(":")[0]: line.split()[1] for line in status.splitlines() if "kB" in line}
    return int(kib["VmRSS"]) * 1024, int(kib["VmHWM"]) * 1024


def peak_rss(fn: Fn, calls: int = 5) -> float:
    """Extra resident MB at the worst moment of ``calls`` calls."""
    before, old_peak = rss()
    seen, done = [before], threading.Event()

    def watch() -> None:
        while not done.is_set():
            seen.append(rss()[0])
            time.sleep(0)

    watcher = threading.Thread(target=watch)
    watcher.start()
    for _ in range(calls):
        fn()
    done.set()
    watcher.join()
    # The system's own peak is exact, but only tells us something if these calls raised it.
    peak = rss()[1]
    return (max(seen + ([peak] if peak > old_peak else [])) - before) / 1e6


def peak_vram(fn: Fn) -> float:
    fn()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()
    fn()
    torch.cuda.synchronize()
    return (torch.cuda.max_memory_allocated() - before) / 1e6


MODELS: dict[str, tuple[Any, Any]] = {
    "RNN": (nn.RNN, alrust.AlRustRNN),
    "LSTM": (nn.LSTM, AlRustLSTM),
    "GRU": (nn.GRU, AlRustGRU),
}


def recurrent(kind: str, ours: bool, ragged: bool, steps: int, h: int, **options: Any) -> Fn:
    """One training step with 64 sequences."""
    batch = 64
    model = MODELS[kind][ours](h, h, **options)
    x = torch.randn(steps, batch, h)
    lengths = torch.linspace(steps // 8, steps, batch).long()
    data = pack_padded_sequence(x, lengths, enforce_sorted=False) if ragged else x
    shape = steps, batch, int(lengths.sum()), h, torch.float32
    if kind != "RNN" and ours and not router.use_rust_gated(*shape):
        raise SystemExit("the router sends this case to PyTorch on this machine")

    # `keep`: memory freed before the calls would be reused by them and not be counted.
    def run_step(keep: torch.Tensor = x) -> None:
        y = model(data)[0]
        (y.data if ragged else y).sum().backward()
        model.zero_grad(set_to_none=True)

    return run_step


def subgraph(ours: bool, device: str) -> Fn:
    gen = torch.Generator().manual_seed(1)
    v = 1_000_000
    indptr = F.pad(torch.randint(0, 61, (v,), generator=gen).cumsum(0), (1, 0))
    indices = torch.randint(0, v, (int(indptr[-1]),), generator=gen)
    seeds = torch.randperm(v, generator=gen)[:1024]
    g = [t.to(device) for t in (indptr, indices, seeds)]
    if ours:
        return lambda: alrust.sample_subgraph(g[0], g[1], g[2], [15, 10, 5])
    return lambda: torch_subgraph(g[0], g[1], g[2], [15, 10, 5])


SAMPLING = "Multi-hop sampling, V=1000k, 1024 seeds, [15, 10, 5]"
CPU_CASES: dict[str, Callable[[bool], Fn]] = {
    "RNN training step, dense B=64 T=64 H=256": partial(
        recurrent, "RNN", ragged=False, steps=64, h=256
    ),
    **{
        f"{kind} training step, 64 sequences, len 16-128, H={h}": partial(
            recurrent, kind, ragged=True, steps=128, h=h
        )
        for kind, h in (("RNN", 256), ("LSTM", 128), ("LSTM", 256), ("GRU", 128), ("GRU", 256))
    },
    **{
        f"{kind} training step, 2 layers, both directions, 64 seq, len 16-128, H=128": partial(
            recurrent, kind, ragged=True, steps=128, h=128, num_layers=2, bidirectional=True
        )
        for kind in ("LSTM", "GRU")
    },
    SAMPLING: partial(subgraph, device="cpu"),
}
GPU_CASES: dict[str, Callable[[bool], Fn]] = {SAMPLING: partial(subgraph, device="cuda")}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--child", nargs=3, metavar=("KIND", "CASE", "OURS"))
    parser.add_argument("--update-benchmarks", action="store_true")
    args = parser.parse_args()
    if args.child:
        kind, case, ours = args.child
        cases, measure = (CPU_CASES, peak_rss) if kind == "RSS" else (GPU_CASES, peak_vram)
        print(measure(cases[case](ours == "1")))
        return

    rows = []
    gpu = torch.cuda.is_available() and _gpu.built()
    for kind, cases in (("RSS", CPU_CASES), ("VRAM", GPU_CASES if gpu else {})):
        for case in cases:
            mb = []
            for ours in ("1", "0"):
                cmd = [sys.executable, __file__, "--child", kind, case, ours]
                runs = [
                    subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
                    for _ in range(RUNS)
                ]
                mb.append(statistics.median(float(r.split()[-1]) for r in runs))
            ratio = f"{mb[0] / mb[1]:.2f}x" if mb[1] else "—"
            rows.append([kind, case, f"{mb[0]:.1f}", f"{mb[1]:.1f}", ratio])
            print(rows[-1], flush=True)
    command = "python python/benchmarks/bench_memory.py --update-benchmarks"
    header = machine(command, f", median of {RUNS} processes")
    columns = ["Memory", "Case", "`alrust` (MB)", "PyTorch (MB)", "alrust / PyTorch"]
    body = f"{header}\n\n{table(columns, rows)}"
    if not gpu:
        body += "\n\nVRAM: `UNVERIFIED`, this run had no GPU."
    REPORTS.mkdir(exist_ok=True)
    payload = {"header": header, "columns": columns, "rows": rows}
    (REPORTS / "memory.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(body)
    if args.update_benchmarks:
        update_section("memory", body)


if __name__ == "__main__":
    main()
