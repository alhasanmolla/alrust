# SPDX-License-Identifier: MIT OR Apache-2.0
"""Timing and reporting shared by the benchmark scripts."""

from __future__ import annotations

import ctypes
import datetime
import os
import platform
import statistics
import sys
import tempfile
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[2]
REPORTS = ROOT / "reports"
GATE = 1.30
Fn = Callable[[], object]

# PyTorch's OpenMP workers busy-wait up to 200 ms after a parallel op (Intel/LLVM runtimes).
SPIN_S = 0.21


def _use_cache_dir_without_spaces() -> None:
    """Work around torch.compile on Windows for user names with a space.

    PyTorch puts generated C++ in ``<temp>/torchinductor_<user name>`` and passes that path to the
    compiler unquoted, so the command breaks at the space.
    """
    # sys.platform, not os.name: mypy understands it and then checks this code for Windows only.
    if sys.platform != "win32" or "TORCHINDUCTOR_CACHE_DIR" in os.environ:
        return
    folder = Path(tempfile.gettempdir()) / "alrust_torch_compile"
    folder.mkdir(exist_ok=True)
    path = str(folder)
    if " " in path:
        buffer = ctypes.create_unicode_buffer(1024)
        if ctypes.windll.kernel32.GetShortPathNameW(path, buffer, len(buffer)):
            path = buffer.value
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = path


_use_cache_dir_without_spaces()

def time_all(fns: dict[str, Fn], budget_s: float = 0.4, blocks: int = 3) -> dict[str, float]:
    """Median milliseconds per call for each contender.

    The first contender is ours. Contenders run in blocks, repeated ``blocks`` times so that drift
    hits all of them. Before each of our blocks we wait until PyTorch's workers have gone to sleep;
    ``bench_threads.py`` measures the opposite situation.
    """
    inner: dict[str, int] = {}
    for name, fn in fns.items():
        for _ in range(5):
            fn()
        t0 = time.perf_counter()
        fn()
        once = max(time.perf_counter() - t0, 1e-7)
        inner[name] = max(1, int(budget_s / (3 * blocks) / once))
    samples: dict[str, list[float]] = {name: [] for name in fns}
    ours = next(iter(fns))
    for _ in range(blocks):
        for name, fn in fns.items():
            if name == ours:
                time.sleep(SPIN_S)
            fn()
            for _ in range(3):
                t0 = time.perf_counter()
                for _ in range(inner[name]):
                    fn()
                samples[name].append((time.perf_counter() - t0) * 1e3 / inner[name])
    return {name: statistics.median(vals) for name, vals in samples.items()}


_compile_error_saved = False


def try_compile(fn: Callable[..., Any], *args: Any) -> tuple[Callable[..., Any] | None, str]:
    """Compile and run once. Returns ``(callable, "")`` or ``(None, "eager only")``."""
    global _compile_error_saved
    try:
        torch.compiler.reset()
        compiled = torch.compile(fn)
        compiled(*args)
        return compiled, ""
    except Exception as exc:
        if not _compile_error_saved:
            _compile_error_saved = True
            REPORTS.mkdir(exist_ok=True)
            path = REPORTS / "torch_compile_error.txt"
            path.write_text(f"{type(exc).__name__}: {exc}", encoding="utf-8")
            print(f"    torch.compile unavailable, full error in {path}")
        return None, "eager only"


def set_threads(n: int) -> None:
    import alrust

    alrust.set_num_threads(n)
    torch.set_num_threads(n)


def machine(command: str, extra: str = "") -> str:
    when = datetime.datetime.now().astimezone().strftime("%Y-%m-%d %H:%M")
    cpu = platform.processor() or platform.machine()
    return (
        f"**VERIFIED (local)** {when}, `{command}`. {platform.platform()}, {cpu}, "
        f"Python {platform.python_version()}, PyTorch {torch.__version__}{extra}."
    )


def table(columns: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    lines = ["| " + " | ".join(columns) + " |", "| " + " | ".join(":---" for _ in columns) + " |"]
    return "\n".join(lines + ["| " + " | ".join(r) + " |" for r in rows])


def update_section(section: str, body: str) -> None:
    """Replace the text between the markers of ``section`` in BENCHMARKS.md."""
    path = ROOT / "BENCHMARKS.md"
    begin, end = f"<!-- {section}:begin -->", f"<!-- {section}:end -->"
    text = path.read_text(encoding="utf-8")
    if text.count(begin) != 1 or text.count(end) != 1:
        raise SystemExit(f"{path} must contain {begin} and {end} exactly once")
    before, rest = text.split(begin)
    after = rest.split(end)[1]
    path.write_text(f"{before}{begin}\n{body}\n{end}{after}", encoding="utf-8", newline="\n")
    print(f"updated {path} ({section})")
