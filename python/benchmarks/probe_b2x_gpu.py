# SPDX-License-Identifier: MIT OR Apache-2.0
"""B2 backfill on the GPU: is there room for a CUDA kernel of alrust's own? Run on the RTX 3060.

    python python/benchmarks/probe_b2x_gpu.py [--no-compile] [--ops A,B] [--update-benchmarks]

For every item of ``probe_b2_backfill.py`` (same inputs, moved to CUDA) the probe times PyTorch's
operation with CUDA events (eager, and ``torch.compile`` of it where that works) and compares it
with a floor that no CUDA kernel launched from Python can beat:

* launch: one tiny kernel launch from Python (``x.add_(1)`` on one value), with autograd's
  extra launch for training;
* memory: the bytes of the item's traffic (the probe's ``Traffic``) at the bandwidth of
  ``dst.copy_(src)`` on this GPU, plus, for InfoNCE, VICReg and Barlow Twins, the time of the
  matrix products in cuBLAS, which no fused kernel avoids.

``headroom = best PyTorch / floor``. The build rule is the CPU one (DECISIONS.md, "B2 backfill,
build rule"): a CUDA kernel is written for an item whose headroom is at least 1.30 on two shapes
of one mode; below 1.15 everywhere is ``DELEGATE`` by proof. Writes ``reports/b2x_gpu.json`` and,
with ``--update-benchmarks``, the ``b2x-gpu-headroom`` section of BENCHMARKS.md.
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from typing import Any

import probe_b2_backfill as probe
import torch
from _common import REPORTS, machine, table, update_section


def cuda_ms(fn: Any, reps: int = 50) -> float:
    """Median milliseconds of ``fn`` with CUDA events, after warm-up."""
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(reps):
        a = torch.cuda.Event(enable_timing=True)  # type: ignore[no-untyped-call]
        b = torch.cuda.Event(enable_timing=True)  # type: ignore[no-untyped-call]
        a.record()
        fn()
        b.record()
        b.synchronize()
        times.append(float(a.elapsed_time(b)))
    times.sort()
    return times[len(times) // 2]


def runner(fn: Any, args: tuple[Any, ...], training: bool) -> Any:
    if not training:

        def infer() -> None:
            with torch.no_grad():
                fn(*args)

        return infer
    leaves = [a.detach().requires_grad_() if a.is_floating_point() else a for a in args]

    def train() -> None:
        out = fn(*leaves)
        torch.autograd.backward(out, None if out.dim() == 0 else torch.ones_like(out))

    return train


def floors() -> dict[str, float]:
    one = torch.ones(1, device="cuda")
    leaf = one.clone().requires_grad_()

    def train() -> None:
        torch.autograd.backward(leaf * 2, torch.ones(1, device="cuda"))

    big = torch.empty(1 << 26, device="cuda")
    dst = torch.empty_like(big)
    ms = cuda_ms(lambda: dst.copy_(big))
    return {
        "inference": cuda_ms(lambda: one.add_(1)),
        "training": cuda_ms(train),
        "ns_per_value": ms * 1e6 / (2 * big.numel()),  # one read and one write per value
    }


def probe_one(
    name: str, r: int, w: int, compile_ok: bool, fl: dict[str, float]
) -> list[dict[str, Any]]:
    make, fn, traffic, gemm = probe.OPS[name]
    torch.manual_seed(0)
    args = tuple(a.cuda() for a in make(r, w))
    first = next(a for a in args if a.is_floating_point())
    n = first.numel()
    f_out, f_in, b_out, b_in = traffic
    mem_f = (f_out + f_in) * n * fl["ns_per_value"] * 1e-6
    mem_b = (b_out + b_in) * n * fl["ns_per_value"] * 1e-6
    g_f = g_b = 0.0
    if gemm is not None:
        fwd, bwd = gemm(*args)
        g_f = sum(cuda_ms(f) for f in fwd)
        g_b = sum(cuda_ms(f) for f in bwd)
    compiled = None
    if compile_ok:
        try:
            torch.compiler.reset()
            compiled = torch.compile(fn)
            compiled(*args)
        except Exception:
            compiled = None
    out = []
    for training in (False, True):
        mode = "training" if training else "inference"
        best = cuda_ms(runner(fn, args, training))
        eager = best
        comp = None
        if compiled is not None:
            comp = cuda_ms(runner(compiled, args, training))
            best = min(best, comp)
        work = mem_f + g_f + ((mem_b + g_b) if training else 0.0)
        floor = max(fl[mode], work)
        out.append(
            {
                "op": name,
                "rows": r,
                "width": w,
                "mode": mode,
                "eager_ms": eager,
                "compile_ms": comp,
                "floor_ms": floor,
                "headroom": best / floor,
            }
        )
        print(
            f"  {name:20} {r:5}x{w:<5} {mode:9} best {best:.4f} floor {floor:.4f} "
            f"headroom {best / floor:.2f}",
            flush=True,
        )
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--ops", default=",".join(probe.OPS))
    ap.add_argument("--update-benchmarks", action="store_true")
    a = ap.parse_args()
    if not torch.cuda.is_available():
        sys.exit("CUDA is not available: run this on the RTX 3060 with a CUDA build of PyTorch")
    warnings.filterwarnings("ignore")
    REPORTS.mkdir(exist_ok=True)
    fl = floors()
    print(
        f"launch: inference {fl['inference']:.4f} ms, training {fl['training']:.4f} ms; "
        f"memory {fl['ns_per_value']:.4f} ns per value moved"
    )
    rows: list[dict[str, Any]] = []
    for name in a.ops.split(","):
        for r in probe.ROWS:
            for w in probe.WIDTHS:
                rows += probe_one(name, r, w, not a.no_compile, fl)
    body = []
    for name in dict.fromkeys(r["op"] for r in rows):
        mine = [r for r in rows if r["op"] == name]
        cells = [name]
        for mode in ("inference", "training"):
            h = sorted(r["headroom"] for r in mine if r["mode"] == mode)
            cells.append(
                f"{h[0]:.2f} to {h[-1]:.2f} "
                f"({sum(x >= probe.BUILD for x in h)} of {len(h)} at 1.30+)"
            )
        cells.append(probe.verdict(mine))
        body.append(cells)
    command = "python python/benchmarks/probe_b2x_gpu.py " + " ".join(sys.argv[1:])
    extra = f", {torch.cuda.get_device_name()}, CUDA {torch.version.cuda}"
    text = "\n".join(
        [
            "Information. " + machine(command, extra),
            "",
            "Headroom = best PyTorch CUDA time (eager or `torch.compile`, CUDA events) / floor "
            "(launch cost, or memory traffic at copy bandwidth plus cuBLAS products).",
            "",
            table(["Item", "Inference headroom", "Training headroom", "Verdict"], body),
        ]
    )
    (REPORTS / "b2x_gpu.json").write_text(
        json.dumps({"floors": fl, "rows": rows}), encoding="utf-8"
    )
    print(text)
    if a.update_benchmarks:
        update_section("b2x-gpu-headroom", text)


if __name__ == "__main__":
    main()
