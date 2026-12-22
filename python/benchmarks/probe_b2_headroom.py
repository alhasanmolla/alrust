# SPDX-License-Identifier: MIT OR Apache-2.0
"""Batch B2: can a Rust kernel beat PyTorch at all? Information for the build decisions.

    python python/benchmarks/probe_b2_headroom.py [--no-compile] [--quick]

For each operation of section 2.13 that B2 examines, the probe times the best PyTorch version
(eager, and ``torch.compile`` of it where that works) and compares it with a floor that no
kernel called from Python can beat:

* memory: every output allocated and written once (timed as ``torch.empty(n).fill_()``, which
  pays the same page faults as a new result tensor) plus every input read once (half of a
  ``dst.copy_(x)`` into an existing tensor, per value);
* overhead: one Rust call through alrust's Python layer (``alrust.nn.rust_activation`` on one
  value), with autograd for training.

``headroom = best PyTorch / floor``. Below 1.15 no Rust kernel can reach the ``ADOPT`` tier of
the tiered gate (DECISIONS.md); above it a kernel might, and only the gate can say. Results go to
``reports/b2_headroom.json`` and, with ``--update-benchmarks``, to BENCHMARKS.md.
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from collections.abc import Callable
from typing import Any

import torch
import torch.nn.functional as F
from _common import REPORTS, machine, set_threads, table, time_all, try_compile, update_section

import alrust.nn as ann

ROWS = (1, 16, 256, 4096)
WIDTHS = (256, 1024, 4096)
CLASSES = (16, 128, 1024)  # Sparsemax, softmax and cross-entropy over classes
ADOPT = 1.15


def sparsemax_torch(z: torch.Tensor) -> torch.Tensor:
    """Sparsemax over the last dimension (Martins and Astudillo, 2016), sort-based."""
    s, _ = torch.sort(z, dim=-1, descending=True)
    k = torch.arange(1, z.shape[-1] + 1, device=z.device, dtype=z.dtype)
    cum = s.cumsum(-1)
    support = (1 + k * s) > cum
    k_z = support.sum(-1, keepdim=True)
    tau = (cum.gather(-1, k_z - 1) - 1) / k_z.to(z.dtype)
    return torch.clamp(z - tau, min=0)


def _glu(act: Callable[[torch.Tensor], torch.Tensor]) -> Callable[[torch.Tensor], torch.Tensor]:
    def fn(x: torch.Tensor) -> torch.Tensor:
        a, b = x.chunk(2, -1)
        return act(a) * b

    return fn


# Values written and read, as multiples of x's size: (forward out, forward in, backward out,
# backward in). Backward writes dx and reads the output gradient and what forward saved.
Traffic = tuple[float, float, float, float]
GATED: Traffic = (0.5, 1.0, 1.0, 1.5)
ROWWISE: Traffic = (1.0, 1.0, 1.0, 2.0)
LOSS: Traffic = (0.0, 1.0, 1.0, 1.0)
# name: (make input from rows and width, operation, traffic)
Op = tuple[Callable[[int, int], Any], Callable[..., torch.Tensor], Traffic]


def _norm_input(rows: int, width: int) -> tuple[torch.Tensor, ...]:
    return (torch.randn(rows, width), torch.randn(width), torch.randn(width))


OPS: dict[str, Op] = {
    "GLU": (lambda r, w: (torch.randn(r, 2 * w),), lambda x: F.glu(x, -1), GATED),
    "SwiGLU": (lambda r, w: (torch.randn(r, 2 * w),), _glu(F.silu), GATED),
    "GeGLU": (lambda r, w: (torch.randn(r, 2 * w),), _glu(F.gelu), GATED),
    "ReGLU": (lambda r, w: (torch.randn(r, 2 * w),), _glu(F.relu), GATED),
    "RMSNorm": (_norm_input, lambda x, g, _b: F.rms_norm(x, (x.shape[-1],), g), ROWWISE),
    "LayerNorm": (_norm_input, lambda x, g, b: F.layer_norm(x, (x.shape[-1],), g, b), ROWWISE),
    "GroupNorm": (
        lambda r, w: (torch.randn(r, w, 16), torch.randn(w), torch.randn(w)),
        lambda x, g, b: F.group_norm(x, 32, g, b),
        ROWWISE,
    ),
    "Softmax": (lambda r, c: (torch.randn(r, c),), lambda x: F.softmax(x, -1), ROWWISE),
    "LogSoftmax": (lambda r, c: (torch.randn(r, c),), lambda x: F.log_softmax(x, -1), ROWWISE),
    "CrossEntropy": (
        lambda r, c: (torch.randn(r, c), torch.randint(0, c, (r,))),
        lambda x, t: F.cross_entropy(x, t),
        LOSS,
    ),
    "Sparsemax": (lambda r, c: (torch.randn(r, c),), sparsemax_torch, ROWWISE),
}
CLASS_OPS = {"Softmax", "LogSoftmax", "CrossEntropy", "Sparsemax"}


def runner(fn: Callable[..., torch.Tensor], args: tuple[Any, ...], training: bool) -> Any:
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


def overheads() -> dict[str, float]:
    """One Rust call through alrust on one value: inference, and with autograd."""
    one = torch.randn(1)
    leaf = one.clone().requires_grad_()

    def infer() -> None:
        with torch.no_grad():
            ann.rust_activation(one, "silu")

    def train() -> None:
        torch.autograd.backward(ann.rust_activation(leaf, "silu"), torch.ones(1))

    ms = time_all({"inference": infer, "training": train})
    return {"inference": ms["inference"], "training": ms["training"]}


def memory_floor(x: torch.Tensor, traffic: Traffic) -> tuple[float, float]:
    """Estimated lower bounds of the forward and backward memory time in ms, from ``traffic``.

    An estimate, not a proof: on the development server it was off by up to about 30 %, in both
    directions (a few rows show headroom below 1.0, which a true floor would not allow).
    """
    n = x.numel()
    tiny, dst, dst_tiny = torch.randn(1), torch.empty_like(x), torch.empty(1)
    t = time_all({"copy": lambda: dst.copy_(x), "copy1": lambda: dst_tiny.copy_(tiny)})
    per_read = max(t["copy"] - t["copy1"], 0.0) / n / 2  # one copy reads and writes each value

    def new(k: float) -> float:
        m = round(k * n)
        if m == 0:
            return 0.0
        t = time_all(
            {"new": lambda: torch.empty(m).fill_(0.5), "new1": lambda: torch.empty(1).fill_(0.5)}
        )
        return max(t["new"] - t["new1"], 0.0)

    fwd_out, fwd_in, bwd_out, bwd_in = traffic
    return new(fwd_out) + fwd_in * n * per_read, new(bwd_out) + bwd_in * n * per_read


def probe(
    name: str, rows: int, width: int, compile_ok: bool, ovh: dict[str, float]
) -> list[dict[str, Any]]:
    make, fn, traffic = OPS[name]
    torch.manual_seed(0)
    args = make(rows, width)
    fwd_mem, bwd_mem = memory_floor(args[0], traffic)
    compiled = try_compile(fn, *args)[0] if compile_ok else None
    out = []
    for training in (False, True):
        mode = "training" if training else "inference"
        fns = {"eager": runner(fn, args, training)}
        if compiled is not None:
            fns["compile"] = runner(compiled, args, training)
        ms = time_all(fns)
        best = min(ms.values())
        floor = max(ovh[mode], fwd_mem + (bwd_mem if training else 0.0))
        out.append(
            {
                "op": name,
                "rows": rows,
                "width": width,
                "mode": mode,
                "eager_ms": ms["eager"],
                "compile_ms": ms.get("compile"),
                "floor_ms": floor,
                "headroom": best / floor,
            }
        )
        r = out[-1]
        print(
            f"  {name:12} rows={rows:5} width={width:5} {mode:9} best {best:.4f} ms "
            f"floor {floor:.4f} ms headroom {r['headroom']:.2f}",
            flush=True,
        )
    return out


def report(rows: list[dict[str, Any]], header: str) -> str:
    body = []
    for name in dict.fromkeys(r["op"] for r in rows):
        for mode in ("inference", "training"):
            mine = [r for r in rows if r["op"] == name and r["mode"] == mode]
            h = sorted(r["headroom"] for r in mine)
            room = [r for r in mine if r["headroom"] >= ADOPT]
            shapes = ", ".join(f"{r['rows']}x{r['width']}" for r in room) or "none"
            body.append(
                [name, mode, f"{h[0]:.2f} to {h[-1]:.2f}", f"{len(room)} of {len(mine)}", shapes]
            )
    return "\n".join(
        [
            header,
            "",
            "Headroom = best PyTorch time (eager or `torch.compile`) / an estimated floor (memory "
            "traffic or alrust's call cost; not arithmetic). Well below 1.15, a kernel is unlikely "
            "to reach `ADOPT`.",
            "",
            table(
                ["Operation", "Mode", "Headroom", "Shapes at 1.15 or more", "Which (rows x width)"],
                body,
            ),
        ]
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-compile", action="store_true")
    parser.add_argument("--quick", action="store_true", help="two shapes per operation")
    parser.add_argument("--ops", default=",".join(OPS))
    parser.add_argument("--update-benchmarks", action="store_true")
    args = parser.parse_args()
    warnings.filterwarnings("ignore", category=UserWarning)
    REPORTS.mkdir(exist_ok=True)
    set_threads(torch.get_num_threads())
    ovh = overheads()
    print(f"alrust call: inference {ovh['inference']:.4f} ms, training {ovh['training']:.4f} ms")
    rows: list[dict[str, Any]] = []
    for name in args.ops.split(","):
        widths = CLASSES if name in CLASS_OPS else WIDTHS
        shapes = [(r, w) for r in ROWS for w in widths]
        if args.quick:
            shapes = [shapes[0], shapes[-1]]
        for r, w in shapes:
            rows += probe(name, r, w, not args.no_compile, ovh)
    compiled = sum(r["compile_ms"] is not None for r in rows)
    command = "python python/benchmarks/probe_b2_headroom.py " + " ".join(sys.argv[1:])
    extra = (
        f", {torch.get_num_threads()} threads, CPU capability "
        f"{torch.backends.cpu.get_cpu_capability()}, "
        f"torch.compile in {compiled} of {len(rows)} rows"
    )
    text = report(rows, "Information. " + machine(command, extra))
    (REPORTS / "b2_headroom.json").write_text(
        json.dumps({"overhead_ms": ovh, "rows": rows}), encoding="utf-8"
    )
    print(text)
    if args.update_benchmarks:
        update_section("b2-headroom", text)


if __name__ == "__main__":
    main()
