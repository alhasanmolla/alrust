# SPDX-License-Identifier: MIT OR Apache-2.0
"""Write ``python/alrust/_b2x_routes.py``, the B2 backfill routing table, from a gate run.

    python python/benchmarks/b2x_routes.py [reports/b2x_gate.json]

The rule is DECISIONS.md, "B2 backfill, routing". For every row of the gate this script runs the
item once at the row's shape, as the gate did, and records the arguments that the modules pass to
``router.use_rust_b2`` (operation, rows, width, training). Those arguments are what the router sees
in use, and they are not always the gate's rows x width: element-wise operations pass
``(1, numel)``, BatchNorm passes ``(channels, numel / channels)``, and so on. A router point
is open to Rust only if every gate row that maps to it is ``HERO`` or ``ADOPT``;
``CANDIDATE_LOW_MARGIN``, ``DELEGATE`` and ``INCOMPLETE`` close it. Nothing is drawn beyond the
measured values. The table is written in ``ruff format`` style, so the check can compare it.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import bench_b2x as gate
import probe_b2_backfill as probe
import torch

from alrust import router

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "python" / "alrust" / "_b2x_routes.py"
PASS = ("HERO", "ADOPT")


def router_calls(name: str, rows: int, width: int, train: bool) -> set[tuple[str, int, int]]:
    """The ``(kind, rows, width)`` that the item asks the router for at this gate shape."""
    seen: set[tuple[str, int, int]] = set()
    inner = router.use_rust_b2

    def spy(kind: str, rows: int, width: int, dtype: torch.dtype, training: bool) -> bool:
        if training == train:
            seen.add((kind, int(rows), int(width)))
        return True

    router.use_rust_b2 = spy
    try:
        torch.manual_seed(0)
        args = probe.OPS[name][0](rows, width)
        gate.call(gate.OPS[name], args, train)()
    finally:
        router.use_rust_b2 = inner
    return seen


def main() -> None:
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "reports" / "b2x_gate.json"
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    if not data.get("full") or data.get("capability") != "AVX2":
        raise SystemExit(f"{path} is not a full gate run on AVX2")
    torch.set_num_threads(1)
    # (kind, training) -> {(rows, width): [tiers of the gate rows that map there]}
    points: dict[tuple[str, bool], dict[tuple[int, int], list[str]]] = defaultdict(
        lambda: defaultdict(list)
    )
    sources: dict[tuple[str, bool, int, int], list[str]] = defaultdict(list)
    unrouted: list[str] = []
    for row in data["rows"]:
        training = row["mode"] == "training"
        calls = router_calls(row["op"], row["rows"], row["width"], training)
        if not calls:
            # the module chose PyTorch before asking the router (for example a loss whose target
            # needs a gradient that the kernel does not give): the row timed PyTorch both ways
            unrouted.append(f"{row['op']} {row['rows']}x{row['width']} {row['mode']}")
            continue
        for kind, r, w in calls:
            points[(kind, training)][(r, w)].append(row["tier"])
            sources[(kind, training, r, w)].append(f"{row['op']} {row['rows']}x{row['width']}")
    lines = [
        "# SPDX-License-Identifier: MIT OR Apache-2.0",
        '"""B2 backfill routing table; do not edit.',
        "",
        "Written by ``python/benchmarks/b2x_routes.py`` from",
        f"{path.name}, a full gate run on {data['capability']}. For each operation",
        "and mode (training or not): the router rows and widths that the gate",
        "measured, and the points open to Rust (every gate row that maps there is",
        "HERO or ADOPT). Rule: DECISIONS.md, B2 backfill, routing.",
        '"""',
        "",
        "Entry = tuple[tuple[int, ...], tuple[int, ...], frozenset[tuple[int, int]]]",
        "",
        "TABLE: dict[tuple[str, bool], Entry] = {",
    ]
    opened = closed = 0
    for (kind, training), grid in sorted(points.items()):
        rs = tuple(sorted({r for r, _ in grid}))
        ws = tuple(sorted({w for _, w in grid}))
        open_ = sorted(p for p, tiers in grid.items() if all(t in PASS for t in tiers))
        opened += len(open_)
        closed += len(grid) - len(open_)
        lines.append(f'    ("{kind}", {training}): (')
        lines.append(f"        {rs},")
        lines.append(f"        {ws},")
        if open_:
            lines.append("        frozenset(")
            lines.append("            {")
            lines += [f"                {pt}," for pt in open_]
            lines.append("            }")
            lines.append("        ),")
        else:
            lines.append("        frozenset(),")
        lines.append("    ),")
    lines += ["}", ""]
    OUT.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    print(f"wrote {OUT}: {len(points)} operation-modes, {opened} open points, {closed} closed")
    print(f"{len(unrouted)} gate rows never reach the router (PyTorch both ways):")
    for name in unrouted:
        print(f"  {name}")
    shared = {k: v for k, v in sources.items() if len(v) > 1}
    for (kind, training, r, w), names in sorted(shared.items()):
        print(f"  shared point {kind} training={training} {r}x{w}: {', '.join(names)}")


if __name__ == "__main__":
    main()
