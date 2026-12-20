# SPDX-License-Identifier: MIT OR Apache-2.0
"""Speed gate for AlRustLSTM and AlRustGRU with several layers, both directions and dropout.

Run:
    python python/benchmarks/bench_stacked.py --update-benchmarks

The gate, fixed on 2026-12-20 before the first run on the reference machine: the same rule as in
``bench_gated.py``. Every row must be at least 1.3x faster than PyTorch's packed route, through the
shipped router. One miss and it is not passed. The padded route is measured for information.

Dropout is 0.2 and acts in training only.
"""

from __future__ import annotations

import argparse
import json
import warnings
from typing import Any

import torch
from _common import REPORTS, machine, set_threads, table, update_section
from bench_gated import COLUMNS, KINDS, cells, measure, spread, verdict

CONFIGS: dict[str, dict[str, Any]] = {
    "1 layer, both directions": {"bidirectional": True},
    "2 layers": {"num_layers": 2},
    "2 layers, both directions": {"num_layers": 2, "bidirectional": True},
    "3 layers, dropout": {"num_layers": 3, "dropout": 0.2},
    "2 layers, both directions, dropout": {
        "num_layers": 2,
        "bidirectional": True,
        "dropout": 0.2,
    },
}
# (name, lengths, {configuration: hidden sizes}). None of these lengths was used before.
TARGETS: list[tuple[str, torch.Tensor, dict[str, tuple[int, ...]]]] = [
    (
        "28 seq, len 52-56",
        spread(28, 52, 56, 21),
        {"2 layers, both directions": (32, 64, 128, 256), "2 layers": (128, 256)},
    ),
    (
        "18 seq, len 16-17",
        spread(18, 16, 17, 22),
        {"1 layer, both directions": (32, 128, 256), "2 layers, both directions": (64, 256)},
    ),
    (
        "44 seq, len 20-85",
        spread(44, 20, 85, 23),
        {
            "1 layer, both directions": (64, 256),
            "3 layers, dropout": (128, 256),
            "2 layers, both directions, dropout": (32, 128, 256),
        },
    ),
    (
        "72 seq, len 3-95, mostly short",
        spread(72, 3, 95, 24, 2.0),
        {"2 layers, both directions": (64, 256), "2 layers": (32, 128)},
    ),
    (
        "100 seq, len 34-78",
        spread(100, 34, 78, 25),
        {"2 layers": (64, 256), "1 layer, both directions": (128,)},
    ),
]
COMPILE = COLUMNS.index("padded + `torch.compile` (ms)")


def without_compile(cells: list[str]) -> list[str]:
    return cells[:COMPILE] + cells[COMPILE + 1 :]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--update-benchmarks", action="store_true")
    args = parser.parse_args()
    warnings.filterwarnings("ignore", category=UserWarning)
    REPORTS.mkdir(exist_ok=True)
    cores = torch.get_num_threads()
    set_threads(cores)
    torch.manual_seed(0)

    command = "python python/benchmarks/bench_stacked.py --update-benchmarks"
    results = {}
    for kind in KINDS:
        rows = []
        for name, lengths, configs in TARGETS:
            for config, sizes in configs.items():
                for h in sizes:
                    label = f"{config}: {name}"
                    rows += measure(kind, label, lengths, h, h, compiled=False, **CONFIGS[config])
        lines = verdict(rows)
        header = machine(command, f", {cores} threads each, median ms per call")
        body = table(without_compile(COLUMNS), [without_compile(cells(r)) for r in rows])
        print(kind, "\n".join(lines), flush=True)
        results[kind] = {"header": header, "rows": rows, "passed": lines[0].startswith("`GATE P")}
        if args.update_benchmarks:
            update_section(f"{kind.lower()}-stacked", "\n".join([header, "", body, "", *lines]))
    (REPORTS / "stacked.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
