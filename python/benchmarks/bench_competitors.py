# SPDX-License-Identifier: MIT OR Apache-2.0
"""Builds and runs the Candle and Burn comparison in ``competitors/`` and records the result.

Run (needs cargo; the first build downloads and compiles several hundred crates):
    python python/benchmarks/bench_competitors.py --update-benchmarks
"""

from __future__ import annotations

import argparse
import json
import subprocess

from _common import GATE, REPORTS, ROOT, machine, table, update_section


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--update-benchmarks", action="store_true")
    args = parser.parse_args()
    REPORTS.mkdir(exist_ok=True)
    out = REPORTS / "competitors.json"
    manifest = str(ROOT / "competitors" / "Cargo.toml")
    cmd = ["cargo", "run", "--release", "--locked", "--manifest-path", manifest, "--", str(out)]
    subprocess.run(cmd, check=True, cwd=ROOT)

    report = json.loads(out.read_text(encoding="utf-8"))
    rows = [
        [r["op"], r["regime"]]
        + [f"{r[k]:.4f}" for k in ("alrust", "candle", "burn")]
        + [f"{r['speedup']:.2f}x"]
        + ["`VERIFIED-PASS`" if r["speedup"] >= GATE else "`VERIFIED-FAIL/SLOWER`"]
        for r in report["rows"]
    ]
    columns = ["Op", "Regime / Shape", "`alrust-core` (ms)", "Candle (ms)", "Burn (ms)"]
    columns += ["Speedup vs best", "Status"]
    versions = report["versions"]
    command = "python python/benchmarks/bench_competitors.py --update-benchmarks"
    extra = f" (not used here). Candle {versions['candle']}, Burn {versions['burn']}, "
    header = machine(command, f"{extra}{report['threads']} Rayon threads")
    body = f"{header}\n\n{table(columns, rows)}"
    print(body)
    if args.update_benchmarks:
        update_section("competitors", body)


if __name__ == "__main__":
    main()
