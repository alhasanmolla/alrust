# SPDX-License-Identifier: MIT OR Apache-2.0
"""Count instructions and simulated L2 misses of the LSTM and GRU kernels with Callgrind (Linux).

    python scripts/profile_kernels.py --out paper/data/callgrind.json

Callgrind runs the program on a simulated CPU, so the counts hardly change between runs or
machines. They are not times. The last simulated cache is set to 512 KB, 8-way: the L2 cache of one
Zen 3 core. One thread, AVX2.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
L2_BYTES = 524288
SIZES = (64, 96, 128, 160, 176, 192, 224, 256)
CALLS, STEPS, BATCH = 4, 64, 4  # STEPS and BATCH as in examples/profile.rs


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--out", type=Path, default=ROOT / "paper/data/callgrind.json")
    out = parser.parse_args().out
    subprocess.run(
        ["cargo", "build", "--release", "-p", "alrust-core", "--example", "profile"],
        cwd=ROOT,
        check=True,
    )
    version = subprocess.run(
        ["valgrind", "--version"], capture_output=True, text=True, check=True
    ).stdout.strip()
    rows = []
    for kernel, gates in (("lstm", 4), ("gru", 3)):
        for hidden in SIZES:
            with tempfile.TemporaryDirectory() as tmp:
                command = [
                    "valgrind",
                    "--tool=callgrind",
                    "--cache-sim=yes",
                    f"--LL={L2_BYTES},8,64",
                ]
                command += [
                    f"--callgrind-out-file={tmp}/out",
                    str(ROOT / "target/release/examples/profile"),
                ]
                subprocess.run(
                    [*command, kernel, str(hidden), str(CALLS)], check=True, capture_output=True
                )
                text = Path(tmp, "out").read_text()
            events = re.search(r"^events: (.*)$", text, re.M)
            totals = re.search(r"^(?:summary|totals): (.*)$", text, re.M)
            assert events and totals
            count = dict(zip(events[1].split(), map(int, totals[1].split()), strict=False))
            rows.append(
                {
                    "kernel": kernel,
                    "hidden": hidden,
                    "weight_bytes": gates * hidden * hidden * 4,
                    "instructions": count["Ir"],
                    "l2_read_misses": count["DLmr"],
                    "steps": CALLS * STEPS,
                }
            )
            print(rows[-1])
    result = {"tool": version, "l2_bytes": L2_BYTES, "batch": BATCH, "rows": rows}
    out.write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main()
