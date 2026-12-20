# SPDX-License-Identifier: MIT OR Apache-2.0
"""Run experiment H6 (RESEARCH_LOG.md) and keep its output in reports/row_split.txt.

Windows:  .venv\\Scripts\\python.exe scripts\\run_experiment.py
"""

from __future__ import annotations

import shutil
import subprocess
import sys

from run_phase1 import REPORTS, ROOT, build_env


def main() -> int:
    env = build_env()
    cargo = shutil.which("cargo", path=env["PATH"]) or "cargo"
    cmd = [cargo, "run", "--release", "-p", "alrust-core", "--example", "row_split"]
    run = subprocess.run(cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE, text=True)
    print(run.stdout)
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "row_split.txt").write_text(run.stdout, encoding="utf-8")
    return run.returncode


if __name__ == "__main__":
    sys.exit(main())
