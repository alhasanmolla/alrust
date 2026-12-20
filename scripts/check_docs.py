# SPDX-License-Identifier: MIT OR Apache-2.0
"""Run every Python example of README.md, docs/ and examples/. Compare what the pages say it prints.

The examples of a page run one after another, like one program. If a ``text`` block follows an
example directly, it must hold exactly what the example prints. Files that examples write go to a
temporary folder.

Run:
    python scripts/check_docs.py
"""

from __future__ import annotations

import contextlib
import io
import re
import subprocess
import sys
import tempfile
import traceback
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = re.compile(r"^```python\n(.*?)^```\n(?:\n^```text\n(.*?)^```\n)?", re.M | re.S)


def check(path: Path) -> tuple[int, list[str]]:
    names: dict[str, Any] = {"__name__": "example"}
    problems, count = [], 0
    for example in EXAMPLE.finditer(path.read_text(encoding="utf-8")):
        code, expected = example.groups()
        line = example.string.count("\n", 0, example.start()) + 2
        where = f"{path.relative_to(ROOT).as_posix()}:{line}"
        count += 1
        printed = io.StringIO()
        try:
            with (
                tempfile.TemporaryDirectory() as folder,
                contextlib.chdir(folder),
                contextlib.redirect_stdout(printed),
            ):
                exec(compile("\n" * (line - 1) + code, where, "exec"), names)
        except Exception:
            problems.append(f"{where} failed:\n{traceback.format_exc()}")
            break
        if expected is not None and printed.getvalue() != expected:
            problems.append(f"{where} prints\n{printed.getvalue()}instead of\n{expected}")
    return count, problems


def main() -> int:
    total, problems = 0, []
    for path in [ROOT / "README.md", *sorted((ROOT / "docs").glob("*.md"))]:
        count, found = check(path)
        total, problems = total + count, problems + found
    for path in sorted((ROOT / "examples").glob("*.py")):
        command = [sys.executable, str(path)]
        run = subprocess.run(command, capture_output=True, text=True, check=False)
        total += 1
        if run.returncode:
            problems.append(f"examples/{path.name} failed:\n{run.stdout}{run.stderr}")
    print("\n".join(problems) or f"{total} examples ran and printed what the pages say")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
