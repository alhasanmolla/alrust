# SPDX-License-Identifier: MIT OR Apache-2.0
"""Check that every source file names its license in the first line.

Run:
    python scripts/license_headers.py          # check, fails if one is missing
    python scripts/license_headers.py --fix    # add the missing ones
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEXT = "SPDX-License-Identifier: MIT OR Apache-2.0"
COMMENT = {".py": "#", ".pyi": "#", ".rs": "//", ".cu": "//", ".cpp": "//"}
SKIP = {"target", "__pycache__", ".venv"}


def main() -> int:
    missing = []
    for folder in ("crates", "python", "scripts", "competitors"):
        for path in sorted((ROOT / folder).rglob("*")):
            if path.suffix not in COMMENT or SKIP & set(path.relative_to(ROOT).parts):
                continue
            text = path.read_bytes().decode("utf-8")
            line = f"{COMMENT[path.suffix]} {TEXT}"
            if text.startswith(line):
                continue
            missing.append(path.relative_to(ROOT).as_posix())
            if "--fix" in sys.argv:
                path.write_bytes(f"{line}\n{text}".encode())
    if not missing:
        print("every source file names its license")
        return 0
    word = "added to" if "--fix" in sys.argv else "missing in"
    print(f"license line {word} {len(missing)} files:", *missing, sep="\n  ")
    return 0 if "--fix" in sys.argv else 1


if __name__ == "__main__":
    raise SystemExit(main())
