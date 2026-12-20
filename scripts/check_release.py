# SPDX-License-Identifier: MIT OR Apache-2.0
"""Check that the project is ready to be published. The publishing workflow runs this first.

Run:
    python scripts/check_release.py
    python scripts/check_release.py --tag v0.1.0    # also compare with the git tag
"""

from __future__ import annotations

import re
import sys
import tomllib
from pathlib import Path

from set_repository import project_files

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    problems = []
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    workspace = tomllib.loads((ROOT / "Cargo.toml").read_text(encoding="utf-8"))["workspace"]
    version, rust_version = project["version"], workspace["package"]["version"]
    if version != rust_version:
        problems.append(f"pyproject.toml has version {version}, Cargo.toml has {rust_version}")
    lock = tomllib.loads((ROOT / "Cargo.lock").read_text(encoding="utf-8"))["package"]
    if any(p["name"].startswith("alrust") and p["version"] != rust_version for p in lock):
        problems.append("Cargo.lock has another version: run `cargo check` once")
    changelog = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    if not re.search(rf"^## \[{re.escape(version)}\] - \d{{4}}-\d\d-\d\d$", changelog, re.M):
        problems.append(f"CHANGELOG.md needs the line `## [{version}] - YYYY-MM-DD` with the date")
    mit = (ROOT / "LICENSE-MIT").read_text(encoding="utf-8")
    if not (ROOT / "LICENSE").read_text(encoding="utf-8").endswith(mit):
        problems.append("LICENSE does not end with the text of LICENSE-MIT")
    for path in project_files():
        if re.search(r"github\.com/OWNER\b|//OWNER\.github", path.read_text(encoding="utf-8")):
            name = path.relative_to(ROOT).as_posix()
            problems.append(f"{name} still has OWNER in an address: run scripts/set_repository.py")
    if "--tag" in sys.argv:
        tag = sys.argv[sys.argv.index("--tag") + 1]
        if tag != f"v{version}":
            problems.append(f"the tag is {tag}, the version is {version}")
    print("\n".join(f"- {p}" for p in problems) or f"alrust {version} is ready to be published")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
