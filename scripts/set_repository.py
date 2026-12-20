# SPDX-License-Identifier: MIT OR Apache-2.0
"""Put the address of the GitHub repository into the project. Needed once, before the first release.

Replaces the placeholder OWNER, and makes the links in README.md absolute: PyPI shows that file too,
and relative links do not work there.

Run:
    python scripts/set_repository.py https://github.com/your-name/alrust
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PLACEHOLDER = "https://github.com/OWNER/alrust"
PAGES_PLACEHOLDER = "https://OWNER.github.io/alrust/"


def project_files() -> list[Path]:
    """Files that may hold the placeholder."""
    names = ["README.md", "CONTRIBUTING.md", "SECURITY.md", "RELEASING.md", "CODE_OF_CONDUCT.md"]
    files = [ROOT / name for name in ("pyproject.toml", "mkdocs.yml", "CITATION.cff", *names)]
    files += sorted((ROOT / "docs").rglob("*.md"))
    files += sorted((ROOT / ".github").rglob("*.yml")) + sorted((ROOT / ".github").rglob("*.md"))
    return [path for path in files if path.exists()]


def main() -> int:
    match = re.fullmatch(
        r"https://github\.com/([A-Za-z0-9-]+)/([A-Za-z0-9._-]+?)(?:\.git)?/?", "".join(sys.argv[1:])
    )
    if match is None or match[1] == "OWNER":
        print(__doc__)
        return 1
    owner, name = match.groups()
    address = f"https://github.com/{owner}/{name}"
    for path in project_files():
        old = path.read_text(encoding="utf-8")
        new = old.replace(PLACEHOLDER, address)
        raw = "githubusercontent.com/"
        new = new.replace(f"{raw}OWNER/alrust/", f"{raw}{owner}/{name}/")
        new = new.replace("https://github.com/OWNER)", f"https://github.com/{owner})")
        new = new.replace(PAGES_PLACEHOLDER, f"https://{owner.lower()}.github.io/{name}/")
        if path.name == "README.md" and path.parent == ROOT:
            inside = r"\]\((?=(?:pyproject\.toml|[A-Z][\w-]*(?:\.md)?|(?:docs|paper)/[\w./-]+)[)#])"
            new = re.sub(inside, f"]({address}/blob/main/", new)
        if new != old:
            path.write_text(new, encoding="utf-8", newline="\n")
            print("updated", path.relative_to(ROOT).as_posix())
    print(f"repository: {address}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
