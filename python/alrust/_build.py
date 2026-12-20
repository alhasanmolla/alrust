# SPDX-License-Identifier: MIT OR Apache-2.0
"""Refuse to import when more than one compiled extension file is present.

Python prefers ``_alrust_rs.cp312-win_amd64.pyd`` over ``_alrust_rs.pyd`` whichever is newer, so a
leftover file from another kind of build would silently shadow the current one.
"""

from __future__ import annotations

from pathlib import Path


def extension_files(folder: Path) -> list[str]:
    return sorted(p.name for s in ("pyd", "so") for p in folder.glob(f"_alrust_rs*.{s}"))


def check(folder: Path) -> None:
    found = extension_files(folder)
    if len(found) > 1:
        raise ImportError(
            f"several alrust extension builds in {folder}: {', '.join(found)}. "
            "Delete them all and rebuild, or run scripts/run_phase1.py, which does both."
        )


check(Path(__file__).parent)
