# SPDX-License-Identifier: MIT OR Apache-2.0
"""Build the packages from a clean copy of the sources and test the wheel on its own.

Nothing from this folder's build directories or installed extension is used, so a leftover build
cannot hide a problem. Steps: copy the sources, build the source package, build the wheel FROM the
source package, check what both contain, install the wheel into an empty folder, and run the test
suite against that copy.

Run:
    python scripts/check_wheel.py                # add --gpu for a build with the CUDA kernels
    python scripts/check_wheel.py --keep dist    # also copy the tested packages to this folder
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCES = ["Cargo.toml", "Cargo.lock", "pyproject.toml", "README.md", "LICENSE"]
SOURCES += ["LICENSE-MIT", "LICENSE-APACHE", "assets", "crates", "python"]
SKIP = shutil.ignore_patterns("__pycache__", "*.pyd", "*.so", "*.pyc", "target")
NEVER = ("/python/tests/", "benchmarks/", "reports/", "target/", ".env", ".pem", ".key")


def run(cmd: list[str], cwd: Path, env: dict[str, str] | None = None) -> None:
    print("$", subprocess.list2cmdline(cmd), flush=True)
    subprocess.run(cmd, cwd=cwd, env=env, check=True)


def check_contents(names: list[str], what: str) -> None:
    for name in ("/LICENSE", "/LICENSE-MIT", "/LICENSE-APACHE"):
        if not any(n.endswith(name) for n in names):
            raise SystemExit(f"{what} has no {name}")
    unexpected = [n for n in names if any(part in n for part in NEVER)]
    if unexpected:
        raise SystemExit(f"{what} contains files that do not belong there: {unexpected}")


def main() -> None:
    features = ["--features", "gpu"] if "--gpu" in sys.argv else []
    maturin = [sys.executable, "-m", "maturin"]
    with tempfile.TemporaryDirectory(prefix="alrust-wheel-", ignore_cleanup_errors=True) as tmp:
        work = Path(tmp).resolve()
        source, dist, site = work / "source", work / "dist", work / "site"
        source.mkdir()
        for name in SOURCES:
            path = ROOT / name
            if path.is_dir():
                shutil.copytree(path, source / name, ignore=SKIP)
            else:
                shutil.copy2(path, source / name)

        run([*maturin, "sdist", "--out", str(dist)], source)
        (archive,) = dist.glob("*.tar.gz")
        with tarfile.open(archive) as tar:
            check_contents(tar.getnames(), archive.name)
            tar.extractall(work / "unpacked", filter="data")
        (unpacked,) = (work / "unpacked").iterdir()
        env = os.environ | {"CARGO_TARGET_DIR": str(work / "target")}
        build = [*maturin, "build", "--release", "--locked", *features, "--out", str(dist)]
        run(build, unpacked, env)

        (wheel,) = dist.glob("*.whl")
        names = zipfile.ZipFile(wheel).namelist()
        check_contents(names, wheel.name)
        extensions = [n for n in names if n.endswith((".pyd", ".so"))]
        if len(extensions) != 1 or "abi3" not in wheel.name:
            raise SystemExit(f"expected one abi3 extension in {wheel.name}, found {extensions}")
        print(f"{wheel.name}: {len(names)} files, {wheel.stat().st_size / 1e6:.1f} MB", flush=True)

        pip = [sys.executable, "-m", "pip", "install", "--quiet", "--no-deps", "--no-index"]
        run([*pip, "--target", str(site), str(wheel)], work)
        shutil.copytree(ROOT / "python" / "tests", work / "tests", ignore=SKIP)
        shutil.copy2(ROOT / "pyproject.toml", work / "pyproject.toml")
        env = os.environ | {"PYTHONPATH": str(site)}
        where = "import alrust, pathlib; print(pathlib.Path(alrust.__file__).resolve())"
        cmd = [sys.executable, "-c", where]
        found = subprocess.check_output(cmd, cwd=work, env=env, text=True).strip()
        if not Path(found).is_relative_to(site):
            raise SystemExit(f"the tests would import {found}, not the new wheel")
        print(f"testing {found}", flush=True)
        select = [] if features else ["-m", "not gpu"]
        run([sys.executable, "-m", "pytest", "-q", "tests", *select], work, env)
        if "--keep" in sys.argv:
            keep = ROOT / sys.argv[sys.argv.index("--keep") + 1]
            keep.mkdir(exist_ok=True)
            for package in (archive, wheel):
                print("kept", shutil.copy2(package, keep))


if __name__ == "__main__":
    main()
