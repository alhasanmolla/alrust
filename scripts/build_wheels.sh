#!/usr/bin/env bash
# SPDX-License-Identifier: MIT OR Apache-2.0
# Build, test and check the source package and the wheel for this system. Publishes nothing.
#
#     scripts/build_wheels.sh              # result in dist/
#     MANYLINUX=1 scripts/build_wheels.sh  # Linux: also a wheel that runs on older distributions
set -euo pipefail
cd "$(dirname "$0")/.."
python="${PYTHON:-python3}"
"$python" -m pip install --quiet "maturin>=1.16,<2" twine ziglang
"$python" scripts/check_wheel.py --keep dist
if [[ "$(uname -s)" == Linux && -n "${MANYLINUX:-}" ]]; then
    rm -f dist/*-linux_*.whl
    "$python" -m maturin build --release --strip --zig --compatibility manylinux2014 --out dist
fi
"$python" -m twine check --strict dist/*
ls -l dist
