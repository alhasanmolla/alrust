# SPDX-License-Identifier: MIT OR Apache-2.0
"""Run the whole verification ladder on this machine, then the benchmarks.

    Windows:  .venv\\Scripts\\python.exe scripts\\run_phase1.py
    Linux:    .venv/bin/python scripts/run_phase1.py

Stops at the first failing build or test, so benchmarks only run on code that passed. Lint steps
(fmt, clippy, ruff, mypy), the Rust 1.85 and package checks and single benchmarks are reported as
failed but do not stop the run.

With an NVIDIA GPU the one build includes the GPU kernels and every test must run: a skipped test
counts as a failure. Without one the GPU tests are deselected. GPU benchmarks run only if neighbor
sampling passed its CPU speed gate.

Logs go to reports/logs/, the summary to reports/phase1_summary.txt, results into BENCHMARKS.md.
Options:
    --no-bench      checks only
    --no-gpu        ignore the GPU
    --competitors   also build and run the Candle / Burn comparison (several minutes)
    --criterion     also run the Rust micro-benchmarks
    --msrv          also check that the CPU build compiles with Rust 1.85, its oldest version
                    (once before: rustup toolchain install 1.85 --profile minimal)
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
LINT = {"2-cargo-fmt", "2-cargo-clippy", "2-rust-1.85"}
LINT |= {"0-license-headers", "3-docs", "3-paper-numbers"}
LINT |= {"3-ruff", "3-mypy-windows", "3-mypy-linux", "3-clean-wheel"}


def build_env() -> dict[str, str]:
    env = os.environ.copy()
    bin_dir = Path(sys.executable).parent
    cargo_bin = Path.home() / ".cargo" / "bin"
    env["PATH"] = os.pathsep.join([str(bin_dir), str(cargo_bin), env.get("PATH", "")])
    if sys.prefix != sys.base_prefix:
        env["VIRTUAL_ENV"] = sys.prefix
    env["PYTHONUTF8"] = "1"
    return env


def remove_old_extensions() -> None:
    """Delete built extension files, so that tests can never import a stale one.

    Python prefers `_alrust_rs.cp312-win_amd64.pyd` over `_alrust_rs.pyd`, whichever is newer.
    """
    for pattern in ("_alrust_rs*.pyd", "_alrust_rs*.so"):
        for path in (ROOT / "python" / "alrust").glob(pattern):
            path.unlink()


def msvc_env(env: dict[str, str]) -> dict[str, str]:
    """Add the MSVC compiler to ``env`` on Windows, as a developer prompt would.

    torch.compile needs ``cl`` for CPU code; without it the benchmark can only compare with eager
    PyTorch. Returns ``env`` unchanged if Visual Studio is not found.
    """
    if os.name != "nt" or shutil.which("cl", path=env["PATH"]):
        return env
    installer = Path(os.environ.get("PROGRAMFILES(X86)", r"C:\Program Files (x86)"))
    vswhere = installer / "Microsoft Visual Studio" / "Installer" / "vswhere.exe"
    try:
        query = [str(vswhere), "-latest", "-products", "*", "-property", "installationPath"]
        found = subprocess.run(query, capture_output=True, text=True, check=True).stdout.strip()
        script = Path(found) / "VC" / "Auxiliary" / "Build" / "vcvars64.bat"
        if not found or not script.is_file():
            return env
        dump = f'"{script}" >nul 2>&1 && set'
        out = subprocess.run(
            dump, shell=True, env=env, capture_output=True, text=True, errors="replace", check=True
        )
    except (OSError, subprocess.SubprocessError) as exc:
        print(f"    MSVC not set up ({exc}); torch.compile will not be compared")
        return env
    pairs = (line.split("=", 1) for line in out.stdout.splitlines() if "=" in line[1:])
    merged = {k: v for k, v in pairs if k}
    return merged if "PATH" in {k.upper() for k in merged} else env


def cpu_gate_passed() -> bool:
    """True if every CSR sampling row of the CPU benchmark reached 1.3x."""
    path = REPORTS / "phase1_cpu.json"
    if not path.is_file():
        return False
    rows = json.loads(path.read_text(encoding="utf-8"))["rows"]
    csr = [r for r in rows if r["module"] == "CSR sample"]
    return bool(csr) and all(r["speedup"] >= 1.3 for r in csr)


def test_counts(log: str) -> str:
    """The totals of a pytest or cargo test log, or an empty string."""
    cargo = re.findall(r"^test result: \w+\. (\d+) passed; (\d+) failed; (\d+) ignored", log, re.M)
    if cargo:
        passed, failed, ignored = (sum(map(int, column)) for column in zip(*cargo, strict=True))
        return f"{passed} passed, {failed} failed, {ignored} skipped"
    totals = re.findall(r"^[= ]*((?:\d+ \w+, )*\d+ \w+) in [\d.]+s", log, re.M)
    return totals[-1] if totals else ""


def main() -> int:
    py = sys.executable
    gpu = "--no-gpu" not in sys.argv and shutil.which("nvidia-smi") is not None
    strict = ["--", "-D", "warnings"]
    features = ["--features", "alrust-bindings/gpu,alrust-gpu/host-test"]
    build = [py, "-m", "maturin", "develop", "--release", *(["--features", "gpu"] if gpu else [])]
    tests = [py, "-m", "pytest", "-q", *([] if gpu else ["-m", "not gpu"])]
    steps: list[tuple[str, list[str]]] = [
        # First, because it may add a line to source files that are built later.
        ("0-license-headers", [py, "scripts/license_headers.py", "--fix"]),
        ("1-numpy-reference", [py, "scripts/verify_numpy_ref.py"]),
        ("2-cargo-fmt", ["cargo", "fmt", "--all", "--", "--check"]),
        ("2-cargo-clippy", ["cargo", "clippy", "--workspace", "--all-targets", *features, *strict]),
        ("2-cargo-test", ["cargo", "test", "-p", "alrust-core"]),
        ("2-cargo-test-scalar", ["cargo", "test", "-p", "alrust-core", "--no-default-features"]),
        ("2-gpu-kernel-source", ["cargo", "test", "-p", "alrust-gpu", "--features", "host-test"]),
        ("3-maturin-release", build),
        ("3-docs", [py, "scripts/check_docs.py"]),
        ("3-paper-numbers", [py, "paper/make_assets.py", "--check"]),
        ("3-ruff", [py, "-m", "ruff", "check", "python", "scripts", "examples", "paper"]),
        ("3-mypy-windows", [py, "-m", "mypy", "--platform", "win32", "python"]),
        ("3-mypy-linux", [py, "-m", "mypy", "--platform", "linux", "python"]),
        ("3-4-pytest-and-gradcheck", tests),
        ("3-clean-wheel", [py, "scripts/check_wheel.py", *(["--gpu"] if gpu else [])]),
    ]
    if "--msrv" in sys.argv:
        # Needs `rustup toolchain install 1.85 --profile minimal` once.
        msrv = ["cargo", "+1.85", "check", "--locked", "--target-dir", "target/msrv"]
        crates = ["-p", "alrust-core", "-p", "alrust-bindings"]
        steps.insert(6, ("2-rust-1.85", [*msrv, *crates]))
    gpu_bench = "5-gpu-benchmarks"
    if "--no-bench" not in sys.argv:
        names = [("5-dense-gate", "dense"), ("5-stacked-gate", "stacked")]
        names += [("5-lstm-gru-gate", "gated")]
        names += [("5-threads", "threads"), ("5-memory", "memory")]
        names += [("5-benchmarks", "phase1_cpu"), ("5-ideas", "ideas")]
        if gpu:
            names.append((gpu_bench, "phase1_gpu"))
        if "--competitors" in sys.argv:
            names.append(("5-competitors", "competitors"))
        if "--only" in sys.argv:
            # `--only dense`: one benchmark, for example to repeat a gate. All checks still run.
            wanted = sys.argv[sys.argv.index("--only") + 1 :][:1]
            names = [(step, script) for step, script in names if [script] == wanted]
            if not names:
                raise SystemExit("--only needs the name of a benchmark, for example: --only dense")
        for step, script in names:
            path = f"python/benchmarks/bench_{script}.py"
            steps.append((step, [py, path, "--update-benchmarks"]))
    if "--criterion" in sys.argv:
        steps.append(("5-criterion", ["cargo", "bench", "-p", "alrust-core"]))

    logs = REPORTS / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    env = build_env()
    summary: list[str] = []
    stopped = False
    any_failed = False
    for name, cmd in steps:
        if stopped:
            summary.append(f"NOT RUN  {name}")
            continue
        if name == gpu_bench and not cpu_gate_passed():
            summary.append(f"SKIPPED  {name}  (neighbor sampling missed the CPU gate)")
            continue
        # No ">" here: output pasted into a Windows terminal would create files with these names.
        print(f"[run] {name} ...", flush=True)
        t0 = time.perf_counter()
        log = logs / f"{name}.log"
        with log.open("w", encoding="utf-8", errors="replace") as fh:
            fh.write(f"$ {subprocess.list2cmdline(cmd)}\n")
            fh.flush()
            if "maturin" in cmd:
                remove_old_extensions()
            # Windows looks up programs in this process's PATH, not `env`'s, so resolve it here.
            program = shutil.which(cmd[0], path=env["PATH"]) or cmd[0]
            try:
                code = subprocess.run(
                    [program, *cmd[1:]],
                    cwd=ROOT,
                    env=msvc_env(env) if name.startswith("5-") else env,
                    stdout=fh,
                    stderr=subprocess.STDOUT,
                    check=False,
                ).returncode
            except OSError as exc:
                fh.write(f"could not start: {exc}\n")
                code = -1
        text = log.read_text(encoding="utf-8", errors="replace")
        counts = test_counts(text) if re.search("test|kernel|wheel", name) else ""
        skipped = "skipped" in counts and not re.search(r"\b0 skipped", counts)
        failed = code != 0 or skipped
        any_failed |= failed
        stopped = failed and name not in LINT and not name.startswith("5-")
        word = "FAIL" if failed else "PASS"
        detail = f"{time.perf_counter() - t0:.0f}s, exit {code}{', ' if counts else ''}{counts}"
        summary.append(f"{word:8s} {name}  ({detail})")
        # A benchmark step passes if it ran to the end; speed gates have their own verdict.
        verdicts = re.findall(r"^.*GATE (?:NOT )?PASSED.*$", text, re.M)
        summary += [f"         {line.replace('`', '')}" for line in verdicts]
        print("\n".join(f"    {line}" for line in summary[-1 - len(verdicts) :]), flush=True)
        if failed:
            print("\n".join(text.splitlines()[-25:]))

    (REPORTS / "phase1_summary.txt").write_text("\n".join(summary) + "\n", encoding="utf-8")
    print("\n" + "\n".join(summary))
    print(f"\nLogs: {logs}")
    return 1 if any_failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
