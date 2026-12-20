# SPDX-License-Identifier: MIT OR Apache-2.0
# Build, test and check the source package and the Windows wheel. Publishes nothing.
#
#     powershell -ExecutionPolicy Bypass -File scripts\build_wheels.ps1      (result in dist\)
$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")
$python = if (Test-Path ".venv\Scripts\python.exe") { ".venv\Scripts\python.exe" } else { "python" }

function Invoke-Step {
    & $python @args
    if ($LASTEXITCODE -ne 0) { throw "failed: python $args" }
}

Invoke-Step -m pip install --quiet "maturin>=1.16,<2" twine
Invoke-Step scripts/check_wheel.py --keep dist
$files = (Get-ChildItem dist -File).FullName
Invoke-Step -m twine check --strict @files
Get-ChildItem dist
