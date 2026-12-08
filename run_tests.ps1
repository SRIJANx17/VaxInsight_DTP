# Runs the full test suite inside the project's virtual environment.
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$venvPy = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $venvPy)) { throw "Run .\run_windows.ps1 once first to create the environment." }
& $venvPy -m pytest tests -v
