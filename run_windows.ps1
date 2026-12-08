# VaxInsight launcher for Windows. Creates .venv on first run, installs dependencies, starts the app.
# Usage (PowerShell):  .\run_windows.ps1        |   if scripts are blocked:  powershell -ExecutionPolicy Bypass -File .\run_windows.ps1
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

function Find-Python {
    foreach ($v in @("-3.11", "-3.12", "-3.10", "-3")) {
        & py $v --version 2>$null
        if ($LASTEXITCODE -eq 0) { return $v }
    }
    throw "Python 3.10+ not found. Install Python 3.11 from https://www.python.org/downloads/ (tick 'Add to PATH' and 'py launcher')."
}

$venvPy = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $venvPy)) {
    $v = Find-Python
    Write-Host "Creating virtual environment (.venv) with py $v ..."
    & py $v -m venv .venv
}
$stamp = Join-Path $PSScriptRoot ".venv\.requirements.stamp"
$reqTime = (Get-Item requirements.txt).LastWriteTimeUtc
if (-not (Test-Path $stamp) -or (Get-Item $stamp).LastWriteTimeUtc -lt $reqTime) {
    Write-Host "Installing dependencies (first run takes a few minutes) ..."
    & $venvPy -m pip install --upgrade pip
    & $venvPy -m pip install -r requirements.txt
    if ($LASTEXITCODE -ne 0) { throw "Dependency installation failed. See the messages above." }
    New-Item -ItemType File -Force $stamp | Out-Null
}
Write-Host "Checking installation ..."
& $venvPy check_install.py --quick
if ($LASTEXITCODE -ne 0) { throw "Installation check failed. See the messages above." }
Write-Host "Starting VaxInsight at http://localhost:8501  (Ctrl+C to stop)"
& $venvPy -m streamlit run app.py
