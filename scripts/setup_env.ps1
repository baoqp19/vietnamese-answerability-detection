# Chạy tại root: powershell -ExecutionPolicy Bypass -File scripts/setup_env.ps1
[CmdletBinding()]
param(
    [string]$PythonExecutable = "python",
    [switch]$SkipInstall
)

$ErrorActionPreference = "Stop"
$projectRoot = Split-Path $PSScriptRoot -Parent
$environmentDirectory = Join-Path $projectRoot ".venv"
$environmentPython = Join-Path $environmentDirectory "Scripts\python.exe"

if (-not (Test-Path -LiteralPath $environmentPython)) {
    if (-not (Get-Command $PythonExecutable -ErrorAction SilentlyContinue)) {
        throw "Python executable not found. Install Python 3.11/3.12 or supply -PythonExecutable with its full path."
    }
    & $PythonExecutable -X utf8 -m venv $environmentDirectory
    if ($LASTEXITCODE -ne 0) { throw "Cannot create .venv." }
}

& $environmentPython -X utf8 -c "import sys; print('Python:', sys.version.split()[0])"
if ($LASTEXITCODE -ne 0) {
    throw "Existing .venv cannot run. Recreate it with a valid Python 3.11/3.12 interpreter."
}

if (-not $SkipInstall) {
    & $environmentPython -X utf8 -m pip install -r (Join-Path $projectRoot "requirements-lock.txt")
    if ($LASTEXITCODE -ne 0) { throw "Dependency installation failed." }
    & $environmentPython -X utf8 -m ipykernel install --prefix $environmentDirectory --name viquad-nlp --display-name "Python (viquad-nlp)"
    if ($LASTEXITCODE -ne 0) { throw "Kernel registration failed." }
}

Write-Host "Environment ready: $environmentPython"
