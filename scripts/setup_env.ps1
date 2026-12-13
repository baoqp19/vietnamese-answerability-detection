# Chạy tại root: powershell -ExecutionPolicy Bypass -File scripts/setup_env.ps1
[CmdletBinding()]
param(
    [string]$PythonExecutable = "python",
    [switch]$Repair,
    [switch]$SkipInstall
)

$ErrorActionPreference = "Stop"
$projectRoot = Split-Path $PSScriptRoot -Parent
$environmentDirectory = Join-Path $projectRoot ".venv"
$environmentPython = Join-Path $environmentDirectory "Scripts\python.exe"

$environmentReady = $false
if (Test-Path -LiteralPath $environmentPython) {
    try {
        $ErrorActionPreference = "Continue"
        & $environmentPython -X utf8 -c "import sys; assert sys.version_info[:2] in ((3, 11), (3, 12))" 2>$null
        $environmentReady = $LASTEXITCODE -eq 0
    } finally {
        $ErrorActionPreference = "Stop"
    }
}

if (-not $environmentReady -or $Repair) {
    if (-not (Get-Command $PythonExecutable -ErrorAction SilentlyContinue)) {
        throw "Python executable not found. Install Python 3.11/3.12 and rerun with -PythonExecutable pointing to that interpreter. Existing .venv files have been retained."
    }
    & $PythonExecutable -X utf8 -c "import sys; assert sys.version_info[:2] in ((3, 11), (3, 12)), 'Python 3.11/3.12 required'"
    if ($LASTEXITCODE -ne 0) { throw "Choose a valid Python 3.11/3.12 interpreter." }
    if (Test-Path -LiteralPath (Join-Path $environmentDirectory "pyvenv.cfg")) {
        $environmentConfig = Get-Content -LiteralPath (Join-Path $environmentDirectory "pyvenv.cfg") -Raw
        $baseVersion = & $PythonExecutable -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')"
        if ($environmentConfig -notmatch "(?m)^version\s*=\s*$([regex]::Escape($baseVersion))\.") {
            throw "Existing .venv uses a different Python minor version. Choose a matching interpreter or rename .venv before creating a new environment."
        }
        # Upgrade repairs interpreter paths while retaining installed packages.
        Copy-Item -LiteralPath (Join-Path $environmentDirectory "pyvenv.cfg") -Destination (Join-Path $environmentDirectory "pyvenv.cfg.before-repair")
        & $PythonExecutable -X utf8 -m venv --upgrade $environmentDirectory
    } else {
        & $PythonExecutable -X utf8 -m venv $environmentDirectory
    }
    if ($LASTEXITCODE -ne 0) { throw "Cannot create or repair .venv." }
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
