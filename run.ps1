# One-command script to launch the Robo-helper simulation
$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $RepoRoot

$RootVenvPython = Join-Path $RepoRoot ".venv\Scripts\python.exe"
$SimVenvDir = Join-Path $RepoRoot "sim_vision\python\.venv"
$SimVenvPython = Join-Path $SimVenvDir "Scripts\python.exe"

# Prioritize root .venv; only use sim_vision\python\.venv if it is a real directory
if (Test-Path -LiteralPath $RootVenvPython -PathType Leaf) {
    $PythonExe = $RootVenvPython
} elseif ((Test-Path -LiteralPath $SimVenvDir -PathType Container) -and (Test-Path -LiteralPath $SimVenvPython -PathType Leaf)) {
    $PythonExe = $SimVenvPython
} elseif (Get-Command python -ErrorAction SilentlyContinue) {
    $PythonExe = "python"
} elseif (Get-Command python3 -ErrorAction SilentlyContinue) {
    $PythonExe = "python3"
} else {
    throw "No Python executable found. Create .venv at repo root or install Python 3.11-3.12."
}

Write-Host "Starting Robo-helper simulation via $PythonExe run_simulation.py..." -ForegroundColor Cyan
& $PythonExe run_simulation.py @args
exit $LASTEXITCODE
