@echo off
setlocal
cd /d "%~dp0"

if exist ".venv\Scripts\python.exe" (
    set "PYTHON_EXE=.venv\Scripts\python.exe"
) else if exist "sim_vision\python\.venv\Scripts\*" if exist "sim_vision\python\.venv\Scripts\python.exe" (
    set "PYTHON_EXE=sim_vision\python\.venv\Scripts\python.exe"
) else (
    set "PYTHON_EXE=python"
)

echo Starting Robo-helper simulation via %PYTHON_EXE% run_simulation.py...
"%PYTHON_EXE%" run_simulation.py %*
exit /b %ERRORLEVEL%
