@echo off
setlocal
set "PYTHONUTF8=1"
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -B start.py serve %*
) else if exist "runtime\python\python.exe" (
    "runtime\python\python.exe" -B start.py serve %*
) else if exist ".directml\Scripts\python.exe" (
    ".directml\Scripts\python.exe" -B start.py serve %*
) else (
    python -c "import sys; sys.exit(sys.version_info < (3, 10))" >nul 2>nul
    if errorlevel 1 (py -3 -B start.py serve %*) else (python -B start.py serve %*)
)
if errorlevel 1 pause
