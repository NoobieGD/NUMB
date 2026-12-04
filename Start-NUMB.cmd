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
    call Start-NOTAI.cmd %*
)
