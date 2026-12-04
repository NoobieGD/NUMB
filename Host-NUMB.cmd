@echo off
setlocal
set "PYTHONUTF8=1"
cd /d "%~dp0"
if "%~1"=="" set "NUMB_SETUP=--setup"
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -B start.py host %NUMB_SETUP% %*
) else if exist "runtime\python\python.exe" (
    "runtime\python\python.exe" -B start.py host %NUMB_SETUP% %*
) else if exist ".directml\Scripts\python.exe" (
    ".directml\Scripts\python.exe" -B start.py host %NUMB_SETUP% %*
) else (
    python -B start.py host %NUMB_SETUP% %*
)
if errorlevel 1 pause
