@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    py -3 -m venv .venv
    if errorlevel 1 python -m venv .venv
)
if not exist ".venv\Scripts\python.exe" (
    echo Install 64-bit Python 3.10 or later and run this again.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" -m pip install torch --index-url https://download.pytorch.org/whl/cpu
if errorlevel 1 (
    pause
    exit /b 1
)
echo PyTorch installed. Open Start-NUMB.cmd.
pause
