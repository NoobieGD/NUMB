@echo off
setlocal
set "PYTHONUTF8=1"
cd /d "%~dp0"
if not exist ".directml\Scripts\python.exe" (
    echo The optional DirectML environment is missing. See README.md for setup.
    pause
    exit /b 1
)
".directml\Scripts\python.exe" -B start.py serve --port 8766 %*
if errorlevel 1 pause
