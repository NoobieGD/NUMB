@echo off
setlocal
set "PYTHONUTF8=1"
cd /d "%~dp0"
python -c "import sys; sys.exit(sys.version_info < (3, 10))" >nul 2>nul
if not errorlevel 1 (
    python -B start.py serve %*
) else (
    py -3 -B start.py serve %*
)
if errorlevel 1 pause
