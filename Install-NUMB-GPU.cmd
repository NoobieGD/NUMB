@echo off
setlocal
set "PYTHONUTF8=1"
cd /d "%~dp0"
if exist "runtime\python\python.exe" (
    "runtime\python\python.exe" -B -m notai.gpu_setup %*
) else if exist ".directml\Scripts\python.exe" (
    ".directml\Scripts\python.exe" -B -m notai.gpu_setup %*
) else if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -B -m notai.gpu_setup %*
) else (
    py -3 -B -m notai.gpu_setup %*
)
set "NUMB_SETUP_EXIT=%ERRORLEVEL%"
pause
exit /b %NUMB_SETUP_EXIT%
