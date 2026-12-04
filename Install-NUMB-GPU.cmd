@echo off
setlocal
set "PYTHONUTF8=1"
cd /d "%~dp0"
powershell.exe -NoProfile -File "%~dp0notai\gpu_setup.ps1" %*
set "NUMB_SETUP_EXIT=%ERRORLEVEL%"
pause
exit /b %NUMB_SETUP_EXIT%
