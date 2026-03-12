@echo off
setlocal EnableExtensions
cd /d "%~dp0"

set APP_PYTHON=C:\ProgramData\Anaconda3\envs\legacy3dredrawv4\python.exe

if exist "%APP_PYTHON%" (
  "%APP_PYTHON%" app.py
  pause
  exit /b %errorlevel%
)

where conda >nul 2>nul
if not errorlevel 1 (
  call conda run -n legacy3dredrawv4 python app.py
  pause
  exit /b %errorlevel%
)

echo Could not find legacy3dredrawv4 environment.
echo Run setup_conda.bat first.
pause
exit /b 1
