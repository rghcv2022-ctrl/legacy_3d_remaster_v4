@echo off
setlocal EnableExtensions
cd /d "%~dp0"

where conda >nul 2>nul
if errorlevel 1 (
  echo conda not found in PATH.
  pause
  exit /b 1
)

call conda env create -f environment.yml
if errorlevel 1 (
  echo env create failed, trying update...
  call conda env update -f environment.yml --prune
)

echo Done.
pause
