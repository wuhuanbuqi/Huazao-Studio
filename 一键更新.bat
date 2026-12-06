@echo off
setlocal
cd /d "%~dp0"
chcp 65001 >nul
title Huazao Studio Updater

set "ROOT=%~dp0"
set "PY_EXE=%ROOT%ai-toolkit\venv\Scripts\python.exe"
if not exist "%PY_EXE%" set "PY_EXE=%ROOT%runtime\python\python.exe"
if not exist "%PY_EXE%" set "PY_EXE=python"

if "%~1"=="" (
    "%PY_EXE%" "%ROOT%update_studio.py"
) else (
    "%PY_EXE%" "%ROOT%update_studio.py" "%~1"
)

echo.
pause
