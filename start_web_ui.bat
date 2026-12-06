@echo off
setlocal
cd /d "%~dp0"
title Huazao Studio Launcher
chcp 65001 >nul
cls

set "ROOT=%~dp0"
set "RUNTIME=%ROOT%runtime\python"
set "PY_EXE=%ROOT%ai-toolkit\venv\Scripts\python.exe"

if not exist "%RUNTIME%\python.exe" goto :missing
if not exist "%PY_EXE%" goto :missing

rem Repoint venv to the bundled Python on every launch (works after moving/copying).
(
    echo home = %RUNTIME%
    echo include-system-site-packages = false
    echo version = 3.10.11
) > "%ROOT%ai-toolkit\venv\pyvenv.cfg"

set "HF_HOME=%ROOT%cache\huggingface"
set "TORCH_HOME=%ROOT%cache\torch"
set "HF_HUB_OFFLINE=1"
set "TRANSFORMERS_OFFLINE=1"
set "HF_DATASETS_OFFLINE=1"
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
set "PYTHONUNBUFFERED=1"
set "HUAZAO_LAUNCHER_CONSOLE=1"
if not exist "%HF_HOME%" mkdir "%HF_HOME%"
if not exist "%TORCH_HOME%" mkdir "%TORCH_HOME%"

"%PY_EXE%" "%ROOT%batch_web_server.py"

if errorlevel 1 (
    echo.
    echo [ERROR] Web server exited with code %errorlevel%.
    pause
)
exit /b

:missing
echo.
echo [ERROR] Portable runtime files are missing:
echo   %RUNTIME%\python.exe
echo   %PY_EXE%
echo Please copy the whole folder again and keep subfolders together.
pause
