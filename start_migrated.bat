@echo off
setlocal
cd /d "%~dp0"
chcp 65001 >nul
title LoRA Batch Trainer - Migration Setup
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
if not exist "%~dp0runtime\python\python.exe" (
    echo Missing runtime\python\python.exe. Copy the complete application folder.
    pause
    exit /b 1
)
"%~dp0runtime\python\python.exe" "%~dp0machine_paths.py"
if errorlevel 1 (
    pause
    exit /b 1
)
call "%~dp0start_web_ui.bat"
exit /b %ERRORLEVEL%
