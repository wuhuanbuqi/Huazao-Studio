@echo off
setlocal
cd /d "%~dp0"
title FLUX LoRA Portable Self-Check
chcp 65001 >nul

set "ROOT=%~dp0"
set "RUNTIME=%ROOT%runtime\python"
set "PY_EXE=%ROOT%ai-toolkit\venv\Scripts\python.exe"

if not exist "%RUNTIME%\python.exe" goto :missing
if not exist "%PY_EXE%" goto :missing

rem Point venv to the bundled Python before checking.
(
    echo home = %RUNTIME%
    echo include-system-site-packages = false
    echo version = 3.10.11
) > "%ROOT%ai-toolkit\venv\pyvenv.cfg"

set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
set "PYTHONUNBUFFERED=1"
"%PY_EXE%" "%ROOT%verify_portable.py"
set "RC=%ERRORLEVEL%"
echo.
if "%RC%"=="0" (
    echo All checks passed. You can run start_web_ui.bat now.
) else (
    echo Some checks failed. Read the FAIL lines above.
)
pause
exit /b %RC%

:missing
echo.
echo [ERROR] Portable runtime files are missing:
echo   %RUNTIME%\python.exe
echo   %PY_EXE%
echo Copy the whole folder again and keep all subfolders together.
pause
