@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"

set "PY_EXE="
if exist "runtime\python.exe" (
    set "PY_EXE=runtime\python.exe"
) else if exist ".venv\Scripts\python.exe" (
    set "PY_EXE=.venv\Scripts\python.exe"
) else (
    echo [ERROR] Python runtime or .venv not found.
    echo Please run the setup script first.
    pause
    exit /b 1
)

echo Starting QQPicVault server...
"%PY_EXE%" backend\main.py %*
if errorlevel 1 (
    echo.
    echo [ERROR] Server exited unexpectedly. Check log above.
    pause
)