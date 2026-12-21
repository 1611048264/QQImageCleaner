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

echo [Remote Mode] Listening on 0.0.0.0:8765 without opening local browser...
"%PY_EXE%" backend\main.py --host 0.0.0.0 --port 8765 --no-browser
pause