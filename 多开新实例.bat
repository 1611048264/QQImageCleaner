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
    pause
    exit /b 1
)

set "PROJ=%~1"
set "PORT=%~2"

if "%PROJ%"=="" (
    echo ==============================================================
    echo   QQPicVault 多开独立实例启动器（独立图库 + 共享 AI 模型）
    echo ==============================================================
    set /p "PROJ=请输入新实例图库名称（例如 photos / folder2，勿与正在运行的实例同名）: "
)
if "%PROJ%"=="" set "PROJ=instance2"

if "%PORT%"=="" (
    set /p "PORT=请输入端口号（默认 8766，若被占用会自动顺延）: "
)
if "%PORT%"=="" set "PORT=8766"

echo.
echo [Multi-Instance] 启动独立图库 "%PROJ%"，监听 0.0.0.0:%PORT% ...
echo 注意：多个实例共用同一张显卡时，请勿同时在两个实例上跑 GPU 推理任务。
echo.
"%PY_EXE%" backend\main.py --host 0.0.0.0 --port %PORT% --project "%PROJ%"
if errorlevel 1 (
    echo.
    echo [ERROR] Server exited unexpectedly. Check log above.
    pause
)
