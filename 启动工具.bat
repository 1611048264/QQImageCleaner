@echo off
chcp 65001 >nul
cd /d "%~dp0"

set "PY_EXE="
if exist "runtime\python.exe" (
    set "PY_EXE=runtime\python.exe"
) else if exist ".venv\Scripts\python.exe" (
    set "PY_EXE=.venv\Scripts\python.exe"
) else (
    echo [错误] 未找到内置 Python 运行时或 .venv 环境！
    echo 请先双击运行 "一键部署运行(远端8G_N卡).bat" 完成首次初始化。
    pause
    exit /b 1
)

echo 正在启动 QQPicVault 服务...
"%PY_EXE%" backend\main.py %*
if errorlevel 1 (
    echo.
    echo [提示] 服务异常退出，请查看上方报错信息。
    pause
)
