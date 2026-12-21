@echo off
chcp 65001 >nul
cd /d "%~dp0"

set "PY_EXE="
if exist "runtime\python.exe" (
    set "PY_EXE=runtime\python.exe"
) else if exist ".venv\Scripts\python.exe" (
    set "PY_EXE=.venv\Scripts\python.exe"
) else (
    echo [错误] 请先运行 "一键部署运行(远端8G_N卡).bat" 初始化环境！
    pause
    exit /b 1
)

echo [远端模式] 监听 0.0.0.0:8765，不自动弹窗，适合在远端 8G N卡电脑常驻运行...
"%PY_EXE%" backend\main.py --host 0.0.0.0 --port 8765 --no-browser
pause
