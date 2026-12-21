@echo off
chcp 65001 >nul
cd /d "%~dp0"

echo ====================================================================
echo   QQPicVault 远端 8G N卡电脑一键初始化与启动脚本
echo   (免装 Node.js / 免装 CUDA Toolkit / 默认清华镜像极速安装)
echo ====================================================================
echo.

if not exist ".venv\Scripts\python.exe" (
    echo [1/3] 正在创建独立 Python 虚拟环境 .venv ...
    py -3.12 -m venv .venv 2>nul
    if not exist ".venv\Scripts\python.exe" (
        py -3.11 -m venv .venv 2>nul
    )
    if not exist ".venv\Scripts\python.exe" (
        python -m venv .venv 2>nul
    )
    if not exist ".venv\Scripts\python.exe" (
        echo [错误] 未检测到 Python 3.11/3.12！
        echo 请在远端电脑安装 Python 3.12，或在开发机运行 scripts\build_portable.py 生成免Python绿色整合包。
        pause
        exit /b 1
    )
)

echo [2/3] 正在安装 ONNX Runtime GPU (CUDA 12 运行时随包自带) 与全部依赖...
.venv\Scripts\python.exe -m pip install -r requirements-gpu.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
if errorlevel 1 (
    echo [错误] 依赖安装失败，请检查网络连接。
    pause
    exit /b 1
)

echo [可选] 安装 RapidOCR (保持 onnxruntime-gpu 不被覆盖)...
.venv\Scripts\python.exe -m pip install rapidocr-onnxruntime pyclipper shapely --no-deps -i https://pypi.tuna.tsinghua.edu.cn/simple >nul 2>&1

echo.
echo [3/3] 启动 QQPicVault 远端 Web 服务 (监听 0.0.0.0:8765)...
.venv\Scripts\python.exe backend\main.py --host 0.0.0.0 --port 8765
pause
