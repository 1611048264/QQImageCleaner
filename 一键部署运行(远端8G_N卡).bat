@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"

echo ====================================================================
echo   QQPicVault Remote 8GB NVIDIA GPU Setup ^& Launcher
echo   Zero Node.js / Zero CUDA Toolkit / Tsinghua PyPI Mirror
echo ====================================================================
echo.

if not exist ".venv\Scripts\python.exe" (
    echo [1/4] Creating Python virtual environment .venv ...
    py -3.12 -m venv .venv >nul 2>&1
    if not exist ".venv\Scripts\python.exe" py -3.11 -m venv .venv >nul 2>&1
    if not exist ".venv\Scripts\python.exe" py -3.10 -m venv .venv >nul 2>&1
    if not exist ".venv\Scripts\python.exe" python -m venv .venv >nul 2>&1
    if not exist ".venv\Scripts\python.exe" (
        echo [ERROR] Python 3.10 / 3.11 / 3.12 not found!
        echo Please install Python 3.10+ or build a portable bundle via scripts\build_portable.py
        pause
        exit /b 1
    )
)

for /f "delims=" %%v in ('".venv\Scripts\python.exe" --version') do echo Using: %%v

REM Bypass Windows system HTTPS proxy for domestic Tsinghua PyPI mirror
REM Fixes Python 3.10 pip crash: ValueError check_hostname requires server_hostname
set "NO_PROXY=pypi.tuna.tsinghua.edu.cn,.tsinghua.edu.cn,mirrors.aliyun.com,.aliyun.com,pypi.org,files.pythonhosted.org,.pythonhosted.org,hf-mirror.com,localhost,127.0.0.1,*"
set "no_proxy=pypi.tuna.tsinghua.edu.cn,.tsinghua.edu.cn,mirrors.aliyun.com,.aliyun.com,pypi.org,files.pythonhosted.org,.pythonhosted.org,hf-mirror.com,localhost,127.0.0.1,*"
set "HTTP_PROXY="
set "HTTPS_PROXY="
set "ALL_PROXY="
set "http_proxy="
set "https_proxy="
set "all_proxy="

echo [2/4] Upgrading pip inside .venv ...
".venv\Scripts\python.exe" -m pip install --upgrade pip -i https://pypi.tuna.tsinghua.edu.cn/simple --trusted-host pypi.tuna.tsinghua.edu.cn

echo [3/4] Installing ONNX Runtime GPU CUDA 12 ^& core dependencies ...
".venv\Scripts\python.exe" -m pip install -r requirements-gpu.txt -i https://pypi.tuna.tsinghua.edu.cn/simple --trusted-host pypi.tuna.tsinghua.edu.cn
if errorlevel 1 (
    echo [ERROR] Dependency installation failed. Please check network output above.
    pause
    exit /b 1
)

echo [Optional] Installing RapidOCR without overwriting onnxruntime-gpu ...
".venv\Scripts\python.exe" -m pip install rapidocr-onnxruntime pyclipper shapely --no-deps -i https://pypi.tuna.tsinghua.edu.cn/simple --trusted-host pypi.tuna.tsinghua.edu.cn >nul 2>&1

echo.
echo [4/4] Starting QQPicVault Web Server on 0.0.0.0:8765 ...
".venv\Scripts\python.exe" backend\main.py --host 0.0.0.0 --port 8765
pause