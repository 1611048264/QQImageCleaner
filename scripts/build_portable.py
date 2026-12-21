"""
Build a 100% self-contained Windows Portable Bundle for the remote 8GB NVIDIA PC.
No Python, no Node.js, and no CUDA Toolkit needed on the target machine!

Usage:
    .venv\\Scripts\\python.exe scripts\\build_portable.py [--cpu] [--zip]
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DIST_ROOT = ROOT / "dist"
PY_VER = "3.12.8"
EMBED_URLS = [
    f"https://registry.npmmirror.com/-/binary/python/{PY_VER}/python-{PY_VER}-embed-amd64.zip",
    f"https://www.python.org/ftp/python/{PY_VER}/python-{PY_VER}-embed-amd64.zip",
]
GET_PIP_URLS = [
    "https://mirrors.aliyun.com/pypi/get-pip.py",
    "https://bootstrap.pypa.io/get-pip.py",
]
PYPI_MIRROR = "https://pypi.tuna.tsinghua.edu.cn/simple"


def download_first(urls: list[str], dest: Path) -> None:
    last_err: Exception | None = None
    for url in urls:
        try:
            print(f"[下载] {url}")
            urllib.request.urlretrieve(url, str(dest))
            if dest.exists() and dest.stat().st_size > 10_000:
                return
        except Exception as exc:
            last_err = exc
            print(f"  -> 失败，切换备用源: {exc}")
    raise RuntimeError(f"下载失败: {last_err}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build QQPicVault Portable Bundle")
    parser.add_argument("--cpu", action="store_true", help="Bundle CPU onnxruntime instead of NVIDIA CUDA GPU")
    parser.add_argument("--zip", action="store_true", help="Also compress into a .zip archive")
    parser.add_argument("--include-models", action="store_true", help="Copy ./models into portable bundle")
    args = parser.parse_args()

    if not (ROOT / "web_dist" / "index.html").exists():
        raise SystemExit("缺少 web_dist/index.html，请先在 frontend 目录运行 npm run build")

    variant = "CPU" if args.cpu else "GPU_CUDA12"
    bundle_dir = DIST_ROOT / f"QQPicVault_Portable_{variant}"
    if bundle_dir.exists():
        print(f"[清理旧构建] {bundle_dir}")
        shutil.rmtree(bundle_dir)
    bundle_dir.mkdir(parents=True, exist_ok=True)

    runtime_dir = bundle_dir / "runtime"
    runtime_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = DIST_ROOT / "_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    # 1. Embeddable Python 3.12
    embed_zip = cache_dir / f"python-{PY_VER}-embed-amd64.zip"
    if not embed_zip.exists():
        download_first(EMBED_URLS, embed_zip)
    print(f"[解压] 绿色嵌入式 Python {PY_VER} -> {runtime_dir}")
    with zipfile.ZipFile(embed_zip, "r") as zf:
        zf.extractall(runtime_dir)

    # Enable site-packages & parent directory import in python312._pth
    pth_files = list(runtime_dir.glob("python*._pth"))
    for pth in pth_files:
        txt = pth.read_text(encoding="utf-8")
        txt = txt.replace("#import site", "import site")
        if ".." not in txt:
            txt = "..\n" + txt
        pth.write_text(txt, encoding="utf-8")

    # 2. Bootstrap pip inside embedded Python
    py_exe = runtime_dir / "python.exe"
    get_pip = cache_dir / "get-pip.py"
    if not get_pip.exists():
        download_first(GET_PIP_URLS, get_pip)
    print("[安装] 初始化嵌入式 pip...")
    subprocess.check_call([str(py_exe), str(get_pip), "-i", PYPI_MIRROR, "--no-warn-script-location"])

    # 3. Install dependencies into embedded runtime
    req_file = ROOT / ("requirements-cpu.txt" if args.cpu else "requirements-gpu.txt")
    print(f"[安装依赖] {req_file.name} (使用清华镜像)...")
    subprocess.check_call(
        [
            str(py_exe),
            "-m",
            "pip",
            "install",
            "-r",
            str(req_file),
            "-i",
            PYPI_MIRROR,
            "--no-warn-script-location",
        ]
    )
    # Install RapidOCR without overwriting onnxruntime-gpu
    subprocess.call(
        [
            str(py_exe),
            "-m",
            "pip",
            "install",
            "rapidocr-onnxruntime",
            "pyclipper",
            "shapely",
            "--no-deps",
            "-i",
            PYPI_MIRROR,
            "--no-warn-script-location",
        ]
    )

    # 4. Copy backend, pre-built web_dist, and launcher scripts
    print("[复制应用文件] backend/ + web_dist/ + 启动脚本...")
    shutil.copytree(ROOT / "backend", bundle_dir / "backend", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    shutil.copytree(ROOT / "web_dist", bundle_dir / "web_dist")
    (bundle_dir / "data").mkdir(exist_ok=True)
    (bundle_dir / "models").mkdir(exist_ok=True)
    if args.include_models and (ROOT / "models").exists():
        shutil.copytree(ROOT / "models", bundle_dir / "models", dirs_exist_ok=True)

    for fname in ("启动工具.bat", "后台远端启动(不弹浏览器).bat", "README.md"):
        src = ROOT / fname
        if src.exists():
            shutil.copy2(src, bundle_dir / fname)

    print(f"\n[完成] 绿色便携包已生成: {bundle_dir}")

    if args.zip:
        zip_path = DIST_ROOT / f"QQPicVault_Portable_{variant}.zip"
        print(f"[压缩中] {zip_path} ...")
        shutil.make_archive(str(zip_path.with_suffix("")), "zip", str(DIST_ROOT), bundle_dir.name)
        print(f"[完成] 压缩包: {zip_path} ({zip_path.stat().st_size / 1048576:.1f} MB)")


if __name__ == "__main__":
    main()
