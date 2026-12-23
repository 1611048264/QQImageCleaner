"""Entrypoint for starting QQPicVault server (prints LAN/remote URLs and auto-picks free port)."""

from __future__ import annotations

import argparse
import os
import socket
import sys
import webbrowser
from pathlib import Path

# Ensure project root is on sys.path for embedded Python runtimes
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Ensure CUDA DLLs bundled via pip nvidia-* wheels are discoverable on Windows!
def _register_bundled_cuda_dlls() -> None:
    if os.name != "nt":
        return
    try:
        import site

        candidates = list(site.getsitepackages()) + [str(ROOT / "runtime" / "Lib" / "site-packages")]
        for sp in candidates:
            nvidia_root = Path(sp) / "nvidia"
            if nvidia_root.exists():
                for bin_dir in nvidia_root.glob("*/bin"):
                    if bin_dir.is_dir():
                        os.add_dll_directory(str(bin_dir))
                        os.environ["PATH"] = str(bin_dir) + os.pathsep + os.environ.get("PATH", "")
    except Exception:
        pass


_register_bundled_cuda_dlls()

import uvicorn  # noqa: E402
from backend.config import detect_hardware_info, load_config  # noqa: E402


def _find_free_port(host: str, preferred: int) -> int:
    for port in range(preferred, preferred + 20):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind((host if host != "0.0.0.0" else "0.0.0.0", port))
                return port
            except OSError:
                continue
    return preferred


def _get_lan_ip() -> str:
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "127.0.0.1"


def main() -> None:
    cfg = load_config()
    parser = argparse.ArgumentParser(description="QQPicVault Server")
    parser.add_argument("--host", default=cfg.host)
    parser.add_argument("--port", type=int, default=cfg.port)
    parser.add_argument(
        "--project",
        default="",
        help="Pin this instance to a dedicated project library (safe for multi-instance concurrent runs)",
    )
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()

    if args.project and args.project.strip():
        os.environ["QQVAULT_PROJECT"] = args.project.strip()

    port = _find_free_port(args.host, args.port)
    lan_ip = _get_lan_ip()
    hw = detect_hardware_info()
    active_proj = args.project.strip() or cfg.active_project

    print("=" * 68)
    print("  QQPicVault - 百万级图片智能分类、样本精筛与安全清理系统")
    print("=" * 68)
    print(f"  硬件状态 : GPU={hw.get('gpu_name') or '未检测到N卡(CPU模式)'} | CUDA={'已启用' if hw.get('cuda_available') else '未启用'} | 内存={hw.get('ram_total_gb')} GB")
    print(f"  当前图库 : {active_proj}{' (多开独立锁定)' if args.project.strip() else ''}")
    print(f"  本机访问 : http://127.0.0.1:{port}")
    if args.host == "0.0.0.0":
        print(f"  远端访问 : http://{lan_ip}:{port}  (可在 Tailscale / 局域网直接打开)")
    print("=" * 68)

    if not args.no_browser:
        try:
            webbrowser.open(f"http://127.0.0.1:{port}")
        except Exception:
            pass

    uvicorn.run("backend.app:app", host=args.host, port=port, log_level="info")


if __name__ == "__main__":
    main()
