"""Application configuration with portable relative paths and remote-PC defaults."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

# Root directory of the project (portable: always resolved relative to this file)
APP_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = APP_ROOT / "data"
MODELS_DIR = APP_ROOT / "models"
WEB_DIST_DIR = APP_ROOT / "web_dist"
LOGS_DIR = APP_ROOT / "logs"
CONFIG_FILE = DATA_DIR / "config.json"


class AppConfig(BaseModel):
    # Network & Remote Access
    host: str = Field(default="0.0.0.0", description="Listen on 0.0.0.0 for remote PC access")
    port: int = Field(default=8765, description="HTTP server port")
    access_password: str = Field(
        default="", description="Optional login password when accessed remotely"
    )
    nsfw_pin: str = Field(default="", description="Optional PIN to unlock NSFW vault view")
    default_privacy_mode: bool = Field(
        default=True, description="Blur/hide questionable & explicit items on initial load"
    )

    # Active Project / Workspace inside ./data/<project_name>
    active_project: str = Field(default="default")

    # Hardware tuning & per-engine GPU acceleration switches (tuned for 8GB NVIDIA GPU + 48GB RAM)
    device: str = Field(default="auto", description="auto | cuda | dml | cpu")
    siglip_vision_use_gpu: bool = Field(default=True, description="Run SigLIP 2 vision encoder on GPU")
    siglip_text_use_gpu: bool = Field(default=True, description="Run SigLIP 2 text encoder on GPU")
    dinov2_use_gpu: bool = Field(default=True, description="Run DINOv2 (global + 1+4 tiles) on GPU")
    wd14_use_gpu: bool = Field(default=True, description="Run WD14 v3 tagger + 2D NSFW on GPU")
    nsfw3d_use_gpu: bool = Field(default=True, description="Run 3D/Photo NSFW classifier on GPU")
    ocr_use_gpu: bool = Field(default=True, description="Run RapidOCR on GPU when CUDA/DirectML is available")
    batch_size_embed: int = Field(default=64, ge=4, le=256)
    batch_size_tagger: int = Field(default=48, ge=4, le=256)
    scan_workers: int = Field(default=8, ge=1, le=32)
    thermal_throttle_ms: int = Field(
        default=0, ge=0, le=500, description="Optional sleep between GPU batches to keep laptop cool"
    )

    # Scanning & Quality Thresholds
    tiny_dim_threshold: int = Field(default=128, description="Min side px considered tiny junk")
    tiny_size_threshold: int = Field(default=8192, description="Bytes below which considered tiny")
    thumb_max_side: int = Field(default=256, description="WebP thumbnail max edge in px")
    thumb_quality: int = Field(default=78, ge=40, le=95)
    phash_hamming_threshold: int = Field(default=3, ge=0, le=8)
    skip_ntqq_thumb_if_ori_exists: bool = Field(default=True)

    # Model download mirror (domestic mirror default for China remote PCs)
    hf_mirror: str = Field(default="https://hf-mirror.com")

    # Visual Clustering Defaults (KMeans + Centroid Agglomerative Merging)
    cluster_k_mode: str = Field(default="auto", description="auto | fixed | target_size")
    cluster_n_clusters: int = Field(default=0, ge=0, le=10000)
    cluster_target_size: int = Field(default=80, ge=2, le=50000)
    cluster_dino_weight: float = Field(default=0.45, ge=0.0, le=1.0)
    cluster_size_weight: float = Field(default=0.0, ge=0.0, le=0.6)
    cluster_time_weight: float = Field(default=0.0, ge=0.0, le=0.6)
    cluster_merge_threshold: float = Field(default=0.78, ge=0.0, le=0.99)
    cluster_merge_linkage: str = Field(default="average", description="average | complete | single")
    cluster_min_member_sim: float = Field(default=0.0, ge=0.0, le=0.98)
    cluster_within_category: bool = Field(default=False)
    cluster_skip_junk_tiny: bool = Field(default=False)
    cluster_only_unreviewed: bool = Field(default=False)
    cluster_kmeans_n_init: int = Field(default=3, ge=1, le=10)

    # Export defaults
    default_sfw_export_dir: str = Field(default="")
    default_nsfw_export_dir: str = Field(default="")
    default_quarantine_dir: str = Field(default="")


def ensure_base_dirs() -> None:
    for d in (DATA_DIR, MODELS_DIR, LOGS_DIR):
        d.mkdir(parents=True, exist_ok=True)


def load_config() -> AppConfig:
    ensure_base_dirs()
    if CONFIG_FILE.exists():
        try:
            raw = json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
            return AppConfig(**raw)
        except Exception:
            pass
    cfg = AppConfig()
    save_config(cfg)
    return cfg


def save_config(cfg: AppConfig) -> None:
    ensure_base_dirs()
    CONFIG_FILE.write_text(
        json.dumps(cfg.model_dump(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def get_project_dir(project_name: str | None = None) -> Path:
    cfg = load_config()
    name = (project_name or cfg.active_project or "default").strip()
    safe = "".join(c if c.isalnum() or c in ("-", "_", ".") else "_" for c in name) or "default"
    p = DATA_DIR / "projects" / safe
    p.mkdir(parents=True, exist_ok=True)
    return p


def update_config(patch: dict[str, Any]) -> AppConfig:
    cfg = load_config()
    merged = cfg.model_dump()
    for k, v in patch.items():
        if k in merged and v is not None:
            merged[k] = v
    new_cfg = AppConfig(**merged)
    save_config(new_cfg)
    return new_cfg


def resolve_engine_device(cfg: AppConfig, use_gpu: bool) -> str:
    """Resolve effective ONNX Runtime device ('auto' | 'cuda' | 'dml' | 'cpu') for an engine."""
    if cfg.device == "cpu" or not use_gpu:
        return "cpu"
    return cfg.device


def detect_hardware_info() -> dict[str, Any]:
    """Detect GPU, VRAM, RAM, and available ONNX Runtime providers safely."""
    import psutil

    info: dict[str, Any] = {
        "cpu_count": os.cpu_count() or 4,
        "ram_total_gb": round(psutil.virtual_memory().total / (1024**3), 1),
        "ram_available_gb": round(psutil.virtual_memory().available / (1024**3), 1),
        "ort_providers": [],
        "cuda_available": False,
        "dml_available": False,
        "gpu_available": False,
        "gpu_name": None,
        "gpu_vram_gb": None,
    }
    try:
        import onnxruntime as ort

        providers = ort.get_available_providers()
        info["ort_providers"] = providers
        info["cuda_available"] = "CUDAExecutionProvider" in providers
        info["dml_available"] = "DmlExecutionProvider" in providers
        info["gpu_available"] = info["cuda_available"] or info["dml_available"]
    except Exception:
        pass

    # Try nvidia-smi for GPU name & VRAM telemetry
    try:
        import subprocess

        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,memory.used,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            timeout=3,
            text=True,
        ).strip()
        if out:
            parts = [p.strip() for p in out.splitlines()[0].split(",")]
            if len(parts) >= 4:
                info["gpu_name"] = parts[0]
                info["gpu_vram_gb"] = round(float(parts[1]) / 1024.0, 1)
                info["gpu_vram_used_gb"] = round(float(parts[2]) / 1024.0, 1)
                info["gpu_temp_c"] = int(float(parts[3]))
    except Exception:
        pass

    return info
