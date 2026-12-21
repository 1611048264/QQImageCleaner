"""ONNX Model Registry and domestic-mirror-friendly downloader (HF-Mirror / HuggingFace)."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import httpx

from backend.config import MODELS_DIR, load_config


@dataclass
class ModelFileSpec:
    local_name: str
    # Candidate remote paths inside the HF repo (tried in order, e.g. fp16 first then fp32)
    remote_candidates: list[str]
    required: bool = True


@dataclass
class ModelSpec:
    id: str
    name: str
    zh_desc: str
    repo_id: str
    approx_size_mb: int
    vram_mb: int
    stage: str
    files: list[ModelFileSpec] = field(default_factory=list)


MODEL_SPECS: dict[str, ModelSpec] = {
    "siglip2": ModelSpec(
        id="siglip2",
        name="SigLIP 2 Base (ONNX)",
        zh_desc="核心图文向量引擎：驱动大类分类、200+中文零样本Tag、美学评分、开放以文搜图、相似聚类",
        repo_id="onnx-community/siglip2-base-patch16-224-ONNX",
        approx_size_mb=460,
        vram_mb=950,
        stage="embed",
        files=[
            ModelFileSpec(
                "vision_model.onnx",
                ["onnx/vision_model_fp16.onnx", "onnx/vision_model.onnx"],
            ),
            ModelFileSpec(
                "text_model.onnx",
                ["onnx/text_model_fp16.onnx", "onnx/text_model.onnx"],
            ),
            ModelFileSpec("tokenizer.json", ["tokenizer.json"]),
            ModelFileSpec("tokenizer_config.json", ["tokenizer_config.json"], required=False),
        ],
    ),
    "dinov2": ModelSpec(
        id="dinov2",
        name="DINOv2 Small (ONNX)",
        zh_desc="精细视觉外观与1+4局部切片特征：驱动给定样本精准搜物体/角色/画风及难负样本微调",
        repo_id="onnx-community/dinov2-small-ONNX",
        approx_size_mb=50,
        vram_mb=450,
        stage="embed",
        files=[
            ModelFileSpec(
                "model.onnx",
                ["onnx/model_fp16.onnx", "onnx/model.onnx"],
            ),
        ],
    ),
    "wd14_v3": ModelSpec(
        id="wd14_v3",
        name="WD14 SwinV2 Tagger v3 (ONNX)",
        zh_desc="二次元/插画/CG万级精细打标器（10,000+角色/画风/服饰中文Tag + 原生四级NSFW尺度分级）",
        repo_id="SmilingWolf/wd-swinv2-tagger-v3",
        approx_size_mb=446,
        vram_mb=1200,
        stage="wd14",
        files=[
            ModelFileSpec("model.onnx", ["model.onnx"]),
            ModelFileSpec("selected_tags.csv", ["selected_tags.csv"]),
        ],
    ),
    "nsfw_3d": ModelSpec(
        id="nsfw_3d",
        name="3D/实拍 NSFW 分级器 (ONNX)",
        zh_desc="面向真人实拍/Cosplay/3D图的精准尺度分级，与二次元NSFW载体分离存储",
        repo_id="onnx-community/nsfw_image_detection-ONNX",
        approx_size_mb=175,
        vram_mb=600,
        stage="nsfw3d",
        files=[
            ModelFileSpec(
                "model.onnx",
                ["onnx/model_fp16.onnx", "onnx/model.onnx"],
            ),
            ModelFileSpec("config.json", ["config.json"], required=False),
        ],
    ),
}


def get_model_dir(model_id: str) -> Path:
    d = MODELS_DIR / model_id
    d.mkdir(parents=True, exist_ok=True)
    return d


def is_model_ready(model_id: str) -> bool:
    spec = MODEL_SPECS.get(model_id)
    if not spec:
        return False
    mdir = MODELS_DIR / model_id
    for f in spec.files:
        if f.required:
            p = mdir / f.local_name
            if not p.exists() or p.stat().st_size < 1024:
                return False
    return True


def list_models_status() -> list[dict[str, Any]]:
    result = []
    for mid, spec in MODEL_SPECS.items():
        mdir = MODELS_DIR / mid
        disk_bytes = 0
        files_status = []
        for f in spec.files:
            p = mdir / f.local_name
            exists = p.exists() and p.stat().st_size >= 1024
            sz = p.stat().st_size if p.exists() else 0
            disk_bytes += sz
            files_status.append(
                {
                    "local_name": f.local_name,
                    "exists": exists,
                    "size_mb": round(sz / (1024 * 1024), 1),
                    "required": f.required,
                }
            )
        result.append(
            {
                "id": spec.id,
                "name": spec.name,
                "zh_desc": spec.zh_desc,
                "repo_id": spec.repo_id,
                "approx_size_mb": spec.approx_size_mb,
                "vram_mb": spec.vram_mb,
                "stage": spec.stage,
                "ready": is_model_ready(mid),
                "disk_mb": round(disk_bytes / (1024 * 1024), 1),
                "files": files_status,
            }
        )
    # Also report optional RapidOCR availability
    ocr_ready = False
    try:
        import rapidocr_onnxruntime  # noqa: F401
        ocr_ready = True
    except Exception:
        try:
            import rapidocr  # noqa: F401
            ocr_ready = True
        except Exception:
            pass
    result.append(
        {
            "id": "rapidocr",
            "name": "RapidOCR (中英文截图文字识别)",
            "zh_desc": "可选：提取聊天/文档/账单截图内文字建立全文检索索引（pip 安装 rapidocr-onnxruntime --no-deps 启用）",
            "repo_id": "pip:rapidocr-onnxruntime",
            "approx_size_mb": 20,
            "vram_mb": 200,
            "stage": "ocr",
            "ready": ocr_ready,
            "disk_mb": 20.0 if ocr_ready else 0.0,
            "files": [],
        }
    )
    return result


def download_model(
    model_id: str,
    *,
    mirror: str | None = None,
    stop_event: threading.Event | None = None,
    on_progress: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Download an ONNX model bundle via HF-Mirror (default) with fallback to huggingface.co."""
    spec = MODEL_SPECS.get(model_id)
    if not spec:
        raise ValueError(f"未知模型 ID: {model_id}")

    cfg = load_config()
    primary_mirror = (mirror or cfg.hf_mirror or "https://hf-mirror.com").rstrip("/")
    mirrors = [primary_mirror]
    if "huggingface.co" not in primary_mirror:
        mirrors.append("https://huggingface.co")

    mdir = get_model_dir(model_id)
    downloaded_files: list[str] = []

    # Domestic hf-mirror works best directly (avoids Windows Clash/v2ray HTTPS proxy TLS bugs),
    # while huggingface.co may need system proxy if configured.
    def _make_client(base_url: str, direct: bool) -> httpx.Client:
        return httpx.Client(
            follow_redirects=True,
            timeout=httpx.Timeout(30.0, read=120.0),
            trust_env=not direct,
        )

    for idx, fspec in enumerate(spec.files):
        if stop_event and stop_event.is_set():
            raise InterruptedError("下载已取消")

        dest = mdir / fspec.local_name
        if dest.exists() and dest.stat().st_size >= 1024:
            downloaded_files.append(fspec.local_name)
            continue

        success = False
        last_err = ""
        for base_url in mirrors:
            # For hf-mirror try direct first then proxy; for huggingface try proxy first then direct
            direct_order = [True, False] if "hf-mirror" in base_url else [False, True]
            for direct in direct_order:
                for remote_rel in fspec.remote_candidates:
                    url = f"{base_url}/{spec.repo_id}/resolve/main/{remote_rel}"
                    tmp = dest.with_suffix(dest.suffix + ".part")
                    try:
                        with _make_client(base_url, direct) as client:
                            with client.stream("GET", url) as resp:
                                if resp.status_code == 404:
                                    last_err = f"404 {url}"
                                    continue
                                resp.raise_for_status()
                                total = int(resp.headers.get("content-length", "0") or 0)
                                done = 0
                                t0 = time.time()
                                with tmp.open("wb") as fp:
                                    for chunk in resp.iter_bytes(chunk_size=1024 * 256):
                                        if stop_event and stop_event.is_set():
                                            raise InterruptedError("下载已取消")
                                        fp.write(chunk)
                                        done += len(chunk)
                                        if on_progress:
                                            spd = done / max(0.05, time.time() - t0) / (1024 * 1024)
                                            on_progress(
                                                {
                                                    "stage": "download",
                                                    "model_id": model_id,
                                                    "file": fspec.local_name,
                                                    "file_index": idx + 1,
                                                    "file_total": len(spec.files),
                                                    "done": done,
                                                    "total": total,
                                                    "speed_mb_s": round(spd, 2),
                                                    "message": f"正在下载 {spec.name} ({fspec.local_name}) {round(done/1048576,1)}/{round(total/1048576,1)} MB",
                                                }
                                            )
                        tmp.replace(dest)
                        downloaded_files.append(fspec.local_name)
                        success = True
                        break
                    except InterruptedError:
                        if tmp.exists():
                            tmp.unlink(missing_ok=True)
                        raise
                    except Exception as exc:
                        last_err = str(exc)
                        if tmp.exists():
                            tmp.unlink(missing_ok=True)
                if success:
                    break
            if success:
                break

        if not success and fspec.required:
            raise RuntimeError(f"下载失败 {fspec.local_name}: {last_err}")

    return {"model_id": model_id, "ready": is_model_ready(model_id), "files": downloaded_files}
