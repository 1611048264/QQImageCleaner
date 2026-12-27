"""Main FastAPI application for QQPicVault (Remote 8GB NVIDIA PC + NTQQ + Million-Scale Web UI)."""

from __future__ import annotations

import asyncio
import gc
import hashlib
import io
import json
import mimetypes
import os
import shutil
import threading
import time
import urllib.parse
import uuid
from collections import OrderedDict
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, Query, Request, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps
from pydantic import BaseModel, Field

# Support ultra-high-resolution illustrations, panoramas & long screenshots (>120MP)
Image.MAX_IMAGE_PIXELS = None

_IMAGE_MIME_MAP: dict[str, str] = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".webp": "image/webp",
    ".gif": "image/gif",
    ".bmp": "image/bmp",
    ".avif": "image/avif",
    ".tif": "image/tiff",
    ".tiff": "image/tiff",
    ".heic": "image/heic",
}
_BROWSER_NATIVE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp", ".avif"}

from backend.api.jobs import JobManager
from backend.memory_guard import get_process_memory_mb, trim_process_memory
from backend.config import (
    DATA_DIR,
    WEB_DIST_DIR,
    detect_hardware_info,
    get_project_dir,
    load_config,
    resolve_engine_device,
    update_config,
)
from backend.pipeline.ai_engine import (
    SigLIP2Engine,
    compute_cluster_member_similarities,
    find_similar_clusters,
    run_clustering_pipeline,
    run_embed_pipeline,
    run_fused_ai_pipeline,
    run_nsfw3d_pipeline,
    run_ocr_pipeline,
    run_siglip_zero_shot_tagging,
    run_wd14_pipeline,
)
from backend.pipeline.category_trainer import (
    get_category_calibration_samples,
    get_category_trainer_status,
    train_and_apply_category_classifier,
)
from backend.pipeline.compressor import (
    CompressOptions,
    backfill_compressed_marks,
    evaluate_and_compress_one,
    preview_compress_sample,
    restore_compressed_extensions_batch,
    run_compress_batch_pipeline,
    undo_compress_batch,
)
from backend.pipeline.embedded_inspector import (
    extract_embedded_video_slice,
    extract_hdr_gainmap_bytes,
    inspect_embedded_media,
)
from backend.pipeline.exporter import (
    export_kept_images,
    quarantine_trash_images,
    restore_exported_batch,
    undo_quarantine_batch,
)
from backend.pipeline.models_registry import download_model, is_model_ready, list_models_status
from backend.pipeline.ntqq import auto_detect_ntqq_dirs, browse_remote_dirs
from backend.pipeline.video_pairing import VIDEO_MIME_MAP, pair_images_with_videos
from backend.pipeline.nsfw_trainer import (
    get_calibration_samples,
    get_nsfw_trainer_status,
    train_and_apply_nsfw_model,
)
from backend.pipeline.sample_search import apply_feature_model_to_library, run_sample_search
from backend.pipeline.scanner import (
    run_dedup_grouping,
    run_prune_missing_pipeline,
    run_rebuild_thumbs_pipeline,
    run_scan_pipeline,
)
from backend.storage.database import Database
from backend.storage.thumb_store import ThumbStore
from backend.storage.vector_store import VectorStore


def _safe_rmtree_contents(target_dir: Path) -> None:
    """Windows-safe removal of all files/subdirs inside a project directory (with brief retry)."""
    for attempt in range(4):
        err: Exception | None = None
        for child in list(target_dir.iterdir()):
            try:
                if child.is_dir():
                    shutil.rmtree(child)
                else:
                    child.unlink(missing_ok=True)
            except Exception as exc:
                err = exc
        if err is None:
            return
        gc.collect()
        time.sleep(0.08 * (attempt + 1))
    # Final attempt raising any persistent error
    for child in list(target_dir.iterdir()):
        if child.is_dir():
            shutil.rmtree(child)
        else:
            child.unlink(missing_ok=True)


def _load_or_create_library_uid(project_dir: Path, *, force_new: bool = False) -> str:
    """Return a unique per-library/per-reset cache key so browser caches never mix thumbnails across libraries."""
    uid_file = project_dir / ".library_uid"
    if not force_new and uid_file.exists():
        try:
            existing = uid_file.read_text(encoding="utf-8").strip()
            if existing:
                return existing
        except Exception:
            pass
    uid = uuid.uuid4().hex[:12]
    try:
        uid_file.write_text(uid, encoding="utf-8")
    except Exception:
        pass
    return uid


class AppContext:
    """Holds active project storage handles and background job manager with safe atomic swapping."""

    def __init__(self) -> None:
        self.db: Database | None = None
        self.jobs = JobManager(on_job_finished=lambda: trim_process_memory(self.db, clear_caches_cb=_clear_compare_blobs))
        self._lock = threading.RLock()
        self._req_cond = threading.Condition(self._lock)
        self._active_requests = 0
        self._switching = False
        self.pinned_project: str = os.environ.get("QQVAULT_PROJECT", "").strip()
        self.project_name: str = ""
        self.project_dir: Path = get_project_dir(self.pinned_project or None)
        self.library_uid: str = ""
        self.thumbs: ThumbStore | None = None
        self.vectors: VectorStore | None = None
        self.switch_project(self.pinned_project or load_config().active_project)

    def rotate_library_uid(self) -> str:
        with self._lock:
            self.library_uid = _load_or_create_library_uid(self.project_dir, force_new=True)
            return self.library_uid

    def try_enter_request(self) -> bool:
        with self._req_cond:
            if self._switching:
                return False
            self._active_requests += 1
            return True

    def leave_request(self) -> None:
        with self._req_cond:
            self._active_requests = max(0, self._active_requests - 1)
            if self._active_requests == 0:
                self._req_cond.notify_all()

    def _begin_exclusive(self) -> None:
        """Pause new incoming API requests and wait for all other in-flight requests to finish."""
        with self._req_cond:
            while self._switching:
                self._req_cond.wait(timeout=0.05)
            self._switching = True
            # Exclude the current request itself (if entered via HTTP middleware)
            deadline = time.time() + 10.0
            while self._active_requests > 1 and time.time() < deadline:
                self._req_cond.wait(timeout=0.05)

    def _end_exclusive(self) -> None:
        with self._req_cond:
            self._switching = False
            self._req_cond.notify_all()

    @staticmethod
    def _close_handle_triplet(
        db: Database | None, thumbs: ThumbStore | None, vectors: VectorStore | None
    ) -> None:
        if db is not None:
            db.close()
        if thumbs is not None:
            thumbs.close()
        if vectors is not None:
            vectors.close()
        gc.collect()

    @staticmethod
    def _create_handle_triplet(project_dir: Path) -> tuple[Database, ThumbStore, VectorStore]:
        project_dir.mkdir(parents=True, exist_ok=True)
        return (
            Database(project_dir / "metadata.db"),
            ThumbStore(project_dir / "thumbs.lmdb"),
            VectorStore(project_dir / "vectors"),
        )

    def switch_project(self, project_name: str) -> None:
        if self.jobs.is_running():
            raise RuntimeError("请先等待或停止当前后台任务再切换图库")
        clean = (project_name or "").strip()
        if not clean:
            raise ValueError("图库名称不能为空")

        target_dir = get_project_dir(clean)
        if self.db is not None and target_dir.name == self.project_name:
            return

        self._begin_exclusive()
        try:
            # Open new handles first so self.db/thumbs/vectors are never left None on error
            new_db, new_thumbs, new_vectors = self._create_handle_triplet(target_dir)
            old_db, old_thumbs, old_vectors = self.db, self.thumbs, self.vectors
            self.project_dir = target_dir
            self.project_name = target_dir.name
            self.library_uid = _load_or_create_library_uid(target_dir)
            self.db = new_db
            self.thumbs = new_thumbs
            self.vectors = new_vectors
            self._close_handle_triplet(old_db, old_thumbs, old_vectors)
            # Silently backfill pre-compression marks & orig sizes from existing compress_batch manifests
            try:
                qdir = load_config().default_quarantine_dir
                backfill_compressed_marks(new_db, extra_backup_dirs=[qdir] if qdir else None)
            except Exception:
                pass
            # In multi-instance --project mode, don't overwrite shared global active_project
            if not self.pinned_project:
                update_config({"active_project": self.project_name})
        finally:
            self._end_exclusive()

    def reset_current_project(self) -> None:
        if self.jobs.is_running():
            raise RuntimeError("请先等待或停止当前后台任务再清空图库")
        self._begin_exclusive()
        try:
            cur_dir = self.project_dir
            old_db, old_thumbs, old_vectors = self.db, self.thumbs, self.vectors
            self.db = None
            self.thumbs = None
            self.vectors = None
            self._close_handle_triplet(old_db, old_thumbs, old_vectors)
            try:
                _safe_rmtree_contents(cur_dir)
            finally:
                new_db, new_thumbs, new_vectors = self._create_handle_triplet(cur_dir)
                self.library_uid = _load_or_create_library_uid(cur_dir, force_new=True)
                self.db = new_db
                self.thumbs = new_thumbs
                self.vectors = new_vectors
        finally:
            self._end_exclusive()

    def delete_project(self, project_name: str) -> None:
        if self.jobs.is_running():
            raise RuntimeError("请先等待或停止当前后台任务再删除图库")
        proj_root = (DATA_DIR / "projects").resolve()
        safe = "".join(c if c.isalnum() or c in ("-", "_", ".") else "_" for c in project_name.strip())
        if not safe:
            raise ValueError("图库名称无效")
        if safe == self.project_name:
            raise RuntimeError("不能删除当前正在使用的图库，请先切换到其他图库或使用「清空当前库」")
        target = (proj_root / safe).resolve()
        if target.parent != proj_root or not target.exists():
            raise FileNotFoundError(f"图库不存在: {project_name}")
        shutil.rmtree(target)

    def ensure_ready(self) -> tuple[Database, ThumbStore, VectorStore]:
        with self._lock:
            assert self.db is not None and self.thumbs is not None and self.vectors is not None
            return self.db, self.thumbs, self.vectors


ctx = AppContext()
app = FastAPI(title="QQPicVault - 百万级 QQ 图片智能分类与精选清理系统", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _token_for_password(password: str) -> str:
    return hashlib.sha256(f"qqpicvault::{password}".encode("utf-8")).hexdigest()[:32]


@app.middleware("http")
async def remote_auth_middleware(request: Request, call_next):
    cfg = load_config()
    is_api = request.url.path.startswith("/api/")
    if cfg.access_password and is_api:
        if request.url.path not in ("/api/auth/status", "/api/auth/login"):
            expected = _token_for_password(cfg.access_password)
            got = request.headers.get("x-access-token") or request.cookies.get("qqvault_token") or request.query_params.get("token")
            if got != expected:
                return JSONResponse(status_code=401, content={"detail": "需要输入远程访问密码"})
    if is_api:
        while not ctx.try_enter_request():
            await asyncio.sleep(0.02)
        try:
            return await call_next(request)
        finally:
            ctx.leave_request()
    return await call_next(request)


# =====================================================================
# Request Schemas
# =====================================================================

class LoginReq(BaseModel):
    password: str


class NsfwPinReq(BaseModel):
    pin: str


class ConfigPatchReq(BaseModel):
    host: str | None = None
    port: int | None = None
    access_password: str | None = None
    nsfw_pin: str | None = None
    default_privacy_mode: bool | None = None
    device: str | None = None
    siglip_vision_use_gpu: bool | None = None
    siglip_text_use_gpu: bool | None = None
    dinov2_use_gpu: bool | None = None
    wd14_use_gpu: bool | None = None
    nsfw3d_use_gpu: bool | None = None
    ocr_use_gpu: bool | None = None
    batch_size_embed: int | None = None
    batch_size_tagger: int | None = None
    scan_workers: int | None = None
    thermal_throttle_ms: int | None = None
    tiny_dim_threshold: int | None = None
    tiny_size_threshold: int | None = None
    phash_hamming_threshold: int | None = None
    skip_ntqq_thumb_if_ori_exists: bool | None = None
    hf_mirror: str | None = None
    cluster_k_mode: str | None = None
    cluster_n_clusters: int | None = None
    cluster_target_size: int | None = None
    cluster_dino_weight: float | None = None
    cluster_size_weight: float | None = None
    cluster_time_weight: float | None = None
    cluster_merge_threshold: float | None = None
    cluster_merge_linkage: str | None = None
    cluster_min_member_sim: float | None = None
    cluster_within_category: bool | None = None
    cluster_skip_junk_tiny: bool | None = None
    cluster_only_unreviewed: bool | None = None
    cluster_kmeans_n_init: int | None = None
    default_sfw_export_dir: str | None = None
    default_nsfw_export_dir: str | None = None
    default_quarantine_dir: str | None = None


class ScanReq(BaseModel):
    root_dirs: list[str] = Field(min_length=1)


class ImageQueryReq(BaseModel):
    page: int = 1
    page_size: int = 80
    user_status: str | None = None
    categories: list[str] | None = None
    nsfw_ratings: list[str] | None = None
    nsfw_mediums: list[str] | None = None
    include_tags: list[str] | None = None
    include_tags_mode: str = "AND"
    exclude_tags: list[str] | None = None
    min_size: int | None = None
    max_size: int | None = None
    min_info: float | None = None
    max_info: float | None = None
    min_waste: float | None = None
    max_waste: float | None = None
    min_aesthetic: float | None = None
    max_aesthetic: float | None = None
    min_dim: int | None = None
    max_dim: int | None = None
    min_width: int | None = None
    max_width: int | None = None
    min_height: int | None = None
    max_height: int | None = None
    min_aspect: float | None = None
    max_aspect: float | None = None
    orientation: str | None = None
    mtime_from: float | None = None
    mtime_to: float | None = None
    min_dup_count: int | None = None
    rel_month: str | None = None
    cluster_id: int | None = None
    dup_group_id: int | None = None
    primary_only: bool = False
    only_duplicates: bool = False
    only_extra_duplicates: bool = False
    only_corrupted: bool = False
    is_animated: bool | None = None
    formats: list[str] | None = None
    ext_mismatch: bool = False
    compress_mode: str | None = None  # all | compressed | uncompressed
    video_pair_mode: str | None = None  # all | paired | orphan_cover | none
    ocr_query: str | None = None
    semantic_query: str | None = None
    semantic_top_k: int = 600
    preset: str | None = None
    sort_by: str = "id"
    sort_dir: str = "desc"


class BatchStatusReq(BaseModel):
    image_ids: list[int]
    status: str


class BatchFilterStatusReq(BaseModel):
    status: str
    cluster_id: int | None = None
    dup_group_id: int | None = None
    preset: str | None = None
    keep_primary_in_dup: bool = True


class BatchTagReq(BaseModel):
    image_ids: list[int]
    tag_name: str
    zh_name: str = ""
    action: str = "add"  # add | remove


class CustomZeroShotTagReq(BaseModel):
    tag_name: str
    zh_name: str
    prompt: str
    threshold_z: float = 1.6


class SampleProjectCreateReq(BaseModel):
    name: str
    description: str = ""
    target_tag: str = ""


class SampleItemPatchReq(BaseModel):
    crop_box: list[float] | None = None
    use_fg_mask: bool | None = None


class SampleSearchReq(BaseModel):
    top_k: int = 600
    use_active_learning: bool = True
    text_query: str = ""
    queue_mode: str = "top"  # top | uncertain | labeled
    reg_c: float = 0.5
    full_library_scan: bool = True
    use_geometry: bool = False
    geom_weight: float = 0.30
    use_mtime: bool = False
    time_weight: float = 0.25


class SampleLabelReq(BaseModel):
    image_id: int
    label: int  # +1 positive, -1 hard negative, 0 clear


class BatchSampleLabelReq(BaseModel):
    image_ids: list[int] = Field(min_length=1)
    label: int  # +1 positive, -1 hard negative, 0 clear


class SampleApplyReq(BaseModel):
    image_ids: list[int]
    mark_keep: bool = True
    target_status: str | None = None  # keep | trash | unreviewed | none
    add_tag: bool = True
    tag_name: str = ""


class SampleApplyAllReq(BaseModel):
    min_score: float = 0.65
    target_status: str = "none"  # none | keep | trash | unreviewed
    add_tag: bool = True
    tag_name: str = ""
    reg_c: float = 0.5
    use_geometry: bool = False
    geom_weight: float = 0.30
    use_mtime: bool = False
    time_weight: float = 0.25
    include_labeled_pos: bool = True
    exclude_labeled_neg: bool = True


class PipelineScopeReq(BaseModel):
    scope: str = "default"
    n_clusters: int | None = None
    use_gpu: bool | None = None


class ClusterPipelineReq(BaseModel):
    k_mode: str | None = None
    n_clusters: int | None = None
    target_cluster_size: int | None = None
    dino_weight: float | None = None
    size_weight: float | None = None
    time_weight: float | None = None
    merge_threshold: float | None = None
    merge_linkage: str | None = None
    min_member_sim: float | None = None
    within_category: bool | None = None
    skip_junk_tiny: bool | None = None
    only_unreviewed: bool | None = None
    kmeans_n_init: int | None = None
    save_as_default: bool = True


class MergeClustersReq(BaseModel):
    target_cluster_id: int
    source_cluster_ids: list[int] = Field(min_length=1)


class SubsetClusterReq(BaseModel):
    image_ids: list[int] | None = None
    gallery_filter: dict[str, Any] | None = None
    k_mode: str = "target_size"  # target_size | fixed | auto
    n_clusters: int | None = None
    target_cluster_size: int = Field(default=12, ge=2, le=500)
    dino_weight: float | None = None
    size_weight: float | None = None
    time_weight: float | None = None
    merge_threshold: float | None = None
    merge_linkage: str | None = None
    min_member_sim: float | None = None
    within_category: bool = False
    kmeans_n_init: int = Field(default=3, ge=1, le=10)


class ManualNsfwLabelReq(BaseModel):
    image_ids: list[int] = Field(min_length=1)
    rating: str  # general | sensitive | questionable | explicit | clear
    medium: str | None = None


class ManualCategoryLabelReq(BaseModel):
    image_ids: list[int] = Field(min_length=1)
    category: str  # photo | anime_art | cg_3d | screenshot_chat | screenshot_doc | game | meme | ad_promo | junk_tiny | clear


class ClusterCategoryReq(BaseModel):
    category: str


class ClusterRemoveImagesReq(BaseModel):
    image_ids: list[int] = Field(min_length=1)
    create_new_cluster: bool = False


class CategoryTrainReq(BaseModel):
    reg_c: float = 1.0
    scope: str = "trained_classes_only"  # trained_classes_only | all
    min_confidence: float = 0.50
    use_geometry: bool = True
    geom_weight: float = 0.35
    use_mtime: bool = False
    time_weight: float = 0.25
    preserve_manual: bool = True
    preserve_junk_tiny: bool = True
    preserve_animated_meme: bool = True
    apply_to_library: bool = True


class BatchCategoryFilterReq(BaseModel):
    category: str
    target_status: str | None = None  # optional: none | keep | trash | unreviewed
    user_status: str | None = None
    categories: list[str] | None = None
    nsfw_ratings: list[str] | None = None
    nsfw_mediums: list[str] | None = None
    include_tags: list[str] | None = None
    include_tags_mode: str = "AND"
    exclude_tags: list[str] | None = None
    min_size: int | None = None
    max_size: int | None = None
    min_info: float | None = None
    max_info: float | None = None
    min_aesthetic: float | None = None
    min_dim: int | None = None
    max_dim: int | None = None
    min_width: int | None = None
    max_width: int | None = None
    min_height: int | None = None
    max_height: int | None = None
    min_aspect: float | None = None
    max_aspect: float | None = None
    orientation: str | None = None
    mtime_from: float | None = None
    mtime_to: float | None = None
    min_dup_count: int | None = None
    cluster_id: int | None = None
    dup_group_id: int | None = None
    primary_only: bool = False
    only_duplicates: bool = False
    only_extra_duplicates: bool = False
    is_animated: bool | None = None
    formats: list[str] | None = None
    ext_mismatch: bool = False
    preset: str | None = None
    compress_mode: str | None = None
    video_pair_mode: str | None = None
    ocr_query: str | None = None


class NsfwSamplesReq(BaseModel):
    mode: str = "uncertain"
    limit: int = Field(default=36, ge=4, le=120)
    offset: int = Field(default=0, ge=0)
    shuffle: bool = False
    exclude_ids: list[int] = Field(default_factory=list)


class NsfwTrainReq(BaseModel):
    reg_c: float = 0.5
    sens_threshold: float = 0.45
    quest_threshold: float = 0.55
    exp_threshold: float = 0.65
    preserve_manual: bool = True
    only_unreviewed: bool = False
    protect_docs_screenshots: bool = True
    apply_to_library: bool = True


class FusedPipelineReq(BaseModel):
    enable_embed: bool = True
    enable_wd14: bool = True
    enable_nsfw3d: bool = True
    enable_cluster: bool = True
    enable_ocr: bool = False
    skip_junk_tiny: bool = True


class ExportKeepReq(BaseModel):
    sfw_dir: str
    nsfw_dir: str = ""
    transfer_mode: str = "hardlink"
    include_status: str = "keep"
    write_tag_txt: bool = False
    write_eagle_json: bool = False
    separate_nsfw: bool = False
    only_primary_dup: bool = True
    include_paired_videos: bool = True


class QuarantineReq(BaseModel):
    quarantine_dir: str
    dry_run: bool = True
    include_paired_videos: bool = True


class UndoReq(BaseModel):
    manifest_path: str
    history_id: int | None = None


class CompressReq(BaseModel):
    backup_dir: str = ""
    min_size_mb: float = Field(default=2.0, ge=0.0, le=200.0)
    target_format: str = "webp"  # webp | jpeg | keep_format | webp_lossless | lossless_to_webp | lossless_only_webp
    keep_extension: bool = False
    min_ssim: float = Field(default=0.985, ge=0.90, le=1.0)
    min_psnr: float = Field(default=38.0, ge=25.0, le=60.0)
    min_saving_ratio: float = Field(default=0.20, ge=0.05, le=0.90)
    max_long_edge: int = Field(default=0, ge=0, le=16384)
    protect_long_strips: bool = True
    skip_ai_meta: bool = True
    skip_compressed: bool = True
    allow_lossless_fallback: bool = True
    compress_animated_gif: bool = False
    allow_strip_motion_photo: bool = False
    allow_strip_hdr_gainmap: bool = False
    tag_hard_to_compress: bool = True
    speed_preset: str = "fast"  # fast | balanced
    user_statuses: list[str] | None = None
    categories: list[str] | None = None
    image_ids: list[int] | None = None
    gallery_filter: dict[str, Any] | None = None
    min_dim: int = Field(default=0, ge=0, le=20000)
    sample_limit: int = Field(default=20, ge=4, le=60)


class CompressBackfillReq(BaseModel):
    backup_dir: str = ""


class RestoreExtReq(BaseModel):
    manifest_path: str = ""  # empty -> restore across all recorded compress batches in export_history
    history_id: int | None = None


class CompressCompareReq(BaseModel):
    image_id: int
    target_format: str = "webp"  # webp | jpeg | keep_format | webp_lossless | lossless_to_webp | lossless_only_webp
    keep_extension: bool = False
    min_ssim: float = Field(default=0.985, ge=0.90, le=1.0)
    min_psnr: float = Field(default=38.0, ge=25.0, le=60.0)
    min_saving_ratio: float = Field(default=0.20, ge=0.05, le=0.90)
    max_long_edge: int = Field(default=0, ge=0, le=16384)
    protect_long_strips: bool = True
    skip_ai_meta: bool = True
    skip_compressed: bool = True
    allow_lossless_fallback: bool = True
    compress_animated_gif: bool = False
    allow_strip_motion_photo: bool = False
    allow_strip_hdr_gainmap: bool = False
    speed_preset: str = "fast"  # fast | balanced


_COMPARE_BLOB_LOCK = threading.Lock()
_COMPARE_BLOB_CACHE: OrderedDict[str, tuple[bytes, str]] = OrderedDict()
_COMPARE_BLOB_MAX = 6
_COMPARE_BLOB_MAX_BYTES = 32 * 1024 * 1024  # 32 MB total byte budget


def _clear_compare_blobs() -> None:
    with _COMPARE_BLOB_LOCK:
        _COMPARE_BLOB_CACHE.clear()


def _put_compare_blob(data: bytes, media_type: str) -> str:
    tok = uuid.uuid4().hex
    with _COMPARE_BLOB_LOCK:
        _COMPARE_BLOB_CACHE[tok] = (data, media_type)
        _COMPARE_BLOB_CACHE.move_to_end(tok)
        total_b = sum(len(v[0]) for v in _COMPARE_BLOB_CACHE.values())
        while len(_COMPARE_BLOB_CACHE) > _COMPARE_BLOB_MAX or (
            len(_COMPARE_BLOB_CACHE) > 1 and total_b > _COMPARE_BLOB_MAX_BYTES
        ):
            _, evicted = _COMPARE_BLOB_CACHE.popitem(last=False)
            total_b -= len(evicted[0])
    return tok


# =====================================================================
# Auth & System Endpoints
# =====================================================================

@app.get("/api/auth/status")
def auth_status(request: Request) -> dict[str, Any]:
    cfg = load_config()
    required = bool(cfg.access_password)
    authed = True
    if required:
        expected = _token_for_password(cfg.access_password)
        got = request.headers.get("x-access-token") or request.cookies.get("qqvault_token")
        authed = got == expected
    return {
        "auth_required": required,
        "authenticated": authed,
        "nsfw_pin_required": bool(cfg.nsfw_pin),
        "default_privacy_mode": cfg.default_privacy_mode,
        "active_project": ctx.project_name,
        "library_uid": ctx.library_uid,
    }


@app.post("/api/auth/login")
def auth_login(req: LoginReq, response: Response) -> dict[str, Any]:
    cfg = load_config()
    if cfg.access_password and req.password != cfg.access_password:
        raise HTTPException(status_code=401, detail="访问密码错误")
    token = _token_for_password(cfg.access_password) if cfg.access_password else ""
    if token:
        response.set_cookie("qqvault_token", token, httponly=False, samesite="lax", max_age=86400 * 30)
    return {"ok": True, "token": token}


@app.post("/api/auth/verify-nsfw-pin")
def verify_nsfw_pin(req: NsfwPinReq) -> dict[str, Any]:
    cfg = load_config()
    if cfg.nsfw_pin and req.pin != cfg.nsfw_pin:
        raise HTTPException(status_code=403, detail="私密专区口令错误")
    return {"ok": True}


@app.get("/api/system/info")
def system_info() -> dict[str, Any]:
    _, thumbs, vectors = ctx.ensure_ready()
    cfg = load_config()
    proj_root = DATA_DIR / "projects"
    projects = sorted(
        [p.name for p in proj_root.iterdir() if p.is_dir() and not p.name.startswith("_e2e_test_")],
        key=lambda n: (0 if n == "default" else 1, n.lower()),
    ) if proj_root.exists() else [ctx.project_name]
    if ctx.project_name not in projects:
        projects.insert(0, ctx.project_name)
    return {
        "hardware": detect_hardware_info(),
        "config": cfg.model_dump(),
        "active_project": ctx.project_name,
        "library_uid": ctx.library_uid,
        "pinned_project": bool(ctx.pinned_project),
        "projects": projects,
        "storage": {
            "project_dir": str(ctx.project_dir),
            "thumbs": thumbs.stats(),
            "vectors": vectors.stats(),
        },
        "memory": get_process_memory_mb(),
        "models_ready": {m["id"]: m["ready"] for m in list_models_status()},
    }


@app.post("/api/system/trim-memory")
def api_trim_memory() -> dict[str, Any]:
    """Reclaim dead SQLite thread connections, shrink caches, run GC, and trim OS working set."""
    res = trim_process_memory(ctx.db, clear_caches_cb=_clear_compare_blobs, trim_working_set=True)
    return {"ok": True, **res}


@app.post("/api/system/config")
def save_system_config(req: ConfigPatchReq) -> dict[str, Any]:
    cfg = update_config(req.model_dump(exclude_none=True))
    return {"ok": True, "config": cfg.model_dump()}


@app.post("/api/system/projects/{project_name}")
def switch_project(project_name: str) -> dict[str, Any]:
    try:
        ctx.switch_project(project_name)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return {"ok": True, "active_project": ctx.project_name, "library_uid": ctx.library_uid}


@app.post("/api/system/projects/{project_name}/reset")
def reset_project(project_name: str) -> dict[str, Any]:
    if project_name != ctx.project_name:
        raise HTTPException(status_code=400, detail="请先切换到目标图库后再执行清空操作")
    try:
        ctx.reset_current_project()
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return {
        "ok": True,
        "active_project": ctx.project_name,
        "library_uid": ctx.library_uid,
        "message": f"图库「{ctx.project_name}」已清空重置",
    }


@app.delete("/api/system/projects/{project_name}")
def delete_project_api(project_name: str) -> dict[str, Any]:
    try:
        ctx.delete_project(project_name)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return {"ok": True, "deleted": project_name}


@app.get("/api/system/ntqq-dirs")
def get_ntqq_dirs() -> dict[str, Any]:
    return {"dirs": auto_detect_ntqq_dirs()}


@app.get("/api/system/browse-dirs")
def get_browse_dirs(path: str = Query(default="")) -> dict[str, Any]:
    return browse_remote_dirs(path)


# =====================================================================
# Dashboard & Gallery Endpoints
# =====================================================================

@app.get("/api/dashboard")
def get_dashboard() -> dict[str, Any]:
    db, thumbs, vectors = ctx.ensure_ready()
    data = db.get_dashboard_stats()
    data["storage"] = {"thumbs": thumbs.stats(), "vectors": vectors.stats()}
    data["job"] = ctx.jobs.status()
    return data


@app.post("/api/images/query")
def query_images(req: ImageQueryReq) -> dict[str, Any]:
    db, _, vectors = ctx.ensure_ready()
    candidate_scores: dict[int, float] | None = None
    cluster_sim_scores: dict[int, float] | None = None
    sort_by = req.sort_by

    if req.semantic_query and req.semantic_query.strip():
        if vectors.count == 0 or not is_model_ready("siglip2"):
            raise HTTPException(
                status_code=400,
                detail="开放语义搜图需要先下载 SigLIP 2 模型并完成特征提取（也可使用标签筛选或 OCR 搜字）",
            )
        cfg = load_config()
        text_dev = resolve_engine_device(cfg, cfg.siglip_text_use_gpu)
        siglip = SigLIP2Engine(device=text_dev, text_device=text_dev, load_vision=False, load_text=True)
        try:
            q_vec = siglip.encode_texts([req.semantic_query.strip()])[0]
        finally:
            siglip.close()
            trim_process_memory(db, trim_working_set=True)
        candidate_scores = vectors.search_siglip(q_vec, top_k=req.semantic_top_k)
        if sort_by == "id":
            sort_by = "score"

    if req.cluster_id is not None and req.cluster_id >= 0 and sort_by == "cluster_sim":
        cfg = load_config()
        cluster_sim_scores = compute_cluster_member_similarities(
            db, vectors, req.cluster_id, dino_weight=cfg.cluster_dino_weight
        )

    return db.query_images(
        page=req.page,
        page_size=max(1, min(req.page_size, 2000)),
        user_status=req.user_status,
        categories=req.categories,
        nsfw_ratings=req.nsfw_ratings,
        nsfw_mediums=req.nsfw_mediums,
        include_tags=req.include_tags,
        include_tags_mode=req.include_tags_mode,
        exclude_tags=req.exclude_tags,
        min_size=req.min_size,
        max_size=req.max_size,
        min_info=req.min_info,
        max_info=req.max_info,
        min_waste=req.min_waste,
        max_waste=req.max_waste,
        min_aesthetic=req.min_aesthetic,
        max_aesthetic=req.max_aesthetic,
        min_dim=req.min_dim,
        max_dim=req.max_dim,
        min_width=req.min_width,
        max_width=req.max_width,
        min_height=req.min_height,
        max_height=req.max_height,
        min_aspect=req.min_aspect,
        max_aspect=req.max_aspect,
        orientation=req.orientation,
        mtime_from=req.mtime_from,
        mtime_to=req.mtime_to,
        min_dup_count=req.min_dup_count,
        rel_month=req.rel_month,
        cluster_id=req.cluster_id,
        dup_group_id=req.dup_group_id,
        primary_only=req.primary_only,
        only_duplicates=req.only_duplicates,
        only_extra_duplicates=req.only_extra_duplicates,
        only_corrupted=req.only_corrupted,
        is_animated=req.is_animated,
        formats=req.formats,
        ext_mismatch=req.ext_mismatch,
        compress_mode=req.compress_mode,
        video_pair_mode=req.video_pair_mode,
        ocr_query=req.ocr_query,
        preset=req.preset,
        candidate_scores=candidate_scores,
        cluster_sim_scores=cluster_sim_scores,
        sort_by=sort_by,
        sort_dir=req.sort_dir,
    )


@app.get("/api/images/{image_id}")
def get_image(image_id: int) -> dict[str, Any]:
    db, _, _ = ctx.ensure_ready()
    detail = db.get_image_detail(image_id)
    if not detail:
        raise HTTPException(status_code=404, detail="图片不存在")
    return detail


@app.get("/api/images/{image_id}/thumb")
def get_image_thumb(image_id: int, lib: str = Query(default="")) -> Response:
    db, thumbs, _ = ctx.ensure_ready()
    data = thumbs.get(image_id)
    if not data:
        # Lazily regenerate thumbnail if missing from LMDB while file still exists on disk
        detail = db.get_image_detail(image_id)
        if detail:
            src = Path(detail["path"])
            if src.exists():
                try:
                    raw = src.read_bytes()
                    cfg = load_config()
                    with Image.open(io.BytesIO(raw)) as im:
                        im.seek(0)
                        if max(im.size) >= cfg.thumb_max_side * 2:
                            try:
                                im.draft("RGB", (cfg.thumb_max_side * 2, cfg.thumb_max_side * 2))
                            except Exception:
                                pass
                        transposed = ImageOps.exif_transpose(im)
                        rgb: Image.Image | None = None
                        try:
                            rgb = transposed.convert("RGB")
                            rgb.thumbnail((cfg.thumb_max_side, cfg.thumb_max_side), Image.Resampling.LANCZOS)
                            buf = io.BytesIO()
                            rgb.save(buf, format="WEBP", quality=cfg.thumb_quality, method=4)
                            data = buf.getvalue()
                        finally:
                            if rgb is not None:
                                try:
                                    rgb.close()
                                except Exception:
                                    pass
                            if transposed is not im:
                                try:
                                    transposed.close()
                                except Exception:
                                    pass
                    raw = b""
                    if data:
                        thumbs.put(image_id, data)
                except Exception:
                    data = None
    if not data:
        raise HTTPException(status_code=404, detail="缩略图不存在")
    cur_uid = ctx.library_uid
    headers = (
        {"Cache-Control": "private, max-age=86400", "ETag": f'"{cur_uid}-{image_id}"'}
        if (lib and lib == cur_uid)
        else {"Cache-Control": "no-store, no-cache, must-revalidate"}
    )
    return Response(
        content=data,
        media_type="image/webp",
        headers=headers,
    )


@app.get("/api/images/{image_id}/preview")
def get_image_preview(
    image_id: int,
    max_side: int = Query(default=1600, ge=256, le=8192),
    lib: str = Query(default=""),
) -> Response:
    """Bandwidth-friendly WebP/JPEG preview for lightbox viewing (preserves readability of long screenshots)."""
    db, thumbs, _ = ctx.ensure_ready()
    detail = db.get_image_detail(image_id)
    if not detail:
        raise HTTPException(status_code=404, detail="图片不存在")
    src = Path(detail["path"])
    if not src.exists():
        # Fall back to cached LMDB thumb
        t = thumbs.get(image_id)
        if t:
            return Response(content=t, media_type="image/webp", headers={"Cache-Control": "no-store"})
        raise HTTPException(status_code=404, detail="原图文件已不存在")

    # Serve real animated GIF/WebP/APNG directly up to 64MB (zero-copy stream) so disguised-.jpg GIFs auto-play!
    ext_a = (detail.get("real_ext") or src.suffix or "").lower()
    if not ext_a.startswith("."):
        ext_a = "." + ext_a
    if (
        (detail.get("is_animated") or ext_a == ".gif")
        and ext_a in (".gif", ".webp", ".png", ".apng", ".avif")
        and detail.get("file_size", 0) <= 64 * 1024 * 1024
    ):
        mt = _IMAGE_MIME_MAP.get(ext_a) or mimetypes.guess_type("x" + ext_a)[0] or "image/gif"
        return FileResponse(
            src,
            media_type=mt,
            content_disposition_type="inline",
            headers={"Cache-Control": "no-store, no-cache, must-revalidate"},
        )

    raw = b""
    try:
        raw = src.read_bytes()
        with Image.open(io.BytesIO(raw)) as im:
            im.seek(0)
            w0, h0 = im.size
            ar0 = w0 / max(1, h0)
            if 0.35 <= ar0 <= 2.85 and max(w0, h0) >= max_side * 2:
                try:
                    im.draft("RGB", (max_side * 2, max_side * 2))
                except Exception:
                    pass
            transposed = ImageOps.exif_transpose(im)
            rgb: Image.Image | None = None
            try:
                rgb = transposed.convert("RGB")
                raw = b""
                w, h = rgb.size
                # For ultra-long vertical/horizontal strips (e.g. 1080x18000 phone chat screenshots),
                # constrain the short side instead of crushing it into an unreadable 90px sliver!
                ar = w / max(1, h)
                if ar < 0.35 or ar > 2.85:
                    short_cap = min(max_side, 1400)
                    long_cap = 12000  # safely inside Chromium 16384px texture & WebP 16383px limits
                    short_side = min(w, h)
                    long_side = max(w, h)
                    scale = min(1.0, short_cap / max(1, short_side), long_cap / max(1, long_side))
                    if scale < 0.999:
                        resized = rgb.resize(
                            (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
                            Image.Resampling.LANCZOS,
                        )
                        rgb.close()
                        rgb = resized
                elif max(w, h) > max_side:
                    rgb.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)

                buf = io.BytesIO()
                media_type = "image/webp"
                # WebP hard limit is 16383px per side; fall back to JPEG if huge or WebP encode fails
                if max(rgb.size) <= 16000:
                    try:
                        rgb.save(buf, format="WEBP", quality=86, method=4)
                    except Exception:
                        buf = io.BytesIO()
                        rgb.save(buf, format="JPEG", quality=90, optimize=False)
                        media_type = "image/jpeg"
                else:
                    rgb.save(buf, format="JPEG", quality=90, optimize=False)
                    media_type = "image/jpeg"

                cur_uid = ctx.library_uid
                headers = (
                    {"Cache-Control": "private, max-age=3600", "ETag": f'"{cur_uid}-p-{image_id}-{max_side}"'}
                    if (lib and lib == cur_uid)
                    else {"Cache-Control": "no-store, no-cache, must-revalidate"}
                )
                return Response(
                    content=buf.getvalue(),
                    media_type=media_type,
                    headers=headers,
                )
            finally:
                if rgb is not None:
                    try:
                        rgb.close()
                    except Exception:
                        pass
                if transposed is not im:
                    try:
                        transposed.close()
                    except Exception:
                        pass
    except Exception:
        t = thumbs.get(image_id)
        if t:
            return Response(content=t, media_type="image/webp", headers={"Cache-Control": "no-store"})
        raise HTTPException(status_code=500, detail="解码预览图失败")
    finally:
        raw = b""


@app.get("/api/images/{image_id}/original")
def get_image_original(
    image_id: int,
    download: bool = Query(default=False),
    compat: bool = Query(default=False),
    lib: str = Query(default=""),
) -> Response:
    """
    Serve the original image inline (for Lightbox 1:1 inspection & New Tab viewing),
    or as attachment when `download=true`. Automatically transcodes non-browser formats
    (.tif/.heic) or oversized >12K compat fallback requests into high-res browser-safe RGB JPEG.
    """
    db, _, _ = ctx.ensure_ready()
    detail = db.get_image_detail(image_id)
    if not detail:
        raise HTTPException(status_code=404, detail="图片不存在")
    src = Path(detail["path"])
    if not src.exists():
        raise HTTPException(status_code=404, detail="原图文件不存在")
    ext = (detail.get("real_ext") or src.suffix or ".jpg").lower()
    if not ext.startswith("."):
        ext = "." + ext
    mt = _IMAGE_MIME_MAP.get(ext) or mimetypes.guess_type("file" + ext)[0] or "application/octet-stream"
    out_name = src.stem + ext

    if download:
        return FileResponse(src, media_type=mt, filename=out_name, content_disposition_type="attachment")

    # Non-browser native formats (TIFF/HEIC) or explicit high-res compat fallback (e.g. >16384px texture or CMYK)
    if compat or ext not in _BROWSER_NATIVE_EXTS:
        raw = b""
        try:
            raw = src.read_bytes()
            with Image.open(io.BytesIO(raw)) as im:
                im.seek(0)
                transposed = ImageOps.exif_transpose(im)
                rgb: Image.Image | None = None
                try:
                    rgb = transposed.convert("RGB")
                    raw = b""
                    # Keep full high-res up to 12000px per side (safely inside Chromium's 16384px GPU texture cap)
                    max_compat_side = 12000
                    if max(rgb.size) > max_compat_side:
                        rgb.thumbnail((max_compat_side, max_compat_side), Image.Resampling.LANCZOS)
                    buf = io.BytesIO()
                    rgb.save(buf, format="JPEG", quality=93, subsampling=0)
                    cur_uid = ctx.library_uid
                    headers = (
                        {"Cache-Control": "private, max-age=3600"}
                        if (lib and lib == cur_uid)
                        else {"Cache-Control": "no-store"}
                    )
                    return Response(content=buf.getvalue(), media_type="image/jpeg", headers=headers)
                finally:
                    if rgb is not None:
                        try:
                            rgb.close()
                        except Exception:
                            pass
                    if transposed is not im:
                        try:
                            transposed.close()
                        except Exception:
                            pass
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"高清兼容原图解码失败: {exc}") from exc
        finally:
            raw = b""

    cur_uid = ctx.library_uid
    headers = (
        {"Cache-Control": "private, max-age=3600"}
        if (lib and lib == cur_uid)
        else {"Cache-Control": "no-store"}
    )
    return FileResponse(
        src,
        media_type=mt,
        filename=out_name,
        content_disposition_type="inline",
        headers=headers,
    )


@app.get("/api/images/{image_id}/embedded-meta")
def get_image_embedded_meta(image_id: int) -> dict[str, Any]:
    """On-demand inspection of embedded Motion Photo MP4, HDR GainMap, AI generation prompt/workflow, and EXIF."""
    db, _, _ = ctx.ensure_ready()
    detail = db.get_image_detail(image_id)
    if not detail:
        raise HTTPException(status_code=404, detail="图片不存在")
    src = Path(detail["path"])
    if not src.is_file():
        raise HTTPException(status_code=404, detail="原图文件不存在")
    try:
        info = inspect_embedded_media(src)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"解析内嵌元数据失败: {exc}") from exc

    # Automatically sync discovered special media / AI tags into SQLite so user can filter them in Gallery!
    synced_tags: list[str] = []
    tags_to_add: list[tuple[str, str, str]] = []
    if info.get("motion_photo", {}).get("detected"):
        tags_to_add.append(("attr:motion_photo", "实况动态照", "attr"))
    if info.get("hdr_gainmap", {}).get("detected") or info.get("is_16bit_hdr"):
        tags_to_add.append(("attr:hdr_gainmap", "HDR增益图", "attr"))
    if info.get("ai_meta", {}).get("detected"):
        tags_to_add.append(("attr:ai_generated", "含AI绘图参数", "attr"))

    if tags_to_add:
        try:
            existing_names = {str(t.get("name") or "") for t in (detail.get("tags") or [])}
            missing_defs = [td for td in tags_to_add if td[0] not in existing_names]
            if missing_defs:
                tmap = db.ensure_tags(missing_defs)
                rows = [(int(image_id), tmap[td[0]], 1.0, "inspect") for td in missing_defs if td[0] in tmap]
                if rows:
                    db.upsert_image_tags(rows)
                    synced_tags = [td[0] for td in missing_defs]
            if info.get("ai_meta", {}).get("detected") and not int(detail.get("has_ai_meta") or 0):
                with db.write() as conn:
                    conn.execute("UPDATE images SET has_ai_meta = 1 WHERE id = ?", (int(image_id),))
        except Exception:
            pass

    info["synced_tags"] = synced_tags
    return info


@app.get("/api/images/{image_id}/embedded-video")
def get_image_embedded_video(
    image_id: int,
    request: Request,
    download: bool = Query(default=False),
) -> Response:
    """Stream (with HTTP Range seeking) or download the embedded MP4 video from a Motion Photo."""
    db, _, _ = ctx.ensure_ready()
    detail = db.get_image_detail(image_id)
    if not detail:
        raise HTTPException(status_code=404, detail="图片不存在")
    src = Path(detail["path"])
    if not src.is_file():
        raise HTTPException(status_code=404, detail="原图文件不存在")

    found = extract_embedded_video_slice(src)
    if not found:
        raise HTTPException(status_code=404, detail="该图片未包含内嵌实况视频 (MP4)")
    offset, size, _brand = found

    dl_name = f"{src.stem}_motion.mp4"
    encoded_name = urllib.parse.quote(dl_name)
    disp = f'attachment; filename="motion_{image_id}.mp4"; filename*=UTF-8\'\'{encoded_name}' if download else "inline"

    range_hdr = request.headers.get("range")
    if range_hdr and not download and range_hdr.lower().startswith("bytes="):
        spec = range_hdr[6:].split(",", 1)[0].strip()
        start_s, _, end_s = spec.partition("-")
        try:
            if start_s == "":
                suffix_len = int(end_s)
                start = max(0, size - suffix_len)
                end = size - 1
            else:
                start = max(0, int(start_s))
                end = min(size - 1, int(end_s)) if end_s else (size - 1)
        except ValueError:
            start, end = 0, size - 1
        if start >= size or start > end:
            return Response(status_code=416, headers={"Content-Range": f"bytes */{size}"})
        length = end - start + 1
        with open(src, "rb") as f:
            f.seek(offset + start)
            chunk = f.read(length)
        return Response(
            content=chunk,
            status_code=206,
            media_type="video/mp4",
            headers={
                "Content-Range": f"bytes {start}-{start + len(chunk) - 1}/{size}",
                "Accept-Ranges": "bytes",
                "Content-Length": str(len(chunk)),
                "Content-Disposition": disp,
                "Cache-Control": "private, max-age=3600",
            },
        )

    with open(src, "rb") as f:
        f.seek(offset)
        data = f.read(size)
    return Response(
        content=data,
        status_code=200,
        media_type="video/mp4",
        headers={
            "Accept-Ranges": "bytes",
            "Content-Length": str(len(data)),
            "Content-Disposition": disp,
            "Cache-Control": "private, max-age=3600",
        },
    )


@app.get("/api/images/{image_id}/hdr-gainmap")
def get_image_hdr_gainmap(
    image_id: int,
    download: bool = Query(default=False),
) -> Response:
    """Serve or download the embedded secondary HDR Gain Map JPEG image."""
    db, _, _ = ctx.ensure_ready()
    detail = db.get_image_detail(image_id)
    if not detail:
        raise HTTPException(status_code=404, detail="图片不存在")
    src = Path(detail["path"])
    if not src.is_file():
        raise HTTPException(status_code=404, detail="原图文件不存在")

    gm_bytes = extract_hdr_gainmap_bytes(src)
    if not gm_bytes:
        raise HTTPException(status_code=404, detail="该图片未包含可提取的独立 HDR 增益图帧")

    dl_name = f"{src.stem}_gainmap.jpg"
    encoded_name = urllib.parse.quote(dl_name)
    disp = f'attachment; filename="gainmap_{image_id}.jpg"; filename*=UTF-8\'\'{encoded_name}' if download else "inline"
    return Response(
        content=gm_bytes,
        media_type="image/jpeg",
        headers={
            "Content-Disposition": disp,
            "Cache-Control": "private, max-age=3600",
        },
    )


def _iter_file_range(path: Path, start: int, length: int, chunk_size: int = 1024 * 1024):
    with open(path, "rb") as f:
        f.seek(start)
        remaining = length
        while remaining > 0:
            data = f.read(min(chunk_size, remaining))
            if not data:
                break
            remaining -= len(data)
            yield data


@app.get("/api/images/{image_id}/paired-video")
def get_image_paired_video(
    image_id: int,
    request: Request,
    download: bool = Query(default=False),
) -> Response:
    """Stream (chunked HTTP Range 206, zero large RAM buffer) or download the paired original video file."""
    db, _, _ = ctx.ensure_ready()
    detail = db.get_image_detail(image_id)
    if not detail:
        raise HTTPException(status_code=404, detail="图片不存在")
    vp_str = str(detail.get("paired_video_path") or "")
    if not vp_str:
        raise HTTPException(status_code=404, detail="该图片没有关联的配对原视频")
    vpath = Path(vp_str)
    if not vpath.is_file():
        raise HTTPException(status_code=404, detail="配对原视频文件已不存在于磁盘")

    ext = vpath.suffix.lower()
    media_type = VIDEO_MIME_MAP.get(ext) or mimetypes.guess_type(vpath.name)[0] or "application/octet-stream"
    size = int(vpath.stat().st_size)
    encoded_name = urllib.parse.quote(vpath.name)
    disp = f'attachment; filename="video_{image_id}{ext or ".mp4"}"; filename*=UTF-8\'\'{encoded_name}' if download else "inline"

    range_hdr = request.headers.get("range")
    if range_hdr and not download and range_hdr.lower().startswith("bytes="):
        spec = range_hdr[6:].split(",", 1)[0].strip()
        start_s, _, end_s = spec.partition("-")
        try:
            if start_s == "":
                suffix_len = int(end_s)
                start = max(0, size - suffix_len)
                end = size - 1
            else:
                start = max(0, int(start_s))
                end = min(size - 1, int(end_s)) if end_s else (size - 1)
        except ValueError:
            start, end = 0, size - 1
        if start >= size or start > end:
            return Response(status_code=416, headers={"Content-Range": f"bytes */{size}"})
        length = end - start + 1
        return StreamingResponse(
            _iter_file_range(vpath, start, length),
            status_code=206,
            media_type=media_type,
            headers={
                "Content-Range": f"bytes {start}-{end}/{size}",
                "Accept-Ranges": "bytes",
                "Content-Length": str(length),
                "Content-Disposition": disp,
                "Cache-Control": "private, max-age=3600",
            },
        )

    return StreamingResponse(
        _iter_file_range(vpath, 0, size),
        status_code=200,
        media_type=media_type,
        headers={
            "Accept-Ranges": "bytes",
            "Content-Length": str(size),
            "Content-Disposition": disp,
            "Cache-Control": "private, max-age=3600",
        },
    )


@app.post("/api/videos/rescan-pairs")
def api_rescan_video_pairs() -> dict[str, Any]:
    """Scan existing image folders and sibling QQ Video/Ori folders to pair covers with original video files."""
    db, _, _ = ctx.ensure_ready()
    res = pair_images_with_videos(db)
    return {"ok": True, **res}


@app.post("/api/images/batch-status")
def api_batch_status(req: BatchStatusReq) -> dict[str, Any]:
    db, _, _ = ctx.ensure_ready()
    updated = db.batch_update_status(req.image_ids, req.status)
    return {"updated": updated}


@app.post("/api/images/batch-status-filter")
def api_batch_status_filter(req: BatchFilterStatusReq) -> dict[str, Any]:
    db, _, _ = ctx.ensure_ready()
    updated = db.batch_update_status_by_filter(
        status=req.status,
        cluster_id=req.cluster_id,
        dup_group_id=req.dup_group_id,
        preset=req.preset,
        keep_primary_in_dup=req.keep_primary_in_dup,
    )
    return {"updated": updated}


@app.post("/api/images/batch-tag")
def api_batch_tag(req: BatchTagReq) -> dict[str, Any]:
    db, _, _ = ctx.ensure_ready()
    raw = req.tag_name.strip().lstrip("#").strip()
    if not raw:
        raise HTTPException(status_code=400, detail="标签名不能为空")

    if req.action == "remove":
        # Match by exact name, user:<raw>, or zh_name (never create phantom tags on remove!)
        candidates = [raw]
        if ":" not in raw:
            candidates.append(f"user:{raw}")
        with db.write() as conn:
            ph_c = ",".join("?" * len(candidates))
            trows = conn.execute(
                f"SELECT id, name, zh_name FROM tags WHERE name IN ({ph_c}) OR zh_name = ?",
                [*candidates, raw],
            ).fetchall()
            if not trows:
                return {
                    "ok": True,
                    "action": "remove",
                    "count": len(req.image_ids),
                    "removed_links": 0,
                    "matched_tags": [],
                }
            tids = [int(r["id"]) for r in trows]
            matched_names = [str(r["zh_name"] or r["name"]) for r in trows]
            tph = ",".join("?" * len(tids))
            removed_links = 0
            for i in range(0, len(req.image_ids), 500):
                chunk = [int(x) for x in req.image_ids[i : i + 500]]
                iph = ",".join("?" * len(chunk))
                cur = conn.execute(
                    f"DELETE FROM image_tags WHERE tag_id IN ({tph}) AND image_id IN ({iph})",
                    [*tids, *chunk],
                )
                removed_links += cur.rowcount
        return {
            "ok": True,
            "action": "remove",
            "count": len(req.image_ids),
            "removed_links": removed_links,
            "matched_tags": matched_names,
        }

    tname = raw if ":" in raw else f"user:{raw}"
    zh = req.zh_name.strip() or tname.split(":", 1)[-1]
    tmap = db.ensure_tags([(tname, zh, "user")])
    tid = tmap[tname]
    db.upsert_image_tags([(iid, tid, 1.0, "user") for iid in req.image_ids])
    return {"ok": True, "action": "add", "count": len(req.image_ids), "tag_name": tname}


# =====================================================================
# Manual NSFW Labeling & Personalized NSFW Classifier Trainer
# =====================================================================

@app.post("/api/nsfw/manual-label")
def api_nsfw_manual_label(req: ManualNsfwLabelReq) -> dict[str, Any]:
    db, _, _ = ctx.ensure_ready()
    try:
        updated = db.set_manual_nsfw_rating(req.image_ids, req.rating, medium=req.medium)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {
        "ok": True,
        "updated": updated,
        "rating": req.rating,
        "manual_counts": db.get_manual_nsfw_stats(),
    }


@app.delete("/api/nsfw/manual-labels")
def api_nsfw_clear_all_manual_labels() -> dict[str, Any]:
    db, _, _ = ctx.ensure_ready()
    with db.write() as conn:
        cur = conn.execute("DELETE FROM nsfw_manual_labels")
        cleared = cur.rowcount
    return {"ok": True, "cleared": cleared, "manual_counts": db.get_manual_nsfw_stats()}


@app.get("/api/nsfw/trainer/status")
def api_nsfw_trainer_status() -> dict[str, Any]:
    db, _, _ = ctx.ensure_ready()
    return get_nsfw_trainer_status(db, ctx.project_dir)


@app.get("/api/nsfw/trainer/samples")
def api_nsfw_trainer_samples(
    mode: str = Query(default="uncertain"),
    limit: int = Query(default=36, ge=4, le=120),
    offset: int = Query(default=0, ge=0),
    shuffle: bool = Query(default=False),
    exclude_ids: str = Query(default=""),
) -> dict[str, Any]:
    db, _, _ = ctx.ensure_ready()
    excl = [int(x) for x in exclude_ids.split(",") if x.strip().isdigit()] if exclude_ids else []
    res = get_calibration_samples(
        db, mode=mode, limit=limit, exclude_ids=excl, offset=offset, shuffle=shuffle
    )
    return {"mode": mode, **res}


@app.post("/api/nsfw/trainer/samples")
def api_nsfw_trainer_samples_post(req: NsfwSamplesReq) -> dict[str, Any]:
    db, _, _ = ctx.ensure_ready()
    res = get_calibration_samples(
        db,
        mode=req.mode,
        limit=req.limit,
        exclude_ids=req.exclude_ids,
        offset=req.offset,
        shuffle=req.shuffle,
    )
    return {"mode": req.mode, **res}


@app.post("/api/nsfw/trainer/train")
def api_nsfw_trainer_train(req: NsfwTrainReq = NsfwTrainReq()) -> dict[str, Any]:
    db, _, vectors = ctx.ensure_ready()
    try:
        return train_and_apply_nsfw_model(
            db,
            vectors,
            ctx.project_dir,
            reg_c=req.reg_c,
            sens_threshold=req.sens_threshold,
            quest_threshold=req.quest_threshold,
            exp_threshold=req.exp_threshold,
            preserve_manual=req.preserve_manual,
            only_unreviewed=req.only_unreviewed,
            protect_docs_screenshots=req.protect_docs_screenshots,
            apply_to_library=req.apply_to_library,
        )
    except (RuntimeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/tags")
def api_list_tags(
    namespace: str = Query(default="all"),
    search: str = Query(default=""),
    limit: int = Query(default=150, ge=10, le=500),
) -> dict[str, Any]:
    db, _, _ = ctx.ensure_ready()
    return {"tags": db.list_tags(namespace=namespace, search=search, limit=limit)}


@app.post("/api/tags/custom-zeroshot")
def api_custom_zeroshot_tag(req: CustomZeroShotTagReq) -> dict[str, Any]:
    """Hot-add a brand new custom tag across the entire vector library in ~1 second!"""
    db, _, vectors = ctx.ensure_ready()
    if vectors.count == 0 or not is_model_ready("siglip2"):
        raise HTTPException(status_code=400, detail="请先下载 SigLIP 2 模型并完成特征提取")
    cfg = load_config()
    tname = req.tag_name.strip()
    if ":" not in tname:
        tname = f"custom:{tname}"
    text_dev = resolve_engine_device(cfg, cfg.siglip_text_use_gpu)
    siglip = SigLIP2Engine(device=text_dev, text_device=text_dev, load_vision=False, load_text=True)
    try:
        q_vec = siglip.encode_texts([req.prompt.strip()])[0]
    finally:
        siglip.close()
        trim_process_memory(db, trim_working_set=True)

    import numpy as np

    ids, scores = vectors.score_siglip_matrix(q_vec.reshape(1, -1))
    sc = scores[:, 0]
    mean = float(sc.mean())
    std = max(float(sc.std()), 0.015)
    cutoff = mean + req.threshold_z * std
    hits = np.where(sc >= cutoff)[0]

    tmap = db.ensure_tags([(tname, req.zh_name.strip() or req.tag_name.strip(), "custom")])
    tid = tmap[tname]
    rows = [(int(ids[i]), tid, round(float(sc[i]), 4), "siglip_custom") for i in hits]
    if rows:
        db.upsert_image_tags(rows)
    return {"ok": True, "tag_name": tname, "matched": len(rows)}


# =====================================================================
# Clusters & Duplicate Groups
# =====================================================================

@app.get("/api/clusters")
def api_clusters(
    page: int = 1,
    page_size: int = 36,
    min_size: int = 2,
    category: str = "all",
    hide_nsfw: bool = False,
    min_cluster_id: int | None = None,
    max_cluster_id: int | None = None,
    sort_by: str = "count",
    sort_dir: str = "desc",
    preview_limit: int = 9,
) -> dict[str, Any]:
    db, _, _ = ctx.ensure_ready()
    return db.list_clusters(
        page=max(1, page),
        page_size=max(1, min(page_size, 500)),
        min_size=max(1, min_size),
        category=category,
        hide_nsfw=hide_nsfw,
        min_cluster_id=min_cluster_id,
        max_cluster_id=max_cluster_id,
        sort_by=sort_by,
        sort_dir=sort_dir,
        preview_limit=max(1, min(preview_limit, 24)),
    )


@app.post("/api/clusters/from-filter")
def api_cluster_from_filter(req: SubsetClusterReq) -> dict[str, Any]:
    """
    Append-only subset clustering from Gallery filter results or manually selected image IDs.
    Preserves all existing clusters outside the subset and allocates fresh cluster IDs from MAX(cluster_id)+1.
    """
    if ctx.jobs.is_running("gpu"):
        raise HTTPException(status_code=409, detail="当前有 AI/聚类任务正在运行，请等待完成后再对筛选结果分组")
    db, _, vectors = ctx.ensure_ready()
    cfg = load_config()

    target_ids: list[int] = []
    if req.image_ids is not None:
        target_ids = sorted({int(i) for i in req.image_ids if int(i) > 0})
    elif isinstance(req.gallery_filter, dict) and len(req.gallery_filter) > 0:
        gf = req.gallery_filter
        target_ids = db.query_matching_image_ids(
            user_status=gf.get("user_status"),
            categories=gf.get("categories"),
            nsfw_ratings=gf.get("nsfw_ratings"),
            nsfw_mediums=gf.get("nsfw_mediums"),
            include_tags=gf.get("include_tags"),
            include_tags_mode=str(gf.get("include_tags_mode") or "AND"),
            exclude_tags=gf.get("exclude_tags"),
            min_size=gf.get("min_size"),
            max_size=gf.get("max_size"),
            min_info=gf.get("min_info"),
            max_info=gf.get("max_info"),
            min_aesthetic=gf.get("min_aesthetic"),
            min_dim=gf.get("min_dim"),
            max_dim=gf.get("max_dim"),
            min_width=gf.get("min_width"),
            max_width=gf.get("max_width"),
            min_height=gf.get("min_height"),
            max_height=gf.get("max_height"),
            min_aspect=gf.get("min_aspect"),
            max_aspect=gf.get("max_aspect"),
            orientation=gf.get("orientation"),
            mtime_from=gf.get("mtime_from"),
            mtime_to=gf.get("mtime_to"),
            min_dup_count=gf.get("min_dup_count"),
            cluster_id=gf.get("cluster_id"),
            dup_group_id=gf.get("dup_group_id"),
            primary_only=bool(gf.get("primary_only", False)),
            only_duplicates=bool(gf.get("only_duplicates", False)),
            only_extra_duplicates=bool(gf.get("only_extra_duplicates", False)),
            is_animated=gf.get("is_animated"),
            formats=gf.get("formats"),
            ext_mismatch=bool(gf.get("ext_mismatch", False)),
            preset=gf.get("preset"),
            compress_mode=gf.get("compress_mode"),
            video_pair_mode=gf.get("video_pair_mode"),
            ocr_query=gf.get("ocr_query"),
        )
    else:
        raise HTTPException(status_code=400, detail="请提供要分组的图片列表或筛选条件")

    if len(target_ids) < 2:
        raise HTTPException(status_code=400, detail="筛选命中的图片不足 2 张，无法分组为相似簇")

    k_mode = req.k_mode if req.k_mode in ("auto", "target_size", "fixed") else "target_size"
    dino_weight = max(0.0, min(1.0, float(req.dino_weight))) if req.dino_weight is not None else cfg.cluster_dino_weight
    size_weight = max(0.0, min(0.6, float(req.size_weight))) if req.size_weight is not None else cfg.cluster_size_weight
    time_weight = max(0.0, min(0.6, float(req.time_weight))) if req.time_weight is not None else cfg.cluster_time_weight
    merge_threshold = (
        max(0.0, min(0.99, float(req.merge_threshold))) if req.merge_threshold is not None else cfg.cluster_merge_threshold
    )
    merge_linkage = (
        req.merge_linkage if req.merge_linkage in ("average", "complete", "single") else cfg.cluster_merge_linkage
    )
    min_member_sim = (
        max(0.0, min(0.98, float(req.min_member_sim))) if req.min_member_sim is not None else cfg.cluster_min_member_sim
    )

    res = run_clustering_pipeline(
        db,
        vectors,
        k_mode=k_mode,
        n_clusters=req.n_clusters,
        target_cluster_size=max(2, min(500, int(req.target_cluster_size))),
        dino_weight=dino_weight,
        size_weight=size_weight,
        time_weight=time_weight,
        merge_threshold=merge_threshold,
        merge_linkage=merge_linkage,
        min_member_sim=min_member_sim,
        within_category=bool(req.within_category),
        skip_junk_tiny=False,
        only_unreviewed=False,
        kmeans_n_init=req.kmeans_n_init,
        target_image_ids=target_ids,
        preserve_other_clusters=True,
    )
    if res.get("n_clusters", 0) <= 0:
        raise HTTPException(status_code=400, detail=res.get("message") or "未生成任何相似簇（请确认图片已提取 AI 向量或调低离群阈值）")
    return {"ok": True, "matched_ids": len(target_ids), **res}


@app.get("/api/clusters/{cluster_id}/neighbors")
def api_cluster_neighbors(
    cluster_id: int,
    limit: int = 12,
    dino_weight: float | None = None,
    hide_nsfw: bool = False,
    min_size: int = 2,
) -> dict[str, Any]:
    db, _, vectors = ctx.ensure_ready()
    cfg = load_config()
    w = cfg.cluster_dino_weight if dino_weight is None else max(0.0, min(1.0, float(dino_weight)))
    return find_similar_clusters(
        db,
        vectors,
        cluster_id,
        limit=max(1, min(limit, 50)),
        dino_weight=w,
        hide_nsfw=hide_nsfw,
        min_size=max(1, min_size),
    )


@app.post("/api/clusters/merge")
def api_merge_clusters(req: MergeClustersReq) -> dict[str, Any]:
    db, _, _ = ctx.ensure_ready()
    sources = sorted({int(c) for c in req.source_cluster_ids if int(c) != int(req.target_cluster_id) and int(c) >= 0})
    if not sources:
        return {"ok": True, "moved": 0, "target_cluster_id": req.target_cluster_id, "merged_sources": 0}
    moved = 0
    with db.write() as conn:
        for i in range(0, len(sources), 500):
            chunk = sources[i : i + 500]
            ph = ",".join("?" * len(chunk))
            cur = conn.execute(
                f"UPDATE images SET cluster_id=? WHERE corrupted=0 AND cluster_id IN ({ph})",
                [int(req.target_cluster_id), *chunk],
            )
            moved += cur.rowcount
    return {
        "ok": True,
        "moved": moved,
        "target_cluster_id": int(req.target_cluster_id),
        "merged_sources": len(sources),
    }


@app.post("/api/clusters/remove-images")
def api_remove_images_from_cluster(req: ClusterRemoveImagesReq) -> dict[str, Any]:
    db, _, _ = ctx.ensure_ready()
    res = db.remove_images_from_cluster(req.image_ids, create_new_cluster=req.create_new_cluster)
    return {"ok": True, **res}


@app.post("/api/clusters/{cluster_id}/category")
def api_set_cluster_category(cluster_id: int, req: ClusterCategoryReq) -> dict[str, Any]:
    db, _, _ = ctx.ensure_ready()
    try:
        updated = db.set_cluster_category(cluster_id, req.category)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {
        "ok": True,
        "cluster_id": int(cluster_id),
        "category": req.category,
        "updated": updated,
        "manual_counts": db.get_manual_category_stats(),
    }


@app.get("/api/resolutions/top")
def api_top_resolutions(limit: int = Query(default=24, ge=5, le=100)) -> dict[str, Any]:
    db, _, _ = ctx.ensure_ready()
    return {"resolutions": db.list_top_resolutions(limit=limit)}


@app.get("/api/timeline/months")
def api_timeline_months(limit: int = Query(default=48, ge=5, le=200)) -> dict[str, Any]:
    db, _, _ = ctx.ensure_ready()
    return {"months": db.list_mtime_months(limit=limit)}


@app.post("/api/images/batch-category-filter")
def api_batch_category_by_filter(req: BatchCategoryFilterReq) -> dict[str, Any]:
    """Batch-assign primary_category (and optional review status) to ALL images matching active Gallery/dimension filters."""
    db, _, _ = ctx.ensure_ready()
    ids = db.query_matching_image_ids(
        user_status=req.user_status,
        categories=req.categories,
        nsfw_ratings=req.nsfw_ratings,
        nsfw_mediums=req.nsfw_mediums,
        include_tags=req.include_tags,
        include_tags_mode=req.include_tags_mode,
        exclude_tags=req.exclude_tags,
        min_size=req.min_size,
        max_size=req.max_size,
        min_info=req.min_info,
        max_info=req.max_info,
        min_aesthetic=req.min_aesthetic,
        min_dim=req.min_dim,
        max_dim=req.max_dim,
        min_width=req.min_width,
        max_width=req.max_width,
        min_height=req.min_height,
        max_height=req.max_height,
        min_aspect=req.min_aspect,
        max_aspect=req.max_aspect,
        orientation=req.orientation,
        mtime_from=req.mtime_from,
        mtime_to=req.mtime_to,
        min_dup_count=req.min_dup_count,
        cluster_id=req.cluster_id,
        dup_group_id=req.dup_group_id,
        primary_only=req.primary_only,
        only_duplicates=req.only_duplicates,
        only_extra_duplicates=req.only_extra_duplicates,
        is_animated=req.is_animated,
        formats=req.formats,
        ext_mismatch=req.ext_mismatch,
        preset=req.preset,
        compress_mode=req.compress_mode,
        video_pair_mode=req.video_pair_mode,
        ocr_query=req.ocr_query,
    )
    if not ids:
        return {"ok": True, "matched": 0, "updated": 0, "status_updated": 0, "category": req.category}
    try:
        updated = db.set_manual_category_labels(ids, req.category)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    st_updated = 0
    if req.target_status in ("keep", "trash", "unreviewed", "ignore"):
        st_updated = db.batch_update_status(ids, req.target_status)
    return {
        "ok": True,
        "matched": len(ids),
        "updated": updated,
        "status_updated": st_updated,
        "category": req.category,
        "manual_counts": db.get_manual_category_stats(),
    }


@app.post("/api/category/manual-label")
def api_category_manual_label(req: ManualCategoryLabelReq) -> dict[str, Any]:
    db, _, _ = ctx.ensure_ready()
    try:
        updated = db.set_manual_category_labels(req.image_ids, req.category)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {
        "ok": True,
        "updated": updated,
        "category": req.category,
        "manual_counts": db.get_manual_category_stats(),
    }


@app.get("/api/category/trainer/status")
def api_category_trainer_status() -> dict[str, Any]:
    db, _, _ = ctx.ensure_ready()
    return get_category_trainer_status(db, ctx.project_dir)


@app.get("/api/category/trainer/samples")
def api_category_trainer_samples(
    mode: str = Query(default="ad_promo"),
    category: str | None = Query(default=None),
    cluster_id: int | None = Query(default=None),
    limit: int = Query(default=36, ge=4, le=120),
) -> dict[str, Any]:
    db, _, vectors = ctx.ensure_ready()
    cfg = load_config()
    return get_category_calibration_samples(
        db,
        vectors,
        ctx.project_dir,
        mode=mode,
        category=category,
        cluster_id=cluster_id,
        dino_weight=cfg.cluster_dino_weight,
        limit=limit,
    )


@app.post("/api/category/trainer/train")
def api_category_trainer_train(req: CategoryTrainReq = CategoryTrainReq()) -> dict[str, Any]:
    db, _, vectors = ctx.ensure_ready()
    try:
        return train_and_apply_category_classifier(
            db,
            vectors,
            ctx.project_dir,
            reg_c=req.reg_c,
            scope=req.scope,
            min_confidence=req.min_confidence,
            use_geometry=req.use_geometry,
            geom_weight=req.geom_weight,
            use_mtime=req.use_mtime,
            time_weight=req.time_weight,
            preserve_manual=req.preserve_manual,
            preserve_junk_tiny=req.preserve_junk_tiny,
            preserve_animated_meme=req.preserve_animated_meme,
            apply_to_library=req.apply_to_library,
        )
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/duplicates")
def api_duplicates(
    page: int = 1,
    page_size: int = 36,
    hide_nsfw: bool = False,
    sort_by: str = "reclaimable_bytes",
    sort_dir: str = "desc",
    preview_limit: int = 8,
) -> dict[str, Any]:
    db, _, _ = ctx.ensure_ready()
    return db.list_duplicate_groups(
        page=max(1, page),
        page_size=max(1, min(page_size, 500)),
        hide_nsfw=hide_nsfw,
        sort_by=sort_by,
        sort_dir=sort_dir,
        preview_limit=max(1, min(preview_limit, 24)),
    )


# =====================================================================
# Sample-Based Precision Object Search & Active Learning Lab
# =====================================================================

@app.get("/api/samples/projects")
def list_sample_projects() -> dict[str, Any]:
    db, _, _ = ctx.ensure_ready()
    with db.read() as conn:
        projs = [
            dict(r)
            for r in conn.execute("SELECT * FROM sample_projects ORDER BY updated_at DESC, id DESC").fetchall()
        ]
        for p in projs:
            items = conn.execute(
                "SELECT * FROM sample_items WHERE project_id=? ORDER BY id ASC", (p["id"],)
            ).fetchall()
            p["items"] = [
                {**dict(it), "crop_box": json.loads(it["crop_box"] or "[0,0,1,1]")} for it in items
            ]
            lbls = conn.execute(
                """
                SELECT
                    SUM(CASE WHEN label > 0 THEN 1 ELSE 0 END) AS pos_count,
                    SUM(CASE WHEN label < 0 THEN 1 ELSE 0 END) AS neg_count
                FROM sample_labels WHERE project_id=?
                """,
                (p["id"],),
            ).fetchone()
            p["pos_count"] = int(lbls["pos_count"] or 0)
            p["neg_count"] = int(lbls["neg_count"] or 0)
    return {"projects": projs}


@app.post("/api/samples/projects")
def create_sample_project(req: SampleProjectCreateReq) -> dict[str, Any]:
    db, _, _ = ctx.ensure_ready()
    name = req.name.strip()
    if not name:
        raise HTTPException(status_code=400, detail="项目名不能为空")
    now = time.time()
    tag = req.target_tag.strip() or f"user:{name}"
    with db.write() as conn:
        try:
            cur = conn.execute(
                """
                INSERT INTO sample_projects(name, description, target_tag, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (name, req.description.strip(), tag, now, now),
            )
        except Exception as exc:
            raise HTTPException(status_code=409, detail="同名样本项目已存在") from exc
        pid = int(cur.lastrowid)
    return {"id": pid, "name": name, "target_tag": tag}


@app.delete("/api/samples/projects/{project_id}")
def delete_sample_project(project_id: int) -> dict[str, Any]:
    db, _, _ = ctx.ensure_ready()
    with db.write() as conn:
        items = conn.execute("SELECT file_path FROM sample_items WHERE project_id=?", (project_id,)).fetchall()
        for it in items:
            p = Path(it["file_path"])
            if p.exists():
                p.unlink(missing_ok=True)
        conn.execute("DELETE FROM sample_items WHERE project_id=?", (project_id,))
        conn.execute("DELETE FROM sample_labels WHERE project_id=?", (project_id,))
        conn.execute("DELETE FROM sample_projects WHERE id=?", (project_id,))
    return {"ok": True}


@app.post("/api/samples/projects/{project_id}/items")
async def upload_sample_item(
    project_id: int,
    file: UploadFile = File(...),
    crop_box: str = Form(default="[0,0,1,1]"),
    use_fg_mask: bool = Form(default=False),
) -> dict[str, Any]:
    db, _, _ = ctx.ensure_ready()
    samples_dir = ctx.project_dir / "samples" / str(project_id)
    samples_dir.mkdir(parents=True, exist_ok=True)
    ext = Path(file.filename or "sample.png").suffix.lower() or ".png"
    dest = samples_dir / f"{uuid.uuid4().hex[:12]}{ext}"
    data = await file.read()
    dest.write_bytes(data)

    now = time.time()
    with db.write() as conn:
        cur = conn.execute(
            """
            INSERT INTO sample_items(project_id, file_path, crop_box, use_fg_mask, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (project_id, str(dest), crop_box, 1 if use_fg_mask else 0, now),
        )
        conn.execute("UPDATE sample_projects SET updated_at=? WHERE id=?", (now, project_id))
        item_id = int(cur.lastrowid)
    return {"id": item_id, "project_id": project_id, "crop_box": json.loads(crop_box), "use_fg_mask": use_fg_mask}


@app.patch("/api/samples/items/{item_id}")
def patch_sample_item(item_id: int, req: SampleItemPatchReq) -> dict[str, Any]:
    db, _, _ = ctx.ensure_ready()
    with db.write() as conn:
        if req.crop_box is not None and len(req.crop_box) == 4:
            conn.execute("UPDATE sample_items SET crop_box=? WHERE id=?", (json.dumps(req.crop_box), item_id))
        if req.use_fg_mask is not None:
            conn.execute("UPDATE sample_items SET use_fg_mask=? WHERE id=?", (1 if req.use_fg_mask else 0, item_id))
    return {"ok": True}


@app.delete("/api/samples/items/{item_id}")
def delete_sample_item(item_id: int) -> dict[str, Any]:
    db, _, _ = ctx.ensure_ready()
    with db.write() as conn:
        row = conn.execute("SELECT file_path FROM sample_items WHERE id=?", (item_id,)).fetchone()
        if row:
            Path(row["file_path"]).unlink(missing_ok=True)
        conn.execute("DELETE FROM sample_items WHERE id=?", (item_id,))
    return {"ok": True}


@app.get("/api/samples/items/{item_id}/image")
def get_sample_item_image(item_id: int) -> Response:
    db, _, _ = ctx.ensure_ready()
    with db.read() as conn:
        row = conn.execute("SELECT file_path FROM sample_items WHERE id=?", (item_id,)).fetchone()
    if not row or not Path(row["file_path"]).exists():
        raise HTTPException(status_code=404, detail="样本图片不存在")
    p = Path(row["file_path"])
    mt = mimetypes.guess_type(str(p))[0] or "image/png"
    return FileResponse(p, media_type=mt)


@app.post("/api/samples/projects/{project_id}/search")
def api_sample_search(project_id: int, req: SampleSearchReq) -> dict[str, Any]:
    db, _, vectors = ctx.ensure_ready()
    cfg = load_config()
    try:
        return run_sample_search(
            db,
            vectors,
            project_id,
            cfg,
            project_dir=ctx.project_dir,
            top_k=max(10, min(2000, req.top_k)),
            use_active_learning=req.use_active_learning,
            text_query=req.text_query,
            queue_mode=req.queue_mode,
            reg_c=req.reg_c,
            full_library_scan=req.full_library_scan,
            use_geometry=req.use_geometry,
            geom_weight=req.geom_weight,
            use_mtime=req.use_mtime,
            time_weight=req.time_weight,
        )
    except (RuntimeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/samples/projects/{project_id}/label")
def api_sample_label(project_id: int, req: SampleLabelReq) -> dict[str, Any]:
    db, _, _ = ctx.ensure_ready()
    now = time.time()
    with db.write() as conn:
        if req.label == 0:
            conn.execute(
                "DELETE FROM sample_labels WHERE project_id=? AND image_id=?",
                (project_id, req.image_id),
            )
        else:
            lbl = 1 if req.label > 0 else -1
            conn.execute(
                """
                INSERT INTO sample_labels(project_id, image_id, label, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(project_id, image_id) DO UPDATE SET label=excluded.label, updated_at=excluded.updated_at
                """,
                (project_id, req.image_id, lbl, now),
            )
    return {"ok": True}


@app.post("/api/samples/projects/{project_id}/labels/batch")
def api_sample_label_batch(project_id: int, req: BatchSampleLabelReq) -> dict[str, Any]:
    db, _, _ = ctx.ensure_ready()
    now = time.time()
    ids = sorted({int(x) for x in req.image_ids})
    with db.write() as conn:
        if req.label == 0:
            for i in range(0, len(ids), 500):
                chunk = ids[i : i + 500]
                ph = ",".join("?" * len(chunk))
                conn.execute(
                    f"DELETE FROM sample_labels WHERE project_id=? AND image_id IN ({ph})",
                    [project_id, *chunk],
                )
        else:
            lbl = 1 if req.label > 0 else -1
            conn.executemany(
                """
                INSERT INTO sample_labels(project_id, image_id, label, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(project_id, image_id) DO UPDATE SET label=excluded.label, updated_at=excluded.updated_at
                """,
                [(project_id, iid, lbl, now) for iid in ids],
            )
        lbls = conn.execute(
            """
            SELECT
                SUM(CASE WHEN label > 0 THEN 1 ELSE 0 END) AS pos_count,
                SUM(CASE WHEN label < 0 THEN 1 ELSE 0 END) AS neg_count
            FROM sample_labels WHERE project_id=?
            """,
            (project_id,),
        ).fetchone()
    return {
        "ok": True,
        "count": len(ids),
        "pos_count": int(lbls["pos_count"] or 0),
        "neg_count": int(lbls["neg_count"] or 0),
    }


@app.post("/api/samples/projects/{project_id}/apply-all")
def api_sample_apply_all(project_id: int, req: SampleApplyAllReq) -> dict[str, Any]:
    db, _, vectors = ctx.ensure_ready()
    try:
        return apply_feature_model_to_library(
            db,
            vectors,
            ctx.project_dir,
            project_id,
            min_score=req.min_score,
            target_status=req.target_status,
            add_tag=req.add_tag,
            tag_name=req.tag_name,
            reg_c=req.reg_c,
            use_geometry=req.use_geometry,
            geom_weight=req.geom_weight,
            use_mtime=req.use_mtime,
            time_weight=req.time_weight,
            include_labeled_pos=req.include_labeled_pos,
            exclude_labeled_neg=req.exclude_labeled_neg,
        )
    except (RuntimeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/samples/projects/{project_id}/apply")
def api_sample_apply(project_id: int, req: SampleApplyReq) -> dict[str, Any]:
    db, _, _ = ctx.ensure_ready()
    with db.read() as conn:
        proj = conn.execute("SELECT name, target_tag FROM sample_projects WHERE id=?", (project_id,)).fetchone()
    if not proj:
        raise HTTPException(status_code=404, detail="样本项目不存在")

    tname = (req.tag_name or proj["target_tag"] or f"user:{proj['name']}").strip()
    if ":" not in tname:
        tname = f"user:{tname}"
    tagged = 0
    if req.add_tag and req.image_ids:
        zh = proj["name"]
        tmap = db.ensure_tags([(tname, zh, "user")])
        tid = tmap[tname]
        db.upsert_image_tags([(iid, tid, 1.0, "sample_lab") for iid in req.image_ids])
        tagged = len(req.image_ids)

    status = req.target_status if req.target_status is not None else ("keep" if req.mark_keep else "none")
    updated = 0
    if status in ("keep", "trash", "unreviewed", "ignore"):
        updated = db.batch_update_status(req.image_ids, status)
    return {
        "ok": True,
        "tagged": tagged,
        "updated": updated,
        "kept": updated if status == "keep" else 0,
        "trashed": updated if status == "trash" else 0,
        "status": status,
        "tag_name": tname if req.add_tag else "",
    }


# =====================================================================
# Models & Pipeline Jobs Endpoints
# =====================================================================

@app.get("/api/models")
def api_models() -> dict[str, Any]:
    return {"models": list_models_status(), "hf_mirror": load_config().hf_mirror}


@app.post("/api/models/{model_id}/download")
def api_download_model(model_id: str, mirror: str | None = None) -> dict[str, Any]:
    try:
        return ctx.jobs.start(
            f"download:{model_id}",
            lambda stop, _pause, prog: download_model(
                model_id, mirror=mirror, stop_event=stop, on_progress=prog
            ),
            lane="download",
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.get("/api/jobs/current")
def api_job_current() -> dict[str, Any]:
    st = ctx.jobs.status()
    st["memory"] = get_process_memory_mb()
    return st


@app.post("/api/jobs/pause")
def api_job_pause(lane: str | None = Query(default=None)) -> dict[str, Any]:
    return ctx.jobs.pause(lane)


@app.post("/api/jobs/resume")
def api_job_resume(lane: str | None = Query(default=None)) -> dict[str, Any]:
    return ctx.jobs.resume(lane)


@app.post("/api/jobs/cancel")
def api_job_cancel(lane: str | None = Query(default=None)) -> dict[str, Any]:
    return ctx.jobs.cancel(lane)


@app.post("/api/pipeline/scan")
def api_start_scan(req: ScanReq) -> dict[str, Any]:
    db, thumbs, _ = ctx.ensure_ready()
    cfg = load_config()
    try:
        return ctx.jobs.start(
            "scan",
            lambda stop, pause, prog: run_scan_pipeline(
                db, thumbs, req.root_dirs, cfg, stop_event=stop, pause_event=pause, on_progress=prog
            ),
            lane="cpu",
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.post("/api/pipeline/dedup")
def api_start_dedup() -> dict[str, Any]:
    db, thumbs, _ = ctx.ensure_ready()
    cfg = load_config()
    try:
        return ctx.jobs.start(
            "dedup",
            lambda _s, _p, prog: run_dedup_grouping(
                db, thumbs=thumbs, hamming_threshold=cfg.phash_hamming_threshold, on_progress=prog
            ),
            lane="cpu",
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.post("/api/pipeline/prune-missing")
def api_start_prune_missing() -> dict[str, Any]:
    db, thumbs, _ = ctx.ensure_ready()
    cfg = load_config()
    try:
        return ctx.jobs.start(
            "prune_missing",
            lambda stop, _p, prog: run_prune_missing_pipeline(
                db, thumbs, cfg, stop_event=stop, on_progress=prog
            ),
            lane="cpu",
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.post("/api/pipeline/rebuild-thumbs")
def api_start_rebuild_thumbs() -> dict[str, Any]:
    """Rebuild all LMDB thumbnails directly from disk source images and rotate cache UID."""
    db, thumbs, _ = ctx.ensure_ready()
    cfg = load_config()

    def _run(stop: Any, _p: Any, prog: Any) -> dict[str, Any]:
        res = run_rebuild_thumbs_pipeline(db, thumbs, cfg, stop_event=stop, on_progress=prog)
        res["library_uid"] = ctx.rotate_library_uid()
        return res

    try:
        return ctx.jobs.start("rebuild_thumbs", _run, lane="cpu")
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.post("/api/pipeline/fused")
def api_start_fused(req: FusedPipelineReq = FusedPipelineReq()) -> dict[str, Any]:
    db, _, vectors = ctx.ensure_ready()
    cfg = load_config()
    try:
        return ctx.jobs.start(
            "fused_ai",
            lambda stop, pause, prog: run_fused_ai_pipeline(
                db,
                vectors,
                cfg,
                enable_embed=req.enable_embed,
                enable_wd14=req.enable_wd14,
                enable_nsfw3d=req.enable_nsfw3d,
                enable_cluster=req.enable_cluster,
                enable_ocr=req.enable_ocr,
                skip_junk_tiny=req.skip_junk_tiny,
                stop_event=stop,
                pause_event=pause,
                on_progress=prog,
            ),
            lane="gpu",
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.post("/api/pipeline/embed")
def api_start_embed() -> dict[str, Any]:
    db, _, vectors = ctx.ensure_ready()
    cfg = load_config()
    try:
        return ctx.jobs.start(
            "embed",
            lambda stop, pause, prog: run_embed_pipeline(
                db, vectors, cfg, stop_event=stop, pause_event=pause, on_progress=prog
            ),
            lane="gpu",
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.post("/api/pipeline/zeroshot")
def api_start_zeroshot() -> dict[str, Any]:
    db, _, vectors = ctx.ensure_ready()
    cfg = load_config()
    try:
        return ctx.jobs.start(
            "zeroshot",
            lambda _s, _p, prog: run_siglip_zero_shot_tagging(db, vectors, cfg, on_progress=prog),
            lane="gpu",
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.post("/api/pipeline/wd14")
def api_start_wd14(req: PipelineScopeReq = PipelineScopeReq()) -> dict[str, Any]:
    db, _, _ = ctx.ensure_ready()
    cfg = load_config()
    scope = "anime_and_art" if req.scope == "default" else req.scope
    try:
        return ctx.jobs.start(
            "wd14",
            lambda stop, pause, prog: run_wd14_pipeline(
                db, cfg, scope=scope, stop_event=stop, pause_event=pause, on_progress=prog
            ),
            lane="gpu",
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.post("/api/pipeline/nsfw3d")
def api_start_nsfw3d(req: PipelineScopeReq = PipelineScopeReq()) -> dict[str, Any]:
    db, _, _ = ctx.ensure_ready()
    cfg = load_config()
    scope = "photos_and_3d" if req.scope == "default" else req.scope
    try:
        return ctx.jobs.start(
            "nsfw3d",
            lambda stop, pause, prog: run_nsfw3d_pipeline(
                db, cfg, scope=scope, stop_event=stop, pause_event=pause, on_progress=prog
            ),
            lane="gpu",
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.post("/api/pipeline/cluster")
def api_start_cluster(req: ClusterPipelineReq = ClusterPipelineReq()) -> dict[str, Any]:
    db, _, vectors = ctx.ensure_ready()
    cfg = load_config()

    k_mode = req.k_mode if req.k_mode in ("auto", "fixed", "target_size") else cfg.cluster_k_mode
    n_clusters = req.n_clusters if req.n_clusters is not None else (cfg.cluster_n_clusters or None)
    if req.k_mode is None and req.n_clusters is not None and req.n_clusters > 0:
        k_mode = "fixed"
    target_cluster_size = (
        max(2, min(50000, int(req.target_cluster_size)))
        if req.target_cluster_size is not None
        else cfg.cluster_target_size
    )
    dino_weight = (
        max(0.0, min(1.0, float(req.dino_weight)))
        if req.dino_weight is not None
        else cfg.cluster_dino_weight
    )
    size_weight = (
        max(0.0, min(0.6, float(req.size_weight)))
        if req.size_weight is not None
        else cfg.cluster_size_weight
    )
    time_weight = (
        max(0.0, min(0.6, float(req.time_weight)))
        if req.time_weight is not None
        else cfg.cluster_time_weight
    )
    merge_threshold = (
        max(0.0, min(0.99, float(req.merge_threshold)))
        if req.merge_threshold is not None
        else cfg.cluster_merge_threshold
    )
    merge_linkage = (
        req.merge_linkage
        if req.merge_linkage in ("average", "complete", "single")
        else cfg.cluster_merge_linkage
    )
    min_member_sim = (
        max(0.0, min(0.98, float(req.min_member_sim)))
        if req.min_member_sim is not None
        else cfg.cluster_min_member_sim
    )
    within_category = cfg.cluster_within_category if req.within_category is None else bool(req.within_category)
    skip_junk_tiny = cfg.cluster_skip_junk_tiny if req.skip_junk_tiny is None else bool(req.skip_junk_tiny)
    only_unreviewed = cfg.cluster_only_unreviewed if req.only_unreviewed is None else bool(req.only_unreviewed)
    kmeans_n_init = (
        max(1, min(10, int(req.kmeans_n_init)))
        if req.kmeans_n_init is not None
        else cfg.cluster_kmeans_n_init
    )

    if req.save_as_default:
        update_config(
            {
                "cluster_k_mode": k_mode,
                "cluster_n_clusters": int(n_clusters or 0),
                "cluster_target_size": target_cluster_size,
                "cluster_dino_weight": dino_weight,
                "cluster_size_weight": size_weight,
                "cluster_time_weight": time_weight,
                "cluster_merge_threshold": merge_threshold,
                "cluster_merge_linkage": merge_linkage,
                "cluster_min_member_sim": min_member_sim,
                "cluster_within_category": within_category,
                "cluster_skip_junk_tiny": skip_junk_tiny,
                "cluster_only_unreviewed": only_unreviewed,
                "cluster_kmeans_n_init": kmeans_n_init,
            }
        )

    try:
        return ctx.jobs.start(
            "cluster",
            lambda _s, _p, prog: run_clustering_pipeline(
                db,
                vectors,
                k_mode=k_mode,
                n_clusters=n_clusters,
                target_cluster_size=target_cluster_size,
                dino_weight=dino_weight,
                size_weight=size_weight,
                time_weight=time_weight,
                merge_threshold=merge_threshold,
                merge_linkage=merge_linkage,
                min_member_sim=min_member_sim,
                within_category=within_category,
                skip_junk_tiny=skip_junk_tiny,
                only_unreviewed=only_unreviewed,
                kmeans_n_init=kmeans_n_init,
                on_progress=prog,
            ),
            lane="gpu",
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.post("/api/pipeline/ocr")
def api_start_ocr(req: PipelineScopeReq = PipelineScopeReq()) -> dict[str, Any]:
    db, _, _ = ctx.ensure_ready()
    cfg = load_config()
    scope = "screenshots_and_docs" if req.scope == "default" else req.scope
    ocr_gpu = cfg.ocr_use_gpu if req.use_gpu is None else bool(req.use_gpu)
    ocr_dev = resolve_engine_device(cfg, ocr_gpu)
    hw = detect_hardware_info()
    use_gpu_lane = (ocr_dev != "cpu") and bool(
        (ocr_dev == "dml" and hw.get("dml_available"))
        or (ocr_dev in ("auto", "cuda") and hw.get("cuda_available"))
        or (ocr_dev == "auto" and hw.get("dml_available"))
    )
    lane = "gpu" if use_gpu_lane else "cpu"
    try:
        return ctx.jobs.start(
            "ocr",
            lambda stop, pause, prog: run_ocr_pipeline(
                db, cfg, scope=scope, use_gpu=ocr_gpu, stop_event=stop, pause_event=pause, on_progress=prog
            ),
            lane=lane,
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


# =====================================================================
# Safe Dual-Channel Export & Quarantine Endpoints
# =====================================================================

@app.post("/api/export/keep")
def api_export_keep(req: ExportKeepReq) -> dict[str, Any]:
    db, _, _ = ctx.ensure_ready()
    if not req.sfw_dir.strip():
        raise HTTPException(status_code=400, detail="请指定导出目录")
    update_config({"default_sfw_export_dir": req.sfw_dir.strip()})
    return export_kept_images(
        db,
        sfw_dir=req.sfw_dir,
        transfer_mode=req.transfer_mode,
        include_status=req.include_status,
        write_tag_txt=req.write_tag_txt,
        write_eagle_json=req.write_eagle_json,
        separate_nsfw=False,
        only_primary_dup=req.only_primary_dup,
        include_paired_videos=req.include_paired_videos,
    )


@app.post("/api/export/restore")
def api_restore_exported(req: UndoReq) -> dict[str, Any]:
    """Copy any missing original files from a keep_batch_* export back to their original paths."""
    try:
        return {"ok": True, **restore_exported_batch(req.manifest_path)}
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/api/export/quarantine")
def api_quarantine(req: QuarantineReq) -> dict[str, Any]:
    db, _, _ = ctx.ensure_ready()
    if not req.quarantine_dir.strip():
        raise HTTPException(status_code=400, detail="请指定隔离区目录")
    update_config({"default_quarantine_dir": req.quarantine_dir.strip()})
    return quarantine_trash_images(
        db,
        quarantine_dir=req.quarantine_dir,
        dry_run=req.dry_run,
        include_paired_videos=req.include_paired_videos,
    )


def _resolve_compress_target_ids(db: Database, req: CompressReq) -> list[int] | None:
    if req.image_ids is not None:
        return [int(i) for i in req.image_ids if int(i) > 0]
    if isinstance(req.gallery_filter, dict) and len(req.gallery_filter) > 0:
        gf = req.gallery_filter
        return db.query_matching_image_ids(
            user_status=gf.get("user_status"),
            categories=gf.get("categories"),
            nsfw_ratings=gf.get("nsfw_ratings"),
            nsfw_mediums=gf.get("nsfw_mediums"),
            include_tags=gf.get("include_tags"),
            include_tags_mode=str(gf.get("include_tags_mode") or "AND"),
            exclude_tags=gf.get("exclude_tags"),
            min_size=gf.get("min_size"),
            max_size=gf.get("max_size"),
            min_info=gf.get("min_info"),
            max_info=gf.get("max_info"),
            min_aesthetic=gf.get("min_aesthetic"),
            min_dim=gf.get("min_dim"),
            max_dim=gf.get("max_dim"),
            min_width=gf.get("min_width"),
            max_width=gf.get("max_width"),
            min_height=gf.get("min_height"),
            max_height=gf.get("max_height"),
            min_aspect=gf.get("min_aspect"),
            max_aspect=gf.get("max_aspect"),
            orientation=gf.get("orientation"),
            mtime_from=gf.get("mtime_from"),
            mtime_to=gf.get("mtime_to"),
            min_dup_count=gf.get("min_dup_count"),
            cluster_id=gf.get("cluster_id"),
            dup_group_id=gf.get("dup_group_id"),
            primary_only=bool(gf.get("primary_only", False)),
            only_duplicates=bool(gf.get("only_duplicates", False)),
            only_extra_duplicates=bool(gf.get("only_extra_duplicates", False)),
            is_animated=gf.get("is_animated"),
            formats=gf.get("formats"),
            ext_mismatch=bool(gf.get("ext_mismatch", False)),
            preset=gf.get("preset"),
            compress_mode=gf.get("compress_mode"),
            video_pair_mode=gf.get("video_pair_mode"),
            ocr_query=gf.get("ocr_query"),
        )
    return None


_VALID_COMPRESS_FORMATS = (
    "webp",
    "jpeg",
    "keep_format",
    "webp_lossless",
    "lossless_to_webp",
    "lossless_only_webp",
)


def _build_compress_options(db: Database, req: CompressReq, cfg: Any) -> CompressOptions:
    fmt = req.target_format if req.target_format in _VALID_COMPRESS_FORMATS else "webp"
    valid_st = [s for s in (req.user_statuses or []) if s in ("unreviewed", "keep", "ignore", "trash")]
    target_ids = _resolve_compress_target_ids(db, req)
    min_bytes = 0 if req.min_size_mb <= 0 else max(10_240, int(round(req.min_size_mb * 1024 * 1024)))
    auto_cpu = max(2, min(8, (os.cpu_count() or 8) - 2))
    spd = "balanced" if req.speed_preset == "balanced" else "fast"
    return CompressOptions(
        min_size_bytes=min_bytes,
        target_format=fmt,
        keep_extension=bool(req.keep_extension),
        min_ssim=float(req.min_ssim),
        min_psnr=float(req.min_psnr),
        min_saving_ratio=float(req.min_saving_ratio),
        max_long_edge=max(0, int(req.max_long_edge)),
        protect_long_strips=bool(req.protect_long_strips),
        skip_ai_meta=bool(req.skip_ai_meta),
        skip_compressed=bool(req.skip_compressed),
        allow_lossless_fallback=bool(req.allow_lossless_fallback),
        compress_animated_gif=bool(req.compress_animated_gif),
        allow_strip_motion_photo=bool(req.allow_strip_motion_photo),
        allow_strip_hdr_gainmap=bool(req.allow_strip_hdr_gainmap),
        tag_hard_to_compress=bool(req.tag_hard_to_compress),
        speed_preset=spd,
        user_statuses=valid_st or None,
        categories=[c for c in (req.categories or []) if c] or None,
        image_ids=target_ids,
        min_dim=max(0, int(req.min_dim)),
        workers=max(2, min(8, min(int(getattr(cfg, "scan_workers", 6) or 6), auto_cpu) if getattr(cfg, "scan_workers", 0) else auto_cpu)),
    )


@app.post("/api/compress/backfill-marks")
def api_compress_backfill_marks(req: CompressBackfillReq) -> dict[str, Any]:
    """Scan export_history & quarantine compress_batch manifests to backfill compressed marks & orig sizes."""
    db, _, _ = ctx.ensure_ready()
    cfg = load_config()
    dirs: list[str] = []
    if req.backup_dir and req.backup_dir.strip():
        dirs.append(req.backup_dir.strip())
    if cfg.default_quarantine_dir and cfg.default_quarantine_dir.strip():
        dirs.append(cfg.default_quarantine_dir.strip())
    res = backfill_compressed_marks(db, extra_backup_dirs=dirs)
    saved_mb = res["total_saved_bytes"] / (1024.0 * 1024.0)
    res["ok"] = True
    res["message"] = (
        f"扫描 {res['manifests_scanned']} 份压缩清单：新补标 {res['newly_marked']:,} 张（原有 {res['already_marked']:,} 张），"
        f"当前库共标记已压缩 {res['total_compressed_in_db']:,} 张，累计省下 {saved_mb:.1f} MB"
    )
    return res


@app.post("/api/compress/preview")
def api_compress_preview(req: CompressReq) -> dict[str, Any]:
    db, _, _ = ctx.ensure_ready()
    cfg = load_config()
    opts = _build_compress_options(db, req, cfg)
    return preview_compress_sample(db, opts, sample_limit=req.sample_limit)


@app.post("/api/compress/compare")
def api_compress_compare(req: CompressCompareReq) -> dict[str, Any]:
    """Encode a single image in memory and return metrics + temporary blob URL for visual before/after comparison."""
    db, _, _ = ctx.ensure_ready()
    with db.read() as conn:
        row = conn.execute(
            """
            SELECT id, path, filename, file_size, width, height, aspect_ratio,
                   real_ext, is_animated, has_ai_meta, primary_category,
                   blake3_hash, info_score, bloat_ratio, waste_score
            FROM images WHERE id=? AND corrupted=0
            """,
            (int(req.image_id),),
        ).fetchone()
    if not row:
        raise HTTPException(status_code=404, detail="图片不存在或已失效")

    fmt = req.target_format if req.target_format in _VALID_COMPRESS_FORMATS else "webp"
    opts = CompressOptions(
        min_size_bytes=0,
        target_format=fmt,
        keep_extension=bool(req.keep_extension),
        min_ssim=float(req.min_ssim),
        min_psnr=float(req.min_psnr),
        min_saving_ratio=float(req.min_saving_ratio),
        max_long_edge=max(0, int(req.max_long_edge)),
        protect_long_strips=bool(req.protect_long_strips),
        skip_ai_meta=bool(req.skip_ai_meta),
        skip_compressed=bool(req.skip_compressed),
        allow_lossless_fallback=bool(req.allow_lossless_fallback),
        compress_animated_gif=bool(req.compress_animated_gif),
        allow_strip_motion_photo=bool(req.allow_strip_motion_photo),
        allow_strip_hdr_gainmap=bool(req.allow_strip_hdr_gainmap),
        speed_preset="balanced" if req.speed_preset == "balanced" else "fast",
        workers=1,
    )
    res = evaluate_and_compress_one(dict(row), opts, return_best_even_if_rejected=True)
    enc_bytes: bytes | None = res.pop("encoded_bytes", None)
    res.pop("orig_stat", None)

    blob_url = ""
    if enc_bytes:
        ext = str(res.get("used_ext") or ".webp").lower()
        mime = _IMAGE_MIME_MAP.get(ext, "image/webp")
        tok = _put_compare_blob(enc_bytes, mime)
        blob_url = f"/api/compress/compare-blob/{tok}"

    return {
        **res,
        "has_preview_blob": bool(blob_url),
        "compressed_url": blob_url,
    }


@app.get("/api/compress/compare-blob/{token}")
def api_compress_compare_blob(token: str) -> Response:
    with _COMPARE_BLOB_LOCK:
        entry = _COMPARE_BLOB_CACHE.get(token)
        if entry is not None:
            _COMPARE_BLOB_CACHE.move_to_end(token)
    if entry is None:
        raise HTTPException(status_code=404, detail="对比预览已过期，请重新试压")
    data, media_type = entry
    return Response(
        content=data,
        media_type=media_type,
        headers={"Cache-Control": "no-store, no-cache, must-revalidate"},
    )


@app.post("/api/compress/run")
def api_compress_run(req: CompressReq) -> dict[str, Any]:
    db, _, _ = ctx.ensure_ready()
    cfg = load_config()
    bdir = (req.backup_dir or cfg.default_quarantine_dir or "").strip()
    if not bdir:
        raise HTTPException(status_code=400, detail="请先指定可撤销原图备份目录（可复用安全隔离区目录）")
    update_config({"default_quarantine_dir": bdir})
    opts = _build_compress_options(db, req, cfg)
    try:
        return ctx.jobs.start(
            "compress",
            lambda stop, pause, prog: run_compress_batch_pipeline(
                db,
                cfg,
                opts,
                backup_dir=bdir,
                stop_event=stop,
                pause_event=pause,
                on_progress=prog,
            ),
            lane="cpu",
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.post("/api/compress/restore-extensions")
def api_compress_restore_extensions(req: RestoreExtReq) -> dict[str, Any]:
    """Rename compressed WebP/JPEG files back to original filenames/extensions while keeping compressed bytes."""
    if ctx.jobs.is_running():
        raise HTTPException(status_code=409, detail="当前有后台任务运行中，请先等待完成或暂停后再批量恢复文件名后缀")
    db, _, _ = ctx.ensure_ready()
    manifests: list[str] = []
    if req.manifest_path and req.manifest_path.strip():
        manifests.append(req.manifest_path.strip())
    elif req.history_id is not None:
        with db.read() as conn:
            row = conn.execute(
                "SELECT manifest_path FROM export_history WHERE id=? AND mode='compress'",
                (int(req.history_id),),
            ).fetchone()
        if not row or not row["manifest_path"]:
            raise HTTPException(status_code=404, detail="未找到对应的压缩历史清单")
        manifests.append(str(row["manifest_path"]))
    else:
        with db.read() as conn:
            rows = conn.execute(
                "SELECT manifest_path FROM export_history WHERE mode='compress' AND manifest_path != '' ORDER BY created_at ASC"
            ).fetchall()
        manifests = [str(r["manifest_path"]) for r in rows if r["manifest_path"]]

    if not manifests:
        return {
            "ok": True,
            "batches": 0,
            "renamed": 0,
            "already_same": 0,
            "conflict": 0,
            "missing": 0,
            "failed": 0,
            "message": "没有找到可恢复后缀的历史压缩清单",
        }

    tot_renamed = tot_same = tot_conflict = tot_missing = tot_failed = batches_ok = 0
    for mp in manifests:
        if not Path(mp).is_file():
            continue
        try:
            r = restore_compressed_extensions_batch(db, mp)
            batches_ok += 1
            tot_renamed += int(r["renamed"])
            tot_same += int(r["already_same"])
            tot_conflict += int(r["conflict"])
            tot_missing += int(r["missing"])
            tot_failed += int(r["failed"])
        except Exception as exc:
            if len(manifests) == 1:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            tot_failed += 1

    msg = (
        f"已完成后缀恢复（处理 {batches_ok} 个批次）：成功改回原后缀 {tot_renamed:,} 张"
        + (f"，原本已一致 {tot_same:,} 张" if tot_same > 0 else "")
        + (f"，跳过重名冲突 {tot_conflict:,} 张" if tot_conflict > 0 else "")
        + (f"，文件缺失 {tot_missing:,} 张" if tot_missing > 0 else "")
        + (f"，失败 {tot_failed:,} 张" if tot_failed > 0 else "")
        + "（已压缩的 WebP 内容完整保留，且仍支持一键撤销恢复原始大图）"
    )
    return {
        "ok": True,
        "batches": batches_ok,
        "renamed": tot_renamed,
        "already_same": tot_same,
        "conflict": tot_conflict,
        "missing": tot_missing,
        "failed": tot_failed,
        "message": msg,
    }


@app.post("/api/export/undo")
def api_undo_quarantine(req: UndoReq) -> dict[str, Any]:
    db, _, _ = ctx.ensure_ready()
    is_compress = False
    if req.history_id is not None:
        with db.read() as conn:
            row = conn.execute("SELECT mode FROM export_history WHERE id=?", (int(req.history_id),)).fetchone()
            if row and row["mode"] == "compress":
                is_compress = True
    if not is_compress and req.manifest_path:
        mp = Path(req.manifest_path)
        if mp.parent.name.startswith("compress_batch_"):
            is_compress = True
        elif mp.exists():
            try:
                head_data = json.loads(mp.read_text(encoding="utf-8"))
                if head_data.get("kind") == "compress":
                    is_compress = True
            except Exception:
                pass
    if is_compress:
        return undo_compress_batch(db, req.manifest_path, history_id=req.history_id)
    return undo_quarantine_batch(db, req.manifest_path, history_id=req.history_id)


@app.get("/api/export/history")
def api_export_history() -> dict[str, Any]:
    db, _, _ = ctx.ensure_ready()
    with db.read() as conn:
        rows = conn.execute("SELECT * FROM export_history ORDER BY created_at DESC LIMIT 50").fetchall()
    return {"history": [dict(r) for r in rows]}


@app.delete("/api/export/history/{history_id}")
def api_delete_export_history(history_id: int) -> dict[str, Any]:
    db, _, _ = ctx.ensure_ready()
    with db.write() as conn:
        cur = conn.execute("DELETE FROM export_history WHERE id=?", (int(history_id),))
    return {"ok": True, "deleted": cur.rowcount}


# =====================================================================
# Pre-built Static Frontend Serving (Zero Node.js on Remote PC!)
# =====================================================================

if WEB_DIST_DIR.exists() and (WEB_DIST_DIR / "index.html").exists():
    assets_dir = WEB_DIST_DIR / "assets"
    if assets_dir.exists():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

    @app.get("/{full_path:path}")
    def serve_spa(full_path: str) -> Response:
        if full_path.startswith("api/"):
            raise HTTPException(status_code=404, detail="API endpoint not found")
        target = WEB_DIST_DIR / full_path
        if full_path and target.exists() and target.is_file():
            return FileResponse(target)
        return FileResponse(
            WEB_DIST_DIR / "index.html",
            headers={"Cache-Control": "no-store, no-cache, must-revalidate"},
        )
