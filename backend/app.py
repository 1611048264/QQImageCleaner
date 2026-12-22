"""Main FastAPI application for QQPicVault (Remote 8GB NVIDIA PC + NTQQ + Million-Scale Web UI)."""

from __future__ import annotations

import hashlib
import io
import json
import mimetypes
import shutil
import time
import uuid
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, Query, Request, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps
from pydantic import BaseModel, Field

from backend.api.jobs import JobManager
from backend.config import (
    DATA_DIR,
    WEB_DIST_DIR,
    detect_hardware_info,
    get_project_dir,
    load_config,
    update_config,
)
from backend.pipeline.ai_engine import (
    SigLIP2Engine,
    run_clustering_pipeline,
    run_embed_pipeline,
    run_fused_ai_pipeline,
    run_nsfw3d_pipeline,
    run_ocr_pipeline,
    run_siglip_zero_shot_tagging,
    run_wd14_pipeline,
)
from backend.pipeline.exporter import (
    export_kept_images,
    quarantine_trash_images,
    undo_quarantine_batch,
)
from backend.pipeline.models_registry import download_model, is_model_ready, list_models_status
from backend.pipeline.ntqq import auto_detect_ntqq_dirs, browse_remote_dirs
from backend.pipeline.sample_search import run_sample_search
from backend.pipeline.scanner import run_dedup_grouping, run_scan_pipeline
from backend.storage.database import Database
from backend.storage.thumb_store import ThumbStore
from backend.storage.vector_store import VectorStore


class AppContext:
    """Holds active project storage handles and background job manager."""

    def __init__(self) -> None:
        self.jobs = JobManager()
        self.project_name: str = ""
        self.project_dir: Path = get_project_dir()
        self.db: Database | None = None
        self.thumbs: ThumbStore | None = None
        self.vectors: VectorStore | None = None
        self.switch_project(load_config().active_project)

    def switch_project(self, project_name: str) -> None:
        if self.jobs.is_running():
            raise RuntimeError("请先等待或停止当前后台任务再切换项目")
        if self.db is not None:
            self.db.close()
        if self.thumbs is not None:
            self.thumbs.close()
        if self.vectors is not None:
            self.vectors.close()

        self.project_dir = get_project_dir(project_name)
        self.project_name = self.project_dir.name
        self.db = Database(self.project_dir / "metadata.db")
        self.thumbs = ThumbStore(self.project_dir / "thumbs.lmdb")
        self.vectors = VectorStore(self.project_dir / "vectors")
        update_config({"active_project": self.project_name})

    def ensure_ready(self) -> tuple[Database, ThumbStore, VectorStore]:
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
    if cfg.access_password and request.url.path.startswith("/api/"):
        if request.url.path not in ("/api/auth/status", "/api/auth/login"):
            expected = _token_for_password(cfg.access_password)
            got = request.headers.get("x-access-token") or request.cookies.get("qqvault_token") or request.query_params.get("token")
            if got != expected:
                return JSONResponse(status_code=401, content={"detail": "需要输入远程访问密码"})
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
    batch_size_embed: int | None = None
    batch_size_tagger: int | None = None
    scan_workers: int | None = None
    thermal_throttle_ms: int | None = None
    tiny_dim_threshold: int | None = None
    tiny_size_threshold: int | None = None
    phash_hamming_threshold: int | None = None
    skip_ntqq_thumb_if_ori_exists: bool | None = None
    hf_mirror: str | None = None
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
    min_dup_count: int | None = None
    rel_month: str | None = None
    cluster_id: int | None = None
    dup_group_id: int | None = None
    primary_only: bool = False
    only_duplicates: bool = False
    only_extra_duplicates: bool = False
    only_corrupted: bool = False
    is_animated: bool | None = None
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


class SampleLabelReq(BaseModel):
    image_id: int
    label: int  # +1 positive, -1 hard negative, 0 clear


class SampleApplyReq(BaseModel):
    image_ids: list[int]
    mark_keep: bool = True
    tag_name: str = ""


class PipelineScopeReq(BaseModel):
    scope: str = "default"
    n_clusters: int | None = None


class FusedPipelineReq(BaseModel):
    enable_embed: bool = True
    enable_wd14: bool = True
    enable_nsfw3d: bool = True
    enable_cluster: bool = True
    skip_junk_tiny: bool = True


class ExportKeepReq(BaseModel):
    sfw_dir: str
    nsfw_dir: str = ""
    transfer_mode: str = "hardlink"
    include_status: str = "keep"
    write_tag_txt: bool = True
    write_eagle_json: bool = True
    separate_nsfw: bool = True
    only_primary_dup: bool = True


class QuarantineReq(BaseModel):
    quarantine_dir: str
    dry_run: bool = True


class UndoReq(BaseModel):
    manifest_path: str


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
    projects = sorted([p.name for p in proj_root.iterdir() if p.is_dir()]) if proj_root.exists() else [ctx.project_name]
    return {
        "hardware": detect_hardware_info(),
        "config": cfg.model_dump(),
        "active_project": ctx.project_name,
        "projects": projects,
        "storage": {
            "project_dir": str(ctx.project_dir),
            "thumbs": thumbs.stats(),
            "vectors": vectors.stats(),
        },
        "models_ready": {m["id"]: m["ready"] for m in list_models_status()},
    }


@app.post("/api/system/config")
def save_system_config(req: ConfigPatchReq) -> dict[str, Any]:
    cfg = update_config(req.model_dump(exclude_none=True))
    return {"ok": True, "config": cfg.model_dump()}


@app.post("/api/system/projects/{project_name}")
def switch_project(project_name: str) -> dict[str, Any]:
    try:
        ctx.switch_project(project_name)
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return {"ok": True, "active_project": ctx.project_name}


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
    sort_by = req.sort_by

    if req.semantic_query and req.semantic_query.strip():
        if vectors.count == 0 or not is_model_ready("siglip2"):
            raise HTTPException(
                status_code=400,
                detail="开放语义搜图需要先下载 SigLIP 2 模型并完成特征提取（也可使用标签筛选或 OCR 搜字）",
            )
        cfg = load_config()
        siglip = SigLIP2Engine(device="cpu", load_vision=False, load_text=True)
        try:
            q_vec = siglip.encode_texts([req.semantic_query.strip()])[0]
        finally:
            siglip.close()
        candidate_scores = vectors.search_siglip(q_vec, top_k=req.semantic_top_k)
        if sort_by == "id":
            sort_by = "score"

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
        min_dup_count=req.min_dup_count,
        rel_month=req.rel_month,
        cluster_id=req.cluster_id,
        dup_group_id=req.dup_group_id,
        primary_only=req.primary_only,
        only_duplicates=req.only_duplicates,
        only_extra_duplicates=req.only_extra_duplicates,
        only_corrupted=req.only_corrupted,
        is_animated=req.is_animated,
        ocr_query=req.ocr_query,
        preset=req.preset,
        candidate_scores=candidate_scores,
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
def get_image_thumb(image_id: int) -> Response:
    _, thumbs, _ = ctx.ensure_ready()
    data = thumbs.get(image_id)
    if not data:
        raise HTTPException(status_code=404, detail="缩略图不存在")
    return Response(
        content=data,
        media_type="image/webp",
        headers={"Cache-Control": "public, max-age=86400"},
    )


@app.get("/api/images/{image_id}/preview")
def get_image_preview(image_id: int, max_side: int = Query(default=1600, ge=256, le=3840)) -> Response:
    """Bandwidth-friendly medium WebP preview for remote lightbox viewing."""
    db, thumbs, _ = ctx.ensure_ready()
    detail = db.get_image_detail(image_id)
    if not detail:
        raise HTTPException(status_code=404, detail="图片不存在")
    src = Path(detail["path"])
    if not src.exists():
        # Fall back to cached LMDB thumb
        t = thumbs.get(image_id)
        if t:
            return Response(content=t, media_type="image/webp")
        raise HTTPException(status_code=404, detail="原图文件已不存在")

    # Serve animated GIFs directly so animation plays in lightbox
    if detail.get("is_animated") and detail.get("file_size", 0) <= 8 * 1024 * 1024:
        mt = mimetypes.guess_type("x" + (detail.get("real_ext") or ".gif"))[0] or "image/gif"
        return Response(content=src.read_bytes(), media_type=mt)

    try:
        raw = src.read_bytes()
        with Image.open(io.BytesIO(raw)) as im:
            im.seek(0)
            rgb = ImageOps.exif_transpose(im).convert("RGB")
            if max(rgb.size) > max_side:
                rgb.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            rgb.save(buf, format="WEBP", quality=86, method=4)
            return Response(
                content=buf.getvalue(),
                media_type="image/webp",
                headers={"Cache-Control": "public, max-age=3600"},
            )
    except Exception:
        t = thumbs.get(image_id)
        if t:
            return Response(content=t, media_type="image/webp")
        raise HTTPException(status_code=500, detail="解码预览图失败")


@app.get("/api/images/{image_id}/original")
def get_image_original(image_id: int) -> Response:
    db, _, _ = ctx.ensure_ready()
    detail = db.get_image_detail(image_id)
    if not detail:
        raise HTTPException(status_code=404, detail="图片不存在")
    src = Path(detail["path"])
    if not src.exists():
        raise HTTPException(status_code=404, detail="原图文件不存在")
    ext = detail.get("real_ext") or src.suffix or ".jpg"
    mt = mimetypes.guess_type("file" + ext)[0] or "application/octet-stream"
    return FileResponse(src, media_type=mt, filename=src.stem + ext)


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
    tname = req.tag_name.strip()
    if not tname:
        raise HTTPException(status_code=400, detail="标签名不能为空")
    if ":" not in tname:
        tname = f"user:{tname}"
    zh = req.zh_name.strip() or tname.split(":", 1)[-1]
    tmap = db.ensure_tags([(tname, zh, "user")])
    tid = tmap[tname]

    if req.action == "remove":
        with db.write() as conn:
            for i in range(0, len(req.image_ids), 500):
                chunk = req.image_ids[i : i + 500]
                ph = ",".join("?" * len(chunk))
                conn.execute(
                    f"DELETE FROM image_tags WHERE tag_id=? AND image_id IN ({ph})",
                    [tid, *chunk],
                )
        return {"ok": True, "action": "remove", "count": len(req.image_ids)}

    db.upsert_image_tags([(iid, tid, 1.0, "user") for iid in req.image_ids])
    return {"ok": True, "action": "add", "count": len(req.image_ids), "tag_name": tname}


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
    siglip = SigLIP2Engine(device="cpu", load_vision=False, load_text=True)
    try:
        q_vec = siglip.encode_texts([req.prompt.strip()])[0]
    finally:
        siglip.close()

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
    hide_nsfw: bool = True,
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
        sort_by=sort_by,
        sort_dir=sort_dir,
        preview_limit=max(1, min(preview_limit, 24)),
    )


@app.get("/api/duplicates")
def api_duplicates(
    page: int = 1,
    page_size: int = 36,
    hide_nsfw: bool = True,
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
            top_k=req.top_k,
            use_active_learning=req.use_active_learning,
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
    zh = proj["name"]
    tmap = db.ensure_tags([(tname, zh, "user")])
    tid = tmap[tname]
    db.upsert_image_tags([(iid, tid, 1.0, "sample_lab") for iid in req.image_ids])
    kept = db.batch_update_status(req.image_ids, "keep") if req.mark_keep else 0
    return {"ok": True, "tagged": len(req.image_ids), "kept": kept, "tag_name": tname}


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
    return ctx.jobs.status()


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
def api_start_cluster(req: PipelineScopeReq = PipelineScopeReq()) -> dict[str, Any]:
    db, _, vectors = ctx.ensure_ready()
    try:
        return ctx.jobs.start(
            "cluster",
            lambda _s, _p, prog: run_clustering_pipeline(
                db, vectors, n_clusters=req.n_clusters, on_progress=prog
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
    try:
        return ctx.jobs.start(
            "ocr",
            lambda stop, _p, prog: run_ocr_pipeline(
                db, cfg, scope=scope, stop_event=stop, on_progress=prog
            ),
            lane="cpu",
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
    return export_kept_images(
        db,
        sfw_dir=req.sfw_dir,
        nsfw_dir=req.nsfw_dir,
        transfer_mode=req.transfer_mode,
        include_status=req.include_status,
        write_tag_txt=req.write_tag_txt,
        write_eagle_json=req.write_eagle_json,
        separate_nsfw=req.separate_nsfw,
        only_primary_dup=req.only_primary_dup,
    )


@app.post("/api/export/quarantine")
def api_quarantine(req: QuarantineReq) -> dict[str, Any]:
    db, _, _ = ctx.ensure_ready()
    if not req.quarantine_dir.strip():
        raise HTTPException(status_code=400, detail="请指定隔离区目录")
    return quarantine_trash_images(db, quarantine_dir=req.quarantine_dir, dry_run=req.dry_run)


@app.post("/api/export/undo")
def api_undo_quarantine(req: UndoReq) -> dict[str, Any]:
    try:
        return undo_quarantine_batch(req.manifest_path)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/api/export/history")
def api_export_history() -> dict[str, Any]:
    db, _, _ = ctx.ensure_ready()
    with db.read() as conn:
        rows = conn.execute("SELECT * FROM export_history ORDER BY created_at DESC LIMIT 50").fetchall()
    return {"history": [dict(r) for r in rows]}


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
        return FileResponse(WEB_DIST_DIR / "index.html")
