"""
Custom Feature Precision Search & Full-Library Active Learning Engine:
  Supports 3 seamless entry paths (any combination works!):
    1. Reference Sample Crops: upload 1..20 sample images, draw bounding boxes + optional GrabCut mask
       -> MaxSim retrieval across SigLIP 2 global + DINOv2 global + 1+4 local tiles.
    2. Text Cold-Start: enter a Chinese/English feature description -> zero-shot SigLIP 2 candidates
       (zero uploaded sample images needed!).
    3. Direct Manual Labeling from Gallery / Lightbox / Active-Learning Queues:
       mark >= 2 positive (+1) and >= 2 hard-negative (-1) images -> 2-second calibrated
       LogisticRegression classifier over combined SigLIP 2 + DINOv2 + 1+4 tile features ->
       scans the ENTIRE vector library (no 4000-image cap!), persists weights to feature_model.npz,
       exposes active-learning queues (top / uncertain boundary / labeled), and supports full-library
       one-click tagging + keep/trash!
"""

from __future__ import annotations

import inspect
import io
import json
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageOps
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler

from backend.config import AppConfig, resolve_engine_device
from backend.memory_guard import trim_process_memory
from backend.pipeline.ai_engine import DINOv2Engine, SigLIP2Engine
from backend.pipeline.geometry import GEOM_DIM, TIME_DIM, build_geometry_features, build_time_features
from backend.pipeline.models_registry import is_model_ready
from backend.storage.database import Database
from backend.storage.vector_store import VectorStore


TILE_LABELS = {
    -1: "整图主体",
    0: "左上区域",
    1: "右上区域",
    2: "左下区域",
    3: "右下区域",
}


def _feature_model_path(project_dir: Path, project_id: int) -> Path:
    d = project_dir / "samples" / str(project_id)
    d.mkdir(parents=True, exist_ok=True)
    return d / "feature_model.npz"


def _sigmoid_score_numpy(
    x: np.ndarray,
    mean: np.ndarray,
    scale: np.ndarray,
    coef: np.ndarray,
    intercept: np.ndarray,
) -> np.ndarray:
    xs = (x - mean) / scale
    logits = xs @ coef[0] + intercept[0]
    return (1.0 / (1.0 + np.exp(-np.clip(logits, -40.0, 40.0)))).astype(np.float32)


def crop_and_mask_sample(
    file_path: Path,
    crop_box: list[float] | None = None,
    use_fg_mask: bool = False,
) -> Image.Image:
    """Crop normalized [x1,y1,x2,y2] target region and optionally strip background via GrabCut."""
    raw = file_path.read_bytes()
    with Image.open(io.BytesIO(raw)) as im:
        im.seek(0)
        rgb = ImageOps.exif_transpose(im).convert("RGB")

    w, h = rgb.size
    if crop_box and len(crop_box) == 4:
        x1 = max(0, min(w - 1, int(round(crop_box[0] * w))))
        y1 = max(0, min(h - 1, int(round(crop_box[1] * h))))
        x2 = max(x1 + 4, min(w, int(round(crop_box[2] * w))))
        y2 = max(y1 + 4, min(h, int(round(crop_box[3] * h))))
        rgb = rgb.crop((x1, y1, x2, y2))

    if use_fg_mask:
        arr = np.asarray(rgb, dtype=np.uint8)
        ch, cw = arr.shape[:2]
        if cw >= 32 and ch >= 32:
            scale = min(1.0, 320.0 / max(cw, ch))
            sw, sh = max(16, int(cw * scale)), max(16, int(ch * scale))
            small = cv2.resize(arr, (sw, sh), interpolation=cv2.INTER_AREA)
            mask = np.zeros((sh, sw), np.uint8)
            margin_x = max(2, int(sw * 0.06))
            margin_y = max(2, int(sh * 0.06))
            rect = (margin_x, margin_y, max(4, sw - 2 * margin_x), max(4, sh - 2 * margin_y))
            bgd = np.zeros((1, 65), np.float64)
            fgd = np.zeros((1, 65), np.float64)
            try:
                cv2.grabCut(small, mask, rect, bgd, fgd, 3, cv2.GC_INIT_WITH_RECT)
                fg = np.where((mask == 2) | (mask == 0), 0, 1).astype(np.uint8)
                fg_ratio = float(fg.mean())
                if 0.10 <= fg_ratio <= 0.95:
                    fg_full = cv2.resize(fg, (cw, ch), interpolation=cv2.INTER_LINEAR)[:, :, None]
                    bg_gray = np.full_like(arr, 128)
                    composited = (arr * fg_full + bg_gray * (1 - fg_full)).astype(np.uint8)
                    rgb = Image.fromarray(composited)
            except Exception:
                pass

    return rgb


def _hydrate_hits(
    db: Database,
    hit_entries: list[dict[str, Any]],
    label_map: dict[int, int],
) -> list[dict[str, Any]]:
    hit_ids = [int(h["image_id"]) for h in hit_entries]
    meta_by_id: dict[int, dict[str, Any]] = {}
    if hit_ids:
        with db.read() as conn:
            for start in range(0, len(hit_ids), 500):
                chunk = hit_ids[start : start + 500]
                ph = ",".join("?" * len(chunk))
                rows = conn.execute(
                    f"""
                    SELECT id, filename, file_size, width, height, info_score, aesthetic_score,
                           primary_category, nsfw_rating, nsfw_medium, user_status, rel_month
                    FROM images WHERE id IN ({ph}) AND corrupted = 0
                    """,
                    chunk,
                ).fetchall()
                for r in rows:
                    meta_by_id[int(r["id"])] = dict(r)

    enriched: list[dict[str, Any]] = []
    for h in hit_entries:
        iid = int(h["image_id"])
        m = meta_by_id.get(iid)
        if not m:
            continue
        m["match_score"] = round(float(h["score"]), 4)
        m["raw_sim"] = round(float(h.get("raw_sim", h["score"])), 4)
        m["al_prob"] = h.get("al_prob")
        m["best_tile"] = int(h.get("best_tile", -1))
        m["best_tile_label"] = h.get("best_tile_label") or TILE_LABELS.get(int(h.get("best_tile", -1)), "全库模型")
        m["sample_label"] = label_map.get(iid, 0)
        enriched.append(m)
    return enriched


def _fetch_geom_map(db: Database, image_ids: list[int]) -> dict[int, tuple[int, int, int]]:
    out: dict[int, tuple[int, int, int]] = {}
    if not image_ids:
        return out
    with db.read() as conn:
        for i in range(0, len(image_ids), 500):
            chunk = image_ids[i : i + 500]
            ph = ",".join("?" * len(chunk))
            for r in conn.execute(
                f"SELECT id, width, height, file_size, mtime FROM images WHERE id IN ({ph})", chunk
            ).fetchall():
                out[int(r["id"])] = (
                    int(r["width"] or 0),
                    int(r["height"] or 0),
                    int(r["file_size"] or 0),
                    float(r["mtime"] or 0.0),
                )
    return out


def _train_feature_classifier(
    db: Database,
    vectors: VectorStore,
    pos_ids: list[int],
    neg_ids: list[int],
    reg_c: float,
    save_path: Path,
    *,
    use_geometry: bool = False,
    geom_weight: float = 0.30,
    use_mtime: bool = False,
    time_weight: float = 0.25,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    id2idx = vectors.id_to_index_map()
    train_indices: list[int] = []
    train_ids: list[int] = []
    train_y: list[int] = []
    for iid in pos_ids:
        if iid in id2idx:
            train_indices.append(id2idx[iid])
            train_ids.append(iid)
            train_y.append(1)
    for iid in neg_ids:
        if iid in id2idx:
            train_indices.append(id2idx[iid])
            train_ids.append(iid)
            train_y.append(0)

    n_pos = sum(train_y)
    n_neg = len(train_y) - n_pos
    if n_pos < 2 or n_neg < 2:
        raise ValueError(
            f"有效已向量化标注样本不足（当前正样本 {n_pos} / 负样本 {n_neg}），至少需要正、负各 ≥ 2 张"
        )

    x_vis = vectors.get_combined_features(train_indices)
    vis_dim = int(x_vis.shape[1])
    y_train = np.asarray(train_y, dtype=np.int32)

    gw = max(0.0, min(1.0, float(geom_weight))) if use_geometry else 0.0
    tw = max(0.0, min(1.0, float(time_weight))) if use_mtime else 0.0
    eff_geom = bool(use_geometry and gw > 1e-4)
    eff_time = bool(use_mtime and tw > 1e-4)

    feat_parts = [x_vis]
    g_slice: slice | None = None
    t_slice: slice | None = None
    g_factor = 1.0
    t_factor = 1.0
    cur_col = vis_dim
    gmap = _fetch_geom_map(db, train_ids) if (eff_geom or eff_time) else {}
    if eff_geom:
        tw_l = [gmap.get(i, (0, 0, 0, 0.0))[0] for i in train_ids]
        th_l = [gmap.get(i, (0, 0, 0, 0.0))[1] for i in train_ids]
        tsz_l = [gmap.get(i, (0, 0, 0, 0.0))[2] for i in train_ids]
        feat_parts.append(build_geometry_features(tw_l, th_l, tsz_l))
        g_slice = slice(cur_col, cur_col + GEOM_DIM)
        g_factor = float(np.sqrt(max(1.0, vis_dim / float(GEOM_DIM)) * gw))
        cur_col += GEOM_DIM
    if eff_time:
        tmt_l = [gmap.get(i, (0, 0, 0, 0.0))[3] for i in train_ids]
        feat_parts.append(build_time_features(tmt_l))
        t_slice = slice(cur_col, cur_col + TIME_DIM)
        t_factor = float(np.sqrt(max(1.0, vis_dim / float(TIME_DIM)) * tw))
        cur_col += TIME_DIM
    x_train = np.concatenate(feat_parts, axis=1) if len(feat_parts) > 1 else x_vis

    scaler = StandardScaler()
    x_train_s = scaler.fit_transform(x_train)
    if g_slice is not None:
        x_train_s[:, g_slice] *= g_factor
    if t_slice is not None:
        x_train_s[:, t_slice] *= t_factor
    c_val = max(0.05, min(20.0, float(reg_c)))
    lr_params = inspect.signature(LogisticRegression.__init__).parameters
    if "alpha" in lr_params:
        clf = LogisticRegression(alpha=1.0 / c_val, max_iter=600, class_weight="balanced")
    else:
        clf = LogisticRegression(C=c_val, max_iter=600, class_weight="balanced")

    min_cls = min(n_pos, n_neg)
    cv_acc: float | None = None
    if min_cls >= 3:
        try:
            skf = StratifiedKFold(n_splits=min(5, min_cls), shuffle=True, random_state=42)
            cv_acc = round(float(cross_val_score(clf, x_train_s, y_train, cv=skf, scoring="accuracy").mean()), 4)
        except Exception:
            cv_acc = None

    clf.fit(x_train_s, y_train)
    train_acc = round(float(clf.score(x_train_s, y_train)), 4)

    mean_arr = scaler.mean_.astype(np.float32)
    scale_arr = np.where(scaler.scale_ > 1e-8, scaler.scale_, 1.0).astype(np.float32)
    if g_slice is not None:
        scale_arr[g_slice] /= g_factor
    if t_slice is not None:
        scale_arr[t_slice] /= t_factor
    coef_arr = clf.coef_.astype(np.float32)
    intercept_arr = clf.intercept_.astype(np.float32)
    np.savez(
        save_path,
        mean=mean_arr,
        scale=scale_arr,
        coef=coef_arr,
        intercept=intercept_arr,
        use_geometry=np.int8(1 if eff_geom else 0),
        use_mtime=np.int8(1 if eff_time else 0),
    )

    meta = {
        "pos_count": n_pos,
        "neg_count": n_neg,
        "reg_c": c_val,
        "use_geometry": eff_geom,
        "geom_weight": round(gw, 3),
        "use_mtime": eff_time,
        "time_weight": round(tw, 3),
        "train_accuracy": train_acc,
        "cv_accuracy": cv_acc,
        "trained_at": time.time(),
    }
    return mean_arr, scale_arr, coef_arr, intercept_arr, meta


def _score_entire_library(
    db: Database,
    vectors: VectorStore,
    mean_arr: np.ndarray,
    scale_arr: np.ndarray,
    coef_arr: np.ndarray,
    intercept_arr: np.ndarray,
    *,
    use_geometry: bool | None = None,
    use_mtime: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Score every alive embedded image in SQLite with the trained feature classifier (chunked BLAS)."""
    with db.read() as conn:
        alive_map = {
            int(r["id"]): (
                int(r["width"] or 0),
                int(r["height"] or 0),
                int(r["file_size"] or 0),
                float(r["mtime"] or 0.0),
            )
            for r in conn.execute(
                "SELECT id, width, height, file_size, mtime FROM images WHERE corrupted=0 AND embedding_idx >= 0"
            ).fetchall()
        }

    id2idx = vectors.id_to_index_map()
    pairs = sorted((eidx, iid) for iid, eidx in id2idx.items() if iid in alive_map)
    n = len(pairs)
    if n == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32)

    idx_arr = np.fromiter((p[0] for p in pairs), dtype=np.int64, count=n)
    id_arr = np.fromiter((p[1] for p in pairs), dtype=np.int64, count=n)
    probs = np.empty(n, dtype=np.float32)

    chunk_size = 32768
    for s in range(0, n, chunk_size):
        e = min(s + chunk_size, n)
        x_b = vectors.get_combined_features(idx_arr[s:e])
        need_g = (
            use_geometry
            if use_geometry is not None
            else (int(mean_arr.shape[0]) == x_b.shape[1] + GEOM_DIM)
        )
        parts = [x_b]
        sub_ids = id_arr[s:e].tolist() if (need_g or use_mtime) else []
        if need_g:
            gw_b = [alive_map[i][0] for i in sub_ids]
            gh_b = [alive_map[i][1] for i in sub_ids]
            gsz_b = [alive_map[i][2] for i in sub_ids]
            parts.append(build_geometry_features(gw_b, gh_b, gsz_b))
        if use_mtime:
            gmt_b = [alive_map[i][3] for i in sub_ids]
            parts.append(build_time_features(gmt_b))
        if len(parts) > 1:
            x_b = np.concatenate(parts, axis=1)
        probs[s:e] = _sigmoid_score_numpy(x_b, mean_arr, scale_arr, coef_arr, intercept_arr)

    return id_arr, probs


def run_sample_search(
    db: Database,
    vectors: VectorStore,
    project_id: int,
    cfg: AppConfig,
    *,
    project_dir: Path | None = None,
    top_k: int = 600,
    use_active_learning: bool = True,
    text_query: str = "",
    queue_mode: str = "top",  # top | uncertain | labeled
    reg_c: float = 0.5,
    full_library_scan: bool = True,
    use_geometry: bool = False,
    geom_weight: float = 0.30,
    use_mtime: bool = False,
    time_weight: float = 0.25,
) -> dict[str, Any]:
    """
    Unified Custom Feature Search & Active-Learning Trainer:
      - `queue_mode == "labeled"`: immediately inspect all manually labeled (+1 / -1) images.
      - If `use_active_learning` & `pos >= 2` & `neg >= 2` & `full_library_scan`:
        trains calibrated classifier on combined SigLIP2+DINOv2+tiles, persists weights, and
        scores the ENTIRE embedded library in ~1-3s (works with OR without uploaded sample images!).
      - If `text_query` provided (and not yet enough labels for full classifier):
        cold-starts with SigLIP 2 text-to-image search (0 uploaded sample images needed!).
      - Otherwise uses uploaded cropped/masked sample images via 1+4 local tile MaxSim.
    """
    t0 = time.time()
    if vectors.count == 0:
        raise RuntimeError("向量库为空，请先在「扫描 · AI · 模型」运行「提取 SigLIP2 + DINOv2 特征」")

    with db.read() as conn:
        proj = conn.execute("SELECT * FROM sample_projects WHERE id=?", (project_id,)).fetchone()
        if not proj:
            raise ValueError("特征识别任务不存在")
        items = conn.execute(
            "SELECT * FROM sample_items WHERE project_id=? ORDER BY id ASC", (project_id,)
        ).fetchall()
        label_rows = conn.execute(
            "SELECT image_id, label, updated_at FROM sample_labels WHERE project_id=? ORDER BY updated_at DESC",
            (project_id,),
        ).fetchall()

    label_map = {int(r["image_id"]): int(r["label"]) for r in label_rows}
    pos_ids = [iid for iid, lbl in label_map.items() if lbl > 0]
    neg_ids = [iid for iid, lbl in label_map.items() if lbl < 0]

    # Mode 0: Inspect manually labeled dataset directly
    if queue_mode == "labeled":
        entries = [
            {
                "image_id": int(r["image_id"]),
                "score": 1.0 if int(r["label"]) > 0 else 0.0,
                "best_tile": -1,
                "best_tile_label": "已标正样本" if int(r["label"]) > 0 else "已标负样本",
            }
            for r in label_rows[: max(1, min(2000, top_k))]
        ]
        return {
            "project": dict(proj),
            "results": _hydrate_hits(db, entries, label_map),
            "active_learning_used": False,
            "full_library_scanned": False,
            "search_mode": "labeled",
            "queue_mode": "labeled",
            "pos_count": len(pos_ids),
            "neg_count": len(neg_ids),
            "elapsed_sec": round(time.time() - t0, 2),
        }

    # Mode 1: Full-Library Active Learning Classifier (works with OR without sample images!)
    if use_active_learning and full_library_scan and len(pos_ids) >= 2 and len(neg_ids) >= 2:
        save_path = (
            _feature_model_path(project_dir, project_id)
            if project_dir is not None
            else Path(f"feature_model_{project_id}.npz")
        )
        mean_arr, scale_arr, coef_arr, intercept_arr, clf_meta = _train_feature_classifier(
            db,
            vectors,
            pos_ids,
            neg_ids,
            reg_c,
            save_path,
            use_geometry=use_geometry,
            geom_weight=geom_weight,
            use_mtime=use_mtime,
            time_weight=time_weight,
        )
        id_arr, probs = _score_entire_library(
            db,
            vectors,
            mean_arr,
            scale_arr,
            coef_arr,
            intercept_arr,
            use_geometry=bool(clf_meta.get("use_geometry")),
            use_mtime=bool(clf_meta.get("use_mtime")),
        )

        # Compute full-library threshold counts so user knows exact total across whole DB
        threshold_counts = {
            "50": int(np.sum(probs >= 0.50)),
            "65": int(np.sum(probs >= 0.65)),
            "80": int(np.sum(probs >= 0.80)),
            "90": int(np.sum(probs >= 0.90)),
        }
        clf_meta["scanned_total"] = int(len(id_arr))
        clf_meta["threshold_counts"] = threshold_counts
        with db.write() as conn:
            conn.execute(
                "UPDATE sample_projects SET classifier_meta=?, updated_at=? WHERE id=?",
                (json.dumps(clf_meta, ensure_ascii=False), time.time(), project_id),
            )

        n_all = len(id_arr)
        k_ret = min(max(1, top_k), n_all)
        entries: list[dict[str, Any]] = []
        if n_all > 0:
            if queue_mode == "uncertain":
                # Prioritize unlabeled images closest to 0.50 decision boundary!
                unlabeled_mask = np.fromiter(
                    (int(iid) not in label_map for iid in id_arr), dtype=bool, count=n_all
                )
                cand_pos = np.where(unlabeled_mask)[0]
                if len(cand_pos) == 0:
                    cand_pos = np.arange(n_all)
                dist = np.abs(probs[cand_pos] - 0.50)
                k_u = min(k_ret, len(cand_pos))
                picked = cand_pos[np.argpartition(dist, k_u - 1)[:k_u]]
                picked = picked[np.argsort(np.abs(probs[picked] - 0.50))]
                tag_lbl = "边界疑难图"
            else:
                picked = np.argpartition(probs, -k_ret)[-k_ret:]
                picked = picked[np.argsort(-probs[picked])]
                tag_lbl = "专属分类器"

            entries = [
                {
                    "image_id": int(id_arr[p]),
                    "score": float(probs[p]),
                    "al_prob": round(float(probs[p]), 4),
                    "best_tile": -1,
                    "best_tile_label": tag_lbl,
                }
                for p in picked
            ]

        return {
            "project": dict(proj),
            "results": _hydrate_hits(db, entries, label_map),
            "active_learning_used": True,
            "full_library_scanned": True,
            "search_mode": "full_classifier",
            "queue_mode": queue_mode,
            "scanned_total": n_all,
            "threshold_counts": threshold_counts,
            "pos_count": len(pos_ids),
            "neg_count": len(neg_ids),
            "classifier_meta": clf_meta,
            "elapsed_sec": round(time.time() - t0, 2),
        }

    # Mode 2: Text Cold-Start Search (zero sample images needed!)
    if text_query and text_query.strip():
        if not is_model_ready("siglip2"):
            raise RuntimeError("文字初筛需要 SigLIP 2 模型，请先在「模型管理」下载")
        text_dev = resolve_engine_device(cfg, cfg.siglip_text_use_gpu)
        siglip = SigLIP2Engine(device=text_dev, text_device=text_dev, load_vision=False, load_text=True)
        try:
            q_vec = siglip.encode_texts([text_query.strip()])[0]
        finally:
            siglip.close()
            trim_process_memory(db, trim_working_set=True)

        hits_dict = vectors.search_siglip(q_vec, top_k=max(200, min(2000, top_k)))
        if not hits_dict:
            return {
                "project": dict(proj),
                "results": [],
                "active_learning_used": False,
                "full_library_scanned": False,
                "search_mode": "text_coldstart",
                "queue_mode": queue_mode,
                "pos_count": len(pos_ids),
                "neg_count": len(neg_ids),
                "elapsed_sec": round(time.time() - t0, 2),
            }

        # Rescale SigLIP text-image cosine scores into intuitive [0.20, 0.98] display range
        vals = np.asarray(list(hits_dict.values()), dtype=np.float32)
        vmin, vmax = float(vals.min()), float(vals.max())
        span = max(vmax - vmin, 1e-4)
        entries = []
        for iid, raw_sc in hits_dict.items():
            norm_sc = 0.25 + 0.72 * ((float(raw_sc) - vmin) / span)
            entries.append(
                {
                    "image_id": int(iid),
                    "score": norm_sc,
                    "raw_sim": float(raw_sc),
                    "best_tile": -1,
                    "best_tile_label": "文字初筛",
                }
            )
        return {
            "project": dict(proj),
            "results": _hydrate_hits(db, entries, label_map),
            "active_learning_used": False,
            "full_library_scanned": False,
            "search_mode": "text_coldstart",
            "queue_mode": queue_mode,
            "pos_count": len(pos_ids),
            "neg_count": len(neg_ids),
            "elapsed_sec": round(time.time() - t0, 2),
        }

    # Mode 3: Uploaded Cropped Sample Image 1+4 Tile MaxSim Search
    if not items:
        raise ValueError(
            "还没有参考样本或足够的人工标注：您可以①输入特征文字进行「文字初筛」，②上传参考样本图，或③在图库中勾选 ≥2 正样本 + ≥2 负样本后直接训练！"
        )

    if not is_model_ready("siglip2"):
        raise RuntimeError("缺少 SigLIP 2 模型，请先下载模型")

    sample_imgs: list[Image.Image] = []
    for it in items:
        p = Path(it["file_path"])
        if not p.exists():
            continue
        try:
            box = json.loads(it["crop_box"])
        except Exception:
            box = [0, 0, 1, 1]
        sample_imgs.append(crop_and_mask_sample(p, box, bool(it["use_fg_mask"])))

    if not sample_imgs:
        return {
            "project": dict(proj),
            "results": [],
            "active_learning_used": False,
            "full_library_scanned": False,
            "search_mode": "sample_crop",
            "queue_mode": queue_mode,
            "pos_count": len(pos_ids),
            "neg_count": len(neg_ids),
            "elapsed_sec": round(time.time() - t0, 2),
        }

    q_dino = None
    try:
        siglip = SigLIP2Engine(
            device=resolve_engine_device(cfg, cfg.siglip_vision_use_gpu),
            text_device=resolve_engine_device(cfg, cfg.siglip_text_use_gpu),
        )
        try:
            q_sig = siglip.encode_images(sample_imgs)
        finally:
            siglip.close()

        if is_model_ready("dinov2"):
            dino = DINOv2Engine(device=resolve_engine_device(cfg, cfg.dinov2_use_gpu))
            try:
                q_dino = dino.encode_images(sample_imgs)
            finally:
                dino.close()
    finally:
        for simg in sample_imgs:
            try:
                simg.close()
            except Exception:
                pass
        sample_imgs.clear()
        trim_process_memory(db, trim_working_set=True)

    recall_k = min(max(top_k * 4, 4000), vectors.count)
    raw_hits = vectors.search_sample_multimodal(q_sig, q_dino, top_k=recall_k)

    active_used = False
    classifier_meta: dict[str, Any] = {"pos_count": len(pos_ids), "neg_count": len(neg_ids)}

    if use_active_learning and len(pos_ids) >= 2 and len(neg_ids) >= 2:
        save_path = (
            _feature_model_path(project_dir, project_id)
            if project_dir is not None
            else Path(f"feature_model_{project_id}.npz")
        )
        mean_arr, scale_arr, coef_arr, intercept_arr, classifier_meta = _train_feature_classifier(
            db,
            vectors,
            pos_ids,
            neg_ids,
            reg_c,
            save_path,
            use_geometry=use_geometry,
            geom_weight=geom_weight,
            use_mtime=use_mtime,
            time_weight=time_weight,
        )
        cand_emb_idx = [h["emb_idx"] for h in raw_hits]
        x_cand = vectors.get_combined_features(cand_emb_idx)
        c_has_g = bool(classifier_meta.get("use_geometry"))
        c_has_t = bool(classifier_meta.get("use_mtime"))
        if c_has_g or c_has_t:
            cand_ids = [int(h["image_id"]) for h in raw_hits]
            gmap = _fetch_geom_map(db, cand_ids)
            c_parts = [x_cand]
            if c_has_g:
                c_parts.append(
                    build_geometry_features(
                        [gmap.get(i, (0, 0, 0, 0.0))[0] for i in cand_ids],
                        [gmap.get(i, (0, 0, 0, 0.0))[1] for i in cand_ids],
                        [gmap.get(i, (0, 0, 0, 0.0))[2] for i in cand_ids],
                    )
                )
            if c_has_t:
                c_parts.append(build_time_features([gmap.get(i, (0, 0, 0, 0.0))[3] for i in cand_ids]))
            x_cand = np.concatenate(c_parts, axis=1)
        probs = _sigmoid_score_numpy(x_cand, mean_arr, scale_arr, coef_arr, intercept_arr)
        for h, prob in zip(raw_hits, probs):
            h["raw_sim"] = h["score"]
            h["al_prob"] = round(float(prob), 4)
            h["score"] = round(float(0.75 * float(prob) + 0.25 * max(0.0, h["raw_sim"])), 4)
        raw_hits.sort(key=lambda x: x["score"], reverse=True)
        active_used = True
        with db.write() as conn:
            conn.execute(
                "UPDATE sample_projects SET classifier_meta=?, updated_at=? WHERE id=?",
                (json.dumps(classifier_meta, ensure_ascii=False), time.time(), project_id),
            )

    final_hits = raw_hits[:top_k]
    return {
        "project": dict(proj),
        "results": _hydrate_hits(db, final_hits, label_map),
        "active_learning_used": active_used,
        "full_library_scanned": False,
        "search_mode": "sample_crop",
        "queue_mode": queue_mode,
        "pos_count": len(pos_ids),
        "neg_count": len(neg_ids),
        "classifier_meta": classifier_meta,
        "elapsed_sec": round(time.time() - t0, 2),
    }


def apply_feature_model_to_library(
    db: Database,
    vectors: VectorStore,
    project_dir: Path,
    project_id: int,
    *,
    min_score: float = 0.65,
    target_status: str = "none",  # none | keep | trash | unreviewed
    add_tag: bool = True,
    tag_name: str = "",
    reg_c: float = 0.5,
    use_geometry: bool = False,
    geom_weight: float = 0.30,
    use_mtime: bool = False,
    time_weight: float = 0.25,
    include_labeled_pos: bool = True,
    exclude_labeled_neg: bool = True,
) -> dict[str, Any]:
    """
    Apply a feature project's trained classifier across the ENTIRE vector library (no 400-image cap!),
    tagging and/or updating review status on every matching image in ~1-3s.
    """
    t0 = time.time()
    if vectors.count == 0:
        raise RuntimeError("向量库为空，请先提取图片向量")

    with db.read() as conn:
        proj = conn.execute("SELECT * FROM sample_projects WHERE id=?", (project_id,)).fetchone()
        if not proj:
            raise ValueError("特征识别任务不存在")
        label_rows = conn.execute(
            "SELECT image_id, label FROM sample_labels WHERE project_id=?", (project_id,)
        ).fetchall()

    label_map = {int(r["image_id"]): int(r["label"]) for r in label_rows}
    pos_ids = [iid for iid, lbl in label_map.items() if lbl > 0]
    neg_ids = [iid for iid, lbl in label_map.items() if lbl < 0]
    pos_set = set(pos_ids)
    neg_set = set(neg_ids)

    model_path = _feature_model_path(project_dir, project_id)
    sc_use_geom: bool | None = None
    sc_use_time = False
    if len(pos_ids) >= 2 and len(neg_ids) >= 2:
        # Always train fresh on latest manual labels so recent corrections immediately take effect
        mean_arr, scale_arr, coef_arr, intercept_arr, tr_meta = _train_feature_classifier(
            db,
            vectors,
            pos_ids,
            neg_ids,
            reg_c,
            model_path,
            use_geometry=use_geometry,
            geom_weight=geom_weight,
            use_mtime=use_mtime,
            time_weight=time_weight,
        )
        sc_use_geom = bool(tr_meta.get("use_geometry"))
        sc_use_time = bool(tr_meta.get("use_mtime"))
    elif model_path.exists():
        with np.load(model_path) as loaded:
            mean_arr = loaded["mean"].copy()
            scale_arr = loaded["scale"].copy()
            coef_arr = loaded["coef"].copy()
            intercept_arr = loaded["intercept"].copy()
            sc_use_geom = bool(int(loaded["use_geometry"])) if "use_geometry" in loaded.files else None
            sc_use_time = bool(int(loaded["use_mtime"])) if "use_mtime" in loaded.files else False
    else:
        raise ValueError("请先标注至少 2 张 👍 正样本和 2 张 👎 负样本并训练专属特征模型，才能执行全库批量应用")

    id_arr, probs = _score_entire_library(
        db,
        vectors,
        mean_arr,
        scale_arr,
        coef_arr,
        intercept_arr,
        use_geometry=sc_use_geom,
        use_mtime=sc_use_time,
    )

    matched_ids: list[int] = []
    matched_scores: dict[int, float] = {}
    th = float(min_score)
    for iid_np, prob_np in zip(id_arr, probs):
        iid = int(iid_np)
        p = float(prob_np)
        if exclude_labeled_neg and iid in neg_set:
            continue
        if (include_labeled_pos and iid in pos_set) or p >= th:
            matched_ids.append(iid)
            matched_scores[iid] = 1.0 if iid in pos_set else round(p, 3)

    tname = (tag_name or proj["target_tag"] or f"user:{proj['name']}").strip()
    if ":" not in tname:
        tname = f"user:{tname}"

    tagged = 0
    if add_tag and matched_ids:
        tmap = db.ensure_tags([(tname, proj["name"], "user")])
        tid = tmap[tname]
        db.upsert_image_tags([(iid, tid, matched_scores[iid], "feature_model") for iid in matched_ids])
        tagged = len(matched_ids)

    updated = 0
    if target_status in ("keep", "trash", "unreviewed", "ignore") and matched_ids:
        updated = db.batch_update_status(matched_ids, target_status)

    scanned_cnt = int(len(id_arr))
    del id_arr, probs
    trim_process_memory(db, trim_working_set=True)
    elapsed = round(time.time() - t0, 2)
    return {
        "ok": True,
        "scanned": scanned_cnt,
        "matched": len(matched_ids),
        "tagged": tagged,
        "updated": updated,
        "kept": updated if target_status == "keep" else 0,
        "trashed": updated if target_status == "trash" else 0,
        "status": target_status,
        "tag_name": tname if add_tag else "",
        "elapsed_sec": elapsed,
    }
