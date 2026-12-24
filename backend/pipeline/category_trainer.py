"""
Human-in-the-Loop Custom Primary-Category Classifier & Whole-Library Re-Classifier:
  - Users manually correct misclassified categories (single image, batch in Gallery,
    1-click whole-cluster relabeling in ClustersPage, or rapid calibration modal).
  - Trains a fast calibrated LogisticRegression classifier on the already-extracted combined
    SigLIP 2 + DINOv2 global + DINOv2 1+4 tile features (0 VRAM, ~2-4s for 500k images).
  - Uses cluster-diverse stratified subsampling (up to 400 samples/class) so relabeling a
    large 3,000-image cluster stays balanced and fast.
  - Supports safe 'trained_classes_only' scope (e.g. only fix photo vs ad_promo without
    touching anime_art/screenshots) or full-library 'all' reclassification.
  - Preserves all manually verified category locks so human corrections are never overwritten.
"""

from __future__ import annotations

import inspect
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler

from backend.memory_guard import trim_process_memory
from backend.pipeline.ai_engine import compute_cluster_member_similarities
from backend.pipeline.geometry import GEOM_DIM, TIME_DIM, build_geometry_features, build_time_features
from backend.storage.database import Database
from backend.storage.vector_store import VectorStore

CATEGORY_ORDER = [
    "photo",
    "anime_art",
    "cg_3d",
    "screenshot_chat",
    "screenshot_doc",
    "game",
    "meme",
    "ad_promo",
    "junk_tiny",
]

CATEGORY_ZH = {
    "photo": "实拍照片",
    "anime_art": "二次元/插画",
    "cg_3d": "3D/游戏CG",
    "screenshot_chat": "聊天/软件截图",
    "screenshot_doc": "干货/文档资料",
    "game": "游戏画面",
    "meme": "表情包/梗图",
    "ad_promo": "广告/二维码",
    "junk_tiny": "小图碎片",
    "uncategorized": "待分类",
}


def _model_paths(project_dir: Path) -> tuple[Path, Path]:
    return project_dir / "category_custom_model.npz", project_dir / "category_custom_model.json"


def _make_logistic(c_val: float) -> LogisticRegression:
    params = inspect.signature(LogisticRegression.__init__).parameters
    if "alpha" in params:
        return LogisticRegression(alpha=1.0 / c_val, max_iter=800, class_weight="balanced")
    return LogisticRegression(C=c_val, max_iter=800, class_weight="balanced")


def _predict_proba_numpy(
    x: np.ndarray,
    mean: np.ndarray,
    scale: np.ndarray,
    coef: np.ndarray,
    intercept: np.ndarray,
    n_classes: int,
) -> np.ndarray:
    xs = (x - mean) / scale
    if n_classes == 2 and coef.shape[0] == 1:
        logits = np.clip(xs @ coef[0] + intercept[0], -40.0, 40.0)
        p1 = (1.0 / (1.0 + np.exp(-logits))).astype(np.float32)
        return np.stack([1.0 - p1, p1], axis=1)
    logits = xs @ coef.T + intercept[None, :]
    logits = logits - logits.max(axis=1, keepdims=True)
    ex = np.exp(np.clip(logits, -40.0, 0.0))
    return (ex / np.maximum(ex.sum(axis=1, keepdims=True), 1e-8)).astype(np.float32)


def get_category_trainer_status(db: Database, project_dir: Path) -> dict[str, Any]:
    """Return manual category counts, current library distribution, and last trained model meta."""
    manual_counts = db.get_manual_category_stats()
    valid_classes = [c for c in CATEGORY_ORDER if manual_counts.get(c, 0) >= 2]
    can_train = len(valid_classes) >= 2

    lib_dist: dict[str, int] = {k: 0 for k in CATEGORY_ORDER}
    lib_dist["uncategorized"] = 0
    with db.read() as conn:
        rows = conn.execute(
            "SELECT primary_category, COUNT(*) AS cnt FROM images WHERE corrupted=0 GROUP BY primary_category"
        ).fetchall()
        for r in rows:
            k = str(r["primary_category"] or "uncategorized")
            lib_dist[k] = int(r["cnt"])

    npz_path, meta_path = _model_paths(project_dir)
    model_meta: dict[str, Any] | None = None
    if meta_path.exists():
        try:
            model_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            model_meta = None

    return {
        "manual_counts": manual_counts,
        "valid_classes": valid_classes,
        "can_train": can_train,
        "model_exists": npz_path.exists() and model_meta is not None,
        "model_meta": model_meta,
        "library_distribution": lib_dist,
    }


def _get_cluster_summary(db: Database, cluster_id: int) -> dict[str, Any]:
    with db.read() as conn:
        rows = conn.execute(
            """
            SELECT primary_category, COUNT(*) AS cnt
            FROM images
            WHERE corrupted = 0 AND cluster_id = ?
            GROUP BY primary_category
            ORDER BY cnt DESC, primary_category ASC
            """,
            (int(cluster_id),),
        ).fetchall()
    total = sum(int(r["cnt"]) for r in rows)
    dom_cat = str(rows[0]["primary_category"] or "uncategorized") if rows else "uncategorized"
    dom_cnt = int(rows[0]["cnt"]) if rows else 0
    breakdown = [
        {
            "category": str(r["primary_category"] or "uncategorized"),
            "count": int(r["cnt"]),
            "ratio": round(int(r["cnt"]) / max(1, total), 2),
        }
        for r in rows[:6]
    ]
    return {
        "cluster_id": int(cluster_id),
        "total": total,
        "dominant_category": dom_cat,
        "dominant_ratio": round(dom_cnt / max(1, total), 2),
        "mismatch_count": max(0, total - dom_cnt),
        "breakdown": breakdown,
    }


def get_category_calibration_samples(
    db: Database,
    vectors: VectorStore,
    project_dir: Path,
    *,
    mode: str = "ad_promo",  # ad_promo | category | manual | cluster_mismatch | cluster_outliers | uncertain
    category: str | None = None,
    cluster_id: int | None = None,
    dino_weight: float = 0.45,
    limit: int = 36,
) -> dict[str, Any]:
    """Fetch prioritized images for fast manual category correction, cluster error-hunting, and active learning."""
    lim = max(4, min(120, int(limit)))
    cluster_info = _get_cluster_summary(db, cluster_id) if cluster_id is not None and cluster_id >= 0 else None
    model_used = False

    if mode == "manual":
        with db.read() as conn:
            if cluster_id is not None and cluster_id >= 0:
                rows = conn.execute(
                    """
                    SELECT i.id, i.filename, i.width, i.height, i.file_size, i.primary_category,
                           i.nsfw_rating, i.user_status, i.cluster_id, 1 AS category_manual
                    FROM category_manual_labels m
                    JOIN images i ON i.id = m.image_id
                    WHERE i.corrupted = 0 AND i.cluster_id = ?
                    ORDER BY m.updated_at DESC
                    LIMIT ?
                    """,
                    (int(cluster_id), lim),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT i.id, i.filename, i.width, i.height, i.file_size, i.primary_category,
                           i.nsfw_rating, i.user_status, i.cluster_id, 1 AS category_manual
                    FROM category_manual_labels m
                    JOIN images i ON i.id = m.image_id
                    WHERE i.corrupted = 0
                    ORDER BY m.updated_at DESC
                    LIMIT ?
                    """,
                    (lim,),
                ).fetchall()
        return {"items": [dict(r) for r in rows], "cluster_info": cluster_info, "model_used": False}

    if mode == "cluster_mismatch" and cluster_id is not None and cluster_id >= 0 and cluster_info is not None:
        dom_cat = cluster_info["dominant_category"]
        sim_map = compute_cluster_member_similarities(db, vectors, cluster_id, dino_weight=dino_weight)
        with db.read() as conn:
            rows = conn.execute(
                """
                SELECT i.id, i.filename, i.width, i.height, i.file_size, i.primary_category,
                       i.nsfw_rating, i.user_status, i.cluster_id, 0 AS category_manual
                FROM images i
                WHERE i.corrupted = 0 AND i.cluster_id = ?
                  AND i.primary_category != ?
                  AND NOT EXISTS (SELECT 1 FROM category_manual_labels m WHERE m.image_id = i.id)
                """,
                (int(cluster_id), dom_cat),
            ).fetchall()
        items = [dict(r) for r in rows]
        for it in items:
            if it["id"] in sim_map:
                it["cluster_sim"] = sim_map[it["id"]]
        # Prioritize images whose visual similarity to the cluster center is HIGHEST (most obviously mislabeled!)
        # wait: showing highest-sim mismatches first makes "whole-batch fix back to dominant category" super accurate,
        # while cluster_outliers tab shows lowest-sim true outliers!
        items.sort(key=lambda x: (-float(x.get("cluster_sim", 0.5)), x["id"]))
        return {"items": items[:lim], "cluster_info": cluster_info, "model_used": False}

    if mode == "cluster_outliers" and cluster_id is not None and cluster_id >= 0:
        sim_map = compute_cluster_member_similarities(db, vectors, cluster_id, dino_weight=dino_weight)
        if not sim_map:
            return {"items": [], "cluster_info": cluster_info, "model_used": False}
        # Lowest similarity to cluster centroid first = most likely mis-clustered outliers!
        ordered_ids = [iid for iid, _ in sorted(sim_map.items(), key=lambda kv: (kv[1], kv[0]))[:lim]]
        ph = ",".join("?" * len(ordered_ids))
        with db.read() as conn:
            rows = conn.execute(
                f"""
                SELECT i.id, i.filename, i.width, i.height, i.file_size, i.primary_category,
                       i.nsfw_rating, i.user_status, i.cluster_id,
                       CASE WHEN EXISTS (SELECT 1 FROM category_manual_labels m WHERE m.image_id = i.id) THEN 1 ELSE 0 END AS category_manual
                FROM images i
                WHERE i.id IN ({ph})
                """,
                ordered_ids,
            ).fetchall()
        rmap = {int(r["id"]): dict(r) for r in rows}
        items = []
        for iid in ordered_ids:
            it = rmap.get(iid)
            if it is not None:
                it["cluster_sim"] = sim_map[iid]
                items.append(it)
        return {"items": items, "cluster_info": cluster_info, "model_used": False}

    if mode == "uncertain":
        npz_path, meta_path = _model_paths(project_dir)
        if npz_path.exists() and meta_path.exists() and vectors.count > 0:
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                classes: list[str] = list(meta.get("classes") or [])
                if len(classes) >= 2:
                    with np.load(npz_path) as data:
                        mean_arr = data["mean"].astype(np.float32)
                        scale_arr = data["scale"].astype(np.float32)
                        coef_arr = data["coef"].astype(np.float32)
                        intercept_arr = data["intercept"].astype(np.float32)
                        saved_has_geom = bool(int(data["use_geometry"])) if "use_geometry" in data.files else None
                        saved_has_time = bool(int(data["use_mtime"])) if "use_mtime" in data.files else False

                    with db.read() as conn:
                        if cluster_id is not None and cluster_id >= 0:
                            cand_rows = conn.execute(
                                """
                                SELECT id, width, height, file_size, mtime FROM images
                                WHERE corrupted=0 AND embedding_idx >= 0 AND cluster_id = ?
                                  AND NOT EXISTS (SELECT 1 FROM category_manual_labels m WHERE m.image_id = images.id)
                                """,
                                (int(cluster_id),),
                            ).fetchall()
                        else:
                            cand_rows = conn.execute(
                                """
                                SELECT id, width, height, file_size, mtime FROM images
                                WHERE corrupted=0 AND embedding_idx >= 0
                                  AND NOT EXISTS (SELECT 1 FROM category_manual_labels m WHERE m.image_id = images.id)
                                """
                            ).fetchall()
                    id2idx = vectors.id_to_index_map()
                    pairs = sorted(
                        (
                            id2idx[int(r["id"])],
                            int(r["id"]),
                            int(r["width"] or 0),
                            int(r["height"] or 0),
                            int(r["file_size"] or 0),
                            float(r["mtime"] or 0.0),
                        )
                        for r in cand_rows
                        if int(r["id"]) in id2idx
                    )
                    if pairs:
                        idx_arr = np.fromiter((p[0] for p in pairs), dtype=np.int64, count=len(pairs))
                        id_arr = np.fromiter((p[1] for p in pairs), dtype=np.int64, count=len(pairs))
                        w_arr = np.fromiter((p[2] for p in pairs), dtype=np.int32, count=len(pairs))
                        h_arr = np.fromiter((p[3] for p in pairs), dtype=np.int32, count=len(pairs))
                        sz_arr = np.fromiter((p[4] for p in pairs), dtype=np.int64, count=len(pairs))
                        mt_arr = np.fromiter((p[5] for p in pairs), dtype=np.float64, count=len(pairs))
                        confs = np.empty(len(pairs), dtype=np.float32)
                        preds = np.empty(len(pairs), dtype=np.int32)
                        chunk_sz = 32768
                        for s in range(0, len(pairs), chunk_sz):
                            e = min(s + chunk_sz, len(pairs))
                            xb = vectors.get_combined_features(idx_arr[s:e].tolist())
                            need_g = (
                                saved_has_geom
                                if saved_has_geom is not None
                                else (int(mean_arr.shape[0]) == xb.shape[1] + GEOM_DIM)
                            )
                            parts = [xb]
                            if need_g:
                                parts.append(build_geometry_features(w_arr[s:e], h_arr[s:e], sz_arr[s:e]))
                            if saved_has_time:
                                parts.append(build_time_features(mt_arr[s:e]))
                            if len(parts) > 1:
                                xb = np.concatenate(parts, axis=1)
                            pb = _predict_proba_numpy(xb, mean_arr, scale_arr, coef_arr, intercept_arr, len(classes))
                            best_k = np.argmax(pb, axis=1)
                            preds[s:e] = best_k
                            confs[s:e] = pb[np.arange(len(best_k)), best_k]

                        k_pick = min(lim, len(pairs))
                        picked = np.argpartition(confs, k_pick - 1)[:k_pick]
                        picked = picked[np.argsort(confs[picked])]
                        picked_ids = [int(id_arr[p]) for p in picked]
                        pred_info = {
                            int(id_arr[p]): (classes[int(preds[p])], round(float(confs[p]), 3))
                            for p in picked
                        }
                        ph = ",".join("?" * len(picked_ids))
                        with db.read() as conn:
                            rows = conn.execute(
                                f"""
                                SELECT id, filename, width, height, file_size, primary_category,
                                       nsfw_rating, user_status, cluster_id, 0 AS category_manual
                                FROM images WHERE id IN ({ph})
                                """,
                                picked_ids,
                            ).fetchall()
                        rmap = {int(r["id"]): dict(r) for r in rows}
                        items = []
                        for iid in picked_ids:
                            it = rmap.get(iid)
                            if it is not None:
                                pc, pf = pred_info[iid]
                                it["pred_category"] = pc
                                it["pred_conf"] = pf
                                items.append(it)
                        return {"items": items, "cluster_info": cluster_info, "model_used": True}
            except Exception:
                pass
        # If no custom classifier has been trained yet, fall back cleanly to cluster_outliers or ad_promo
        if cluster_id is not None and cluster_id >= 0:
            return get_category_calibration_samples(
                db, vectors, project_dir, mode="cluster_outliers", cluster_id=cluster_id, dino_weight=dino_weight, limit=lim
            )

    # Default modes: 'ad_promo' or 'category' (optionally scoped to cluster_id)
    target_cat = (category or "ad_promo") if mode == "category" else "ad_promo"
    if target_cat not in CATEGORY_ZH:
        target_cat = "ad_promo"
    with db.read() as conn:
        if cluster_id is not None and cluster_id >= 0:
            rows = conn.execute(
                """
                SELECT i.id, i.filename, i.width, i.height, i.file_size, i.primary_category,
                       i.nsfw_rating, i.user_status, i.cluster_id, 0 AS category_manual
                FROM images i
                WHERE i.corrupted = 0 AND i.embedding_idx >= 0
                  AND i.cluster_id = ?
                  AND i.primary_category = ?
                  AND NOT EXISTS (SELECT 1 FROM category_manual_labels m WHERE m.image_id = i.id)
                ORDER BY RANDOM()
                LIMIT ?
                """,
                (int(cluster_id), target_cat, lim),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT i.id, i.filename, i.width, i.height, i.file_size, i.primary_category,
                       i.nsfw_rating, i.user_status, i.cluster_id, 0 AS category_manual
                FROM images i
                WHERE i.corrupted = 0 AND i.embedding_idx >= 0
                  AND i.primary_category = ?
                  AND NOT EXISTS (SELECT 1 FROM category_manual_labels m WHERE m.image_id = i.id)
                ORDER BY RANDOM()
                LIMIT ?
                """,
                (target_cat, lim),
            ).fetchall()

    return {"items": [dict(r) for r in rows], "cluster_info": cluster_info, "model_used": model_used}


def _diverse_subsample_per_class(
    items_by_cls: dict[str, list[tuple[int, int, int, int, int, float]]],  # cat -> [(emb_idx, cluster_id, w, h, fsize, mtime), ...]
    max_per_class: int = 400,
) -> tuple[list[int], list[str], list[int], list[int], list[int], list[float]]:
    """Round-robin sample across clusters so a single huge relabeled cluster cannot dominate training."""
    selected_idx: list[int] = []
    selected_lbl: list[str] = []
    selected_w: list[int] = []
    selected_h: list[int] = []
    selected_sz: list[int] = []
    selected_mt: list[float] = []
    for cat, pairs in items_by_cls.items():
        if len(pairs) <= max_per_class:
            for eidx, _, w, h, fsz, mt in pairs:
                selected_idx.append(eidx)
                selected_lbl.append(cat)
                selected_w.append(w)
                selected_h.append(h)
                selected_sz.append(fsz)
                selected_mt.append(mt)
            continue

        by_cluster: dict[int, list[tuple[int, int, int, int, float]]] = defaultdict(list)
        for eidx, cid, w, h, fsz, mt in pairs:
            by_cluster[cid].append((eidx, w, h, fsz, mt))

        buckets = [v for _, v in sorted(by_cluster.items(), key=lambda kv: -len(kv[1]))]
        picked: list[tuple[int, int, int, int, float]] = []
        pos = 0
        while len(picked) < max_per_class:
            added_any = False
            for b in buckets:
                if pos < len(b):
                    picked.append(b[pos])
                    added_any = True
                    if len(picked) >= max_per_class:
                        break
            if not added_any:
                break
            pos += 1
        for eidx, w, h, fsz, mt in picked:
            selected_idx.append(eidx)
            selected_lbl.append(cat)
            selected_w.append(w)
            selected_h.append(h)
            selected_sz.append(fsz)
            selected_mt.append(mt)
    return selected_idx, selected_lbl, selected_w, selected_h, selected_sz, selected_mt


def train_and_apply_category_classifier(
    db: Database,
    vectors: VectorStore,
    project_dir: Path,
    *,
    reg_c: float = 1.0,
    scope: str = "trained_classes_only",  # trained_classes_only | all
    min_confidence: float = 0.50,
    use_geometry: bool = True,
    geom_weight: float = 0.35,
    use_mtime: bool = False,
    time_weight: float = 0.25,
    preserve_manual: bool = True,
    preserve_junk_tiny: bool = True,
    preserve_animated_meme: bool = True,
    apply_to_library: bool = True,
) -> dict[str, Any]:
    """Train custom category classifier from manual labels (visual + X/Y geometry + optional mtime) and optionally re-classify library."""
    t0 = time.time()
    if vectors.count < 4:
        raise ValueError("尚未完成视觉特征提取（SigLIP 2 / DINOv2），无法训练专属大类分类器")

    with db.read() as conn:
        label_rows = conn.execute(
            """
            SELECT m.image_id, m.category, i.cluster_id, i.width, i.height, i.file_size, i.mtime
            FROM category_manual_labels m
            JOIN images i ON i.id = m.image_id
            WHERE i.corrupted = 0 AND i.embedding_idx >= 0
            """
        ).fetchall()

    id2idx = vectors.id_to_index_map()
    by_cls: dict[str, list[tuple[int, int, int, int, int, float]]] = defaultdict(list)
    for r in label_rows:
        iid = int(r["image_id"])
        cat = str(r["category"])
        if iid in id2idx and cat in CATEGORY_ORDER:
            by_cls[cat].append(
                (
                    id2idx[iid],
                    int(r["cluster_id"]),
                    int(r["width"] or 0),
                    int(r["height"] or 0),
                    int(r["file_size"] or 0),
                    float(r["mtime"] or 0.0),
                )
            )

    raw_counts = {c: len(v) for c, v in by_cls.items()}
    valid_classes = [c for c in CATEGORY_ORDER if raw_counts.get(c, 0) >= 2]
    if len(valid_classes) < 2:
        raise ValueError(
            "至少需要 2 个不同大类且每类各有 ≥ 2 张已向量化人工标注样本（可在相似簇点「改分类」或在图库批量标）"
        )

    filtered_by_cls = {c: by_cls[c] for c in valid_classes}
    train_indices, train_labels_str, tr_w, tr_h, tr_sz, tr_mt = _diverse_subsample_per_class(
        filtered_by_cls, max_per_class=400
    )
    cls_to_i = {c: i for i, c in enumerate(valid_classes)}
    y_train = np.asarray([cls_to_i[s] for s in train_labels_str], dtype=np.int32)
    x_vis = vectors.get_combined_features(train_indices)
    vis_dim = int(x_vis.shape[1])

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
    if eff_geom:
        feat_parts.append(build_geometry_features(tr_w, tr_h, tr_sz))
        g_slice = slice(cur_col, cur_col + GEOM_DIM)
        g_factor = float(np.sqrt(max(1.0, vis_dim / float(GEOM_DIM)) * gw))
        cur_col += GEOM_DIM
    if eff_time:
        feat_parts.append(build_time_features(tr_mt))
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
    clf = _make_logistic(c_val)

    used_counts = {c: int(np.sum(y_train == cls_to_i[c])) for c in valid_classes}
    min_cls_cnt = min(used_counts.values())
    cv_acc: float | None = None
    if min_cls_cnt >= 3:
        try:
            skf = StratifiedKFold(n_splits=min(5, min_cls_cnt), shuffle=True, random_state=42)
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

    npz_path, meta_path = _model_paths(project_dir)
    np.savez(
        npz_path,
        mean=mean_arr,
        scale=scale_arr,
        coef=coef_arr,
        intercept=intercept_arr,
        use_geometry=np.int8(1 if eff_geom else 0),
        use_mtime=np.int8(1 if eff_time else 0),
    )

    meta: dict[str, Any] = {
        "classes": valid_classes,
        "manual_counts": raw_counts,
        "sampled_counts": used_counts,
        "reg_c": c_val,
        "scope": scope,
        "min_confidence": round(float(min_confidence), 3),
        "use_geometry": eff_geom,
        "geom_weight": round(gw, 3),
        "use_mtime": eff_time,
        "time_weight": round(tw, 3),
        "train_accuracy": train_acc,
        "cv_accuracy": cv_acc,
        "trained_at": time.time(),
    }
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    updated = 0
    changed = 0
    skipped_low_conf = 0
    new_dist: dict[str, int] = {c: 0 for c in valid_classes}

    if apply_to_library:
        manual_ids = db.get_manual_category_ids() if preserve_manual else set()
        trained_set = set(valid_classes)
        with db.read() as conn:
            all_rows = conn.execute(
                "SELECT id, primary_category, is_animated, width, height, file_size, mtime FROM images WHERE corrupted=0 AND embedding_idx >= 0"
            ).fetchall()

        targets: list[tuple[int, int, str, int, int, int, float]] = []  # (emb_idx, img_id, cur_cat, w, h, fsize, mtime)
        for r in all_rows:
            iid = int(r["id"])
            if iid not in id2idx:
                continue
            if preserve_manual and iid in manual_ids:
                continue
            cur_cat = str(r["primary_category"] or "uncategorized")
            if preserve_junk_tiny and cur_cat == "junk_tiny":
                continue
            if preserve_animated_meme and int(r["is_animated"] or 0) == 1:
                continue
            if scope != "all" and cur_cat not in trained_set and cur_cat != "uncategorized":
                continue
            targets.append(
                (
                    id2idx[iid],
                    iid,
                    cur_cat,
                    int(r["width"] or 0),
                    int(r["height"] or 0),
                    int(r["file_size"] or 0),
                    float(r["mtime"] or 0.0),
                )
            )

        tmap = db.ensure_tags([(f"cat:{c}", CATEGORY_ZH.get(c, c), "cat") for c in valid_classes])
        min_conf = max(0.0, min(0.99, float(min_confidence)))
        chunk_size = 32768

        for s in range(0, len(targets), chunk_size):
            batch = targets[s : s + chunk_size]
            b_idx = [b[0] for b in batch]
            x_b = vectors.get_combined_features(b_idx)
            b_parts = [x_b]
            if eff_geom:
                b_parts.append(build_geometry_features([b[3] for b in batch], [b[4] for b in batch], [b[5] for b in batch]))
            if eff_time:
                b_parts.append(build_time_features([b[6] for b in batch]))
            if len(b_parts) > 1:
                x_b = np.concatenate(b_parts, axis=1)
            probs = _predict_proba_numpy(x_b, mean_arr, scale_arr, coef_arr, intercept_arr, len(valid_classes))

            updates: list[tuple[str, int]] = []
            changed_ids: list[int] = []
            tag_rows: list[tuple[int, int, float, str]] = []

            for i, (_, iid, cur_cat, _, _, _, _) in enumerate(batch):
                row_p = probs[i]
                best_k = int(np.argmax(row_p))
                best_p = float(row_p[best_k])
                if best_p < min_conf:
                    skipped_low_conf += 1
                    continue
                new_cat = valid_classes[best_k]
                new_dist[new_cat] = new_dist.get(new_cat, 0) + 1
                updated += 1
                if new_cat != cur_cat:
                    changed += 1
                    updates.append((new_cat, iid))
                    changed_ids.append(iid)
                    tag_rows.append((iid, tmap[f"cat:{new_cat}"], round(best_p, 3), "custom_cat"))

            if updates:
                with db.write() as conn:
                    conn.executemany("UPDATE images SET primary_category=? WHERE id=?", updates)
                    for j in range(0, len(changed_ids), 500):
                        sub_ids = changed_ids[j : j + 500]
                        ph = ",".join("?" * len(sub_ids))
                        conn.execute(
                            f"""
                            DELETE FROM image_tags
                            WHERE image_id IN ({ph})
                              AND tag_id IN (SELECT id FROM tags WHERE namespace = 'cat')
                            """,
                            sub_ids,
                        )
                db.upsert_image_tags(tag_rows)
            del x_b, probs

        targets.clear()
        del all_rows
    trim_process_memory(db, trim_working_set=True)
    return {
        "ok": True,
        "meta": meta,
        "applied": bool(apply_to_library),
        "updated": updated,
        "changed": changed,
        "skipped_low_conf": skipped_low_conf,
        "new_distribution": new_dist,
        "elapsed_sec": round(time.time() - t0, 2),
    }
