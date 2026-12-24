"""
Human-in-the-Loop Custom NSFW Classifier & Whole-Library Re-Scorer:
  - Users manually correct misclassified NSFW ratings (single image or batch in Gallery/Lightbox,
    or rapid calibration inside the NSFW Trainer modal).
  - Trains a fast calibrated LogisticRegression classifier on the already-extracted combined
    SigLIP 2 + DINOv2 global + DINOv2 1+4 tile features (0 VRAM, ~2-4s for 500k images).
  - Supports 2-class (e.g. general vs explicit), 3-class, or full 4-class training, with
    Stratified K-Fold cross-validation accuracy and user-tunable thresholds.
  - Preserves all manually verified labels so human corrections are never overwritten.
"""

from __future__ import annotations

import json
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler

from backend.memory_guard import trim_process_memory
from backend.storage.database import Database
from backend.storage.vector_store import VectorStore

RATING_ORDER = ["general", "sensitive", "questionable", "explicit"]


def _model_paths(project_dir: Path) -> tuple[Path, Path]:
    return project_dir / "nsfw_custom_model.npz", project_dir / "nsfw_custom_model.json"


def get_nsfw_trainer_status(db: Database, project_dir: Path) -> dict[str, Any]:
    """Return manual label counts, current library NSFW distribution, and last trained model meta."""
    manual_counts = db.get_manual_nsfw_stats()
    valid_classes = [r for r in RATING_ORDER if manual_counts.get(r, 0) >= 2]
    can_train = len(valid_classes) >= 2

    lib_dist = {"general": 0, "sensitive": 0, "questionable": 0, "explicit": 0}
    with db.read() as conn:
        rows = conn.execute(
            "SELECT nsfw_rating, COUNT(*) AS cnt FROM images WHERE corrupted=0 GROUP BY nsfw_rating"
        ).fetchall()
        for r in rows:
            k = str(r["nsfw_rating"] or "general")
            if k in lib_dist:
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


def _pick_diverse_from_pool(
    rows: list[dict[str, Any]],
    limit: int,
    *,
    shuffle: bool = False,
) -> list[dict[str, Any]]:
    """
    Pick up to `limit` images from a priority-ordered pool while spreading picks across
    different visual clusters (so 36 burst screenshots from 1 cluster don't clog the batch).
    When `shuffle=True`, adds controlled randomness so every refresh yields fresh variety.
    """
    if len(rows) <= limit:
        out = list(rows)
        if shuffle and len(out) > 1:
            random.shuffle(out)
        return out

    buckets: dict[int, list[dict[str, Any]]] = defaultdict(list)
    singleton_key = -10
    for r in rows:
        cid = int(r.get("cluster_id") if r.get("cluster_id") is not None else -1)
        if cid >= 0:
            buckets[cid].append(r)
        else:
            buckets[singleton_key].append(r)
            singleton_key -= 1

    bucket_list = list(buckets.values())
    if shuffle:
        for b in bucket_list:
            random.shuffle(b)
        # Keep mild priority bias by shuffling within rank windows rather than purely uniform
        half = max(limit, len(bucket_list) // 2)
        top_b = bucket_list[:half]
        rest_b = bucket_list[half:]
        random.shuffle(top_b)
        random.shuffle(rest_b)
        bucket_list = top_b + rest_b

    picked: list[dict[str, Any]] = []
    pos = 0
    while len(picked) < limit:
        added = False
        for b in bucket_list:
            if pos < len(b):
                picked.append(b[pos])
                added = True
                if len(picked) >= limit:
                    break
        if not added:
            break
        pos += 1
    return picked


def get_calibration_samples(
    db: Database,
    *,
    mode: str = "uncertain",  # uncertain | high_risk | low_risk | manual
    limit: int = 36,
    exclude_ids: list[int] | None = None,
    offset: int = 0,
    shuffle: bool = False,
) -> dict[str, Any]:
    """
    Fetch prioritized, cluster-diverse images for fast manual NSFW labeling / error correction.
    Supports `exclude_ids` + `shuffle` so clicking "换一批 / 刷新" always surfaces brand-new unseen images,
    and automatically wraps around when the queue has been fully traversed.
    """
    lim = max(4, min(120, int(limit)))
    off = max(0, int(offset))
    excl = sorted({int(x) for x in (exclude_ids or []) if int(x) > 0})[:4000]
    wrapped = False

    with db.read() as conn:
        if mode == "manual":
            total_in_queue = int(
                conn.execute(
                    """
                    SELECT COUNT(*) FROM nsfw_manual_labels m
                    JOIN images i ON i.id = m.image_id
                    WHERE i.corrupted = 0
                    """
                ).fetchone()[0]
            )
            if total_in_queue > 0 and off >= total_in_queue:
                off = 0
                wrapped = True
            rows = conn.execute(
                """
                SELECT i.id, i.filename, i.width, i.height, i.file_size, i.mtime, i.primary_category,
                       i.nsfw_rating, i.nsfw_score, i.nsfw_medium, i.user_status, i.cluster_id,
                       1 AS nsfw_manual, m.updated_at AS labeled_at
                FROM nsfw_manual_labels m
                JOIN images i ON i.id = m.image_id
                WHERE i.corrupted = 0
                ORDER BY m.updated_at DESC, i.id DESC
                LIMIT ? OFFSET ?
                """,
                (lim, off),
            ).fetchall()
            return {
                "items": [dict(r) for r in rows],
                "total_in_queue": total_in_queue,
                "wrapped": wrapped,
                "offset": off,
            }

        if mode == "high_risk":
            base_where = (
                "i.corrupted = 0 AND i.embedding_idx >= 0 "
                "AND i.nsfw_rating IN ('questionable', 'explicit') "
                "AND NOT EXISTS (SELECT 1 FROM nsfw_manual_labels m WHERE m.image_id = i.id)"
            )
            order_sql = "i.nsfw_score DESC, i.id DESC"
        elif mode == "low_risk":
            base_where = (
                "i.corrupted = 0 AND i.embedding_idx >= 0 "
                "AND i.nsfw_rating IN ('general', 'sensitive') "
                "AND NOT EXISTS (SELECT 1 FROM nsfw_manual_labels m WHERE m.image_id = i.id)"
            )
            order_sql = "i.nsfw_score DESC, i.id DESC"
        else:
            # Active learning boundary samples: closest to 0.50 uncertainty
            base_where = (
                "i.corrupted = 0 AND i.embedding_idx >= 0 "
                "AND NOT EXISTS (SELECT 1 FROM nsfw_manual_labels m WHERE m.image_id = i.id)"
            )
            order_sql = "ABS(i.nsfw_score - 0.50) ASC, i.id DESC"

        total_in_queue = int(
            conn.execute(f"SELECT COUNT(*) FROM images i WHERE {base_where}").fetchone()[0]
        )
        if total_in_queue == 0:
            return {"items": [], "total_in_queue": 0, "wrapped": False, "offset": 0}

        pool_limit = max(lim * 8, 280)

        def _fetch_pool(use_excl: list[int], use_random_fallback: bool = False) -> list[dict[str, Any]]:
            # Avoid SQLite max variable limit by chunking exclusion if huge (cap 900 in SQL + Python filter if >900)
            sql_excl = use_excl[:900]
            extra_excl = set(use_excl[900:]) if len(use_excl) > 900 else set()
            w = base_where
            params: list[Any] = []
            if sql_excl:
                ph = ",".join("?" * len(sql_excl))
                w += f" AND i.id NOT IN ({ph})"
                params.extend(sql_excl)
            ord_clause = "RANDOM()" if use_random_fallback else order_sql
            fetch_lim = pool_limit + len(extra_excl)
            params.append(fetch_lim)
            fetched = conn.execute(
                f"""
                SELECT i.id, i.filename, i.width, i.height, i.file_size, i.mtime, i.primary_category,
                       i.nsfw_rating, i.nsfw_score, i.nsfw_medium, i.user_status, i.cluster_id,
                       0 AS nsfw_manual
                FROM images i
                WHERE {w}
                ORDER BY {ord_clause}
                LIMIT ?
                """,
                params,
            ).fetchall()
            out = [dict(r) for r in fetched]
            if extra_excl:
                out = [r for r in out if int(r["id"]) not in extra_excl]
            return out[:pool_limit]

        pool = _fetch_pool(excl, use_random_fallback=False)
        if not pool and excl:
            # All items in the queue have been seen in this session -> wrap cleanly into a fresh randomized round
            wrapped = True
            pool = _fetch_pool([], use_random_fallback=True)
            items = _pick_diverse_from_pool(pool, lim, shuffle=True)
        else:
            items = _pick_diverse_from_pool(pool, lim, shuffle=shuffle)

        return {
            "items": items,
            "total_in_queue": total_in_queue,
            "wrapped": wrapped,
            "offset": 0,
        }


def _predict_probs_numpy(
    x: np.ndarray,
    mean: np.ndarray,
    scale: np.ndarray,
    coef: np.ndarray,
    intercept: np.ndarray,
) -> np.ndarray:
    xs = (x - mean) / scale
    logits = xs @ coef.T + intercept
    if coef.shape[0] == 1:
        # Binary logistic regression: sigmoid gives P(class_1)
        p1 = 1.0 / (1.0 + np.exp(-np.clip(logits[:, 0], -40.0, 40.0)))
        return np.stack([1.0 - p1, p1], axis=1)
    logits = logits - logits.max(axis=1, keepdims=True)
    ex = np.exp(np.clip(logits, -40.0, 40.0))
    return ex / np.maximum(ex.sum(axis=1, keepdims=True), 1e-8)


def train_and_apply_nsfw_model(
    db: Database,
    vectors: VectorStore,
    project_dir: Path,
    *,
    reg_c: float = 0.5,
    sens_threshold: float = 0.45,
    quest_threshold: float = 0.55,
    exp_threshold: float = 0.65,
    preserve_manual: bool = True,
    only_unreviewed: bool = False,
    protect_docs_screenshots: bool = True,
    apply_to_library: bool = True,
) -> dict[str, Any]:
    """
    Train a personalized NSFW classifier on manually labeled images (over combined SigLIP2 + DINOv2
    + 1+4 tile vectors) and optionally re-score the entire embedded library in a few seconds.
    """
    t0 = time.time()
    if vectors.count == 0:
        raise RuntimeError("向量库为空，请先在「扫描 · AI · 模型」完成 SigLIP2 + DINOv2 特征提取")

    with db.read() as conn:
        label_rows = conn.execute(
            """
            SELECT m.image_id, m.rating
            FROM nsfw_manual_labels m
            JOIN images i ON i.id = m.image_id
            WHERE i.corrupted = 0
            """
        ).fetchall()

    id_to_idx = vectors.id_to_index_map()
    by_class: dict[str, list[int]] = {r: [] for r in RATING_ORDER}
    for r in label_rows:
        rating = str(r["rating"])
        eidx = id_to_idx.get(int(r["image_id"]))
        if eidx is not None and rating in by_class:
            by_class[rating].append(eidx)

    active_classes = [r for r in RATING_ORDER if len(by_class[r]) >= 2]
    if len(active_classes) < 2:
        counts_str = " / ".join(f"{r}:{len(by_class[r])}" for r in RATING_ORDER)
        raise ValueError(
            f"人工标注样本不足：至少需要 2 个不同尺度级别且每个级别 ≥ 2 张已提取向量的图片（当前 {counts_str}）。"
            "请先在图库、大图详情页或本窗口「快速校准」中标注几张全年龄和几张 NSFW 图片。"
        )

    train_indices: list[int] = []
    train_y: list[int] = []
    for cls_idx, cls_name in enumerate(active_classes):
        for eidx in by_class[cls_name]:
            train_indices.append(eidx)
            train_y.append(cls_idx)

    x_train = vectors.get_combined_features(train_indices)
    y_train = np.asarray(train_y, dtype=np.int32)

    scaler = StandardScaler()
    x_train_s = scaler.fit_transform(x_train)
    c_val = max(0.05, min(20.0, float(reg_c)))
    clf = LogisticRegression(C=c_val, max_iter=600, class_weight="balanced")

    # Cross-validation accuracy estimate
    min_cls_cnt = min(len(by_class[c]) for c in active_classes)
    cv_acc: float | None = None
    if min_cls_cnt >= 3:
        n_splits = min(5, min_cls_cnt)
        try:
            skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
            cv_scores = cross_val_score(clf, x_train_s, y_train, cv=skf, scoring="accuracy")
            cv_acc = round(float(cv_scores.mean()), 4)
        except Exception:
            cv_acc = None

    clf.fit(x_train_s, y_train)
    train_acc = round(float(clf.score(x_train_s, y_train)), 4)

    # Save weights safely as pure numpy arrays (no pickle!)
    npz_path, meta_path = _model_paths(project_dir)
    mean_arr = scaler.mean_.astype(np.float32)
    scale_arr = np.where(scaler.scale_ > 1e-8, scaler.scale_, 1.0).astype(np.float32)
    coef_arr = clf.coef_.astype(np.float32)
    intercept_arr = clf.intercept_.astype(np.float32)
    np.savez(
        npz_path,
        mean=mean_arr,
        scale=scale_arr,
        coef=coef_arr,
        intercept=intercept_arr,
        classes=np.asarray(active_classes, dtype="U16"),
    )

    rescored = 0
    preserved_cnt = 0
    dist_after = {r: 0 for r in RATING_ORDER}

    if apply_to_library:
        manual_ids = db.get_manual_nsfw_ids() if preserve_manual else set()
        with db.read() as conn:
            img_rows = conn.execute(
                """
                SELECT id, primary_category, nsfw_medium, user_status
                FROM images
                WHERE corrupted = 0 AND embedding_idx >= 0
                """
            ).fetchall()

        target_pairs: list[tuple[int, int, str, str]] = []
        for r in img_rows:
            iid = int(r["id"])
            if iid in manual_ids:
                preserved_cnt += 1
                continue
            if only_unreviewed and str(r["user_status"]) != "unreviewed":
                continue
            eidx = id_to_idx.get(iid)
            if eidx is not None:
                target_pairs.append(
                    (eidx, iid, str(r["primary_category"] or ""), str(r["nsfw_medium"] or "none"))
                )
        target_pairs.sort(key=lambda x: x[0])

        tmap = db.ensure_tags(
            [
                ("rating:general", "尺度:全年龄", "rating"),
                ("rating:sensitive", "尺度:微擦边", "rating"),
                ("rating:questionable", "尺度:高擦边(R15)", "rating"),
                ("rating:explicit", "尺度:明确NSFW(R18)", "rating"),
                ("nsfw:2d_anime", "NSFW:二次元插画", "nsfw"),
                ("nsfw:2.5d_cg", "NSFW:3D/CG渲染", "nsfw"),
                ("nsfw:3d_photo", "NSFW:三次元实拍", "nsfw"),
            ]
        )
        cls_pos = {name: idx for idx, name in enumerate(active_classes)}
        has_exp = "explicit" in cls_pos
        has_quest = "questionable" in cls_pos
        has_sens = "sensitive" in cls_pos

        chunk_size = 16384
        for start in range(0, len(target_pairs), chunk_size):
            batch = target_pairs[start : start + chunk_size]
            b_idx = np.fromiter((p[0] for p in batch), dtype=np.int64, count=len(batch))
            x_b = vectors.get_combined_features(b_idx)
            probs = _predict_probs_numpy(x_b, mean_arr, scale_arr, coef_arr, intercept_arr)

            p_exp = probs[:, cls_pos["explicit"]] if has_exp else np.zeros(len(batch), dtype=np.float32)
            p_quest = probs[:, cls_pos["questionable"]] if has_quest else np.zeros(len(batch), dtype=np.float32)
            p_sens = probs[:, cls_pos["sensitive"]] if has_sens else np.zeros(len(batch), dtype=np.float32)

            p_high = p_exp + p_quest
            p_any = p_exp + p_quest + p_sens

            updates: list[tuple[str, float, str, int]] = []
            tag_rows: list[tuple[int, int, float, str]] = []
            chunk_ids: list[int] = []

            for i, (_, iid, cat, cur_med) in enumerate(batch):
                pe = float(p_exp[i])
                pq = float(p_quest[i])
                ps = float(p_sens[i])
                ph = float(p_high[i])
                pa = float(p_any[i])

                # Optional margin for text/doc/chat screenshots to cut false positives
                margin = 0.14 if (protect_docs_screenshots and cat in ("screenshot_doc", "screenshot_chat", "ad_promo")) else 0.0
                e_th = min(0.98, exp_threshold + margin)
                q_th = min(0.95, quest_threshold + margin)
                s_th = min(0.92, sens_threshold + margin)

                if has_exp and pe >= e_th:
                    rating = "explicit"
                    conf = pe
                elif (has_quest and ph >= q_th) or (has_exp and not has_quest and pe >= q_th):
                    rating = "questionable"
                    conf = ph
                elif pa >= s_th:
                    rating = "sensitive"
                    conf = pa
                else:
                    rating = "general"
                    conf = max(0.0, 1.0 - pa)

                nscore = round(min(1.0, max(0.0, pe + 0.75 * pq + 0.30 * ps)), 4)
                if rating == "general":
                    med = "none"
                elif cur_med in ("2d_anime", "2.5d_cg", "3d_photo"):
                    med = cur_med
                elif cat == "anime_art":
                    med = "2d_anime"
                elif cat == "cg_3d":
                    med = "2.5d_cg"
                else:
                    med = "3d_photo"

                dist_after[rating] += 1
                updates.append((rating, nscore, med, iid))
                chunk_ids.append(iid)
                tag_rows.append((iid, tmap[f"rating:{rating}"], round(min(0.99, max(0.4, conf)), 3), "nsfw_custom"))
                if med != "none" and f"nsfw:{med}" in tmap:
                    tag_rows.append((iid, tmap[f"nsfw:{med}"], round(max(0.6, nscore), 3), "nsfw_custom"))

            with db.write() as conn:
                for ci in range(0, len(chunk_ids), 500):
                    sub_ids = chunk_ids[ci : ci + 500]
                    ph_s = ",".join("?" * len(sub_ids))
                    conn.execute(
                        f"""
                        DELETE FROM image_tags
                        WHERE image_id IN ({ph_s})
                          AND tag_id IN (SELECT id FROM tags WHERE namespace IN ('rating', 'nsfw'))
                        """,
                        sub_ids,
                    )
                conn.executemany(
                    "UPDATE images SET nsfw_rating=?, nsfw_score=?, nsfw_medium=? WHERE id=?",
                    updates,
                )
            if tag_rows:
                db.upsert_image_tags(tag_rows)
            del x_b, probs
            rescored += len(batch)
        target_pairs.clear()
        del img_rows

    trim_process_memory(db, trim_working_set=True)
    elapsed = round(time.time() - t0, 2)
    class_counts = {c: len(by_class[c]) for c in RATING_ORDER}
    meta = {
        "trained_at": time.time(),
        "train_samples": len(train_indices),
        "active_classes": active_classes,
        "class_counts": class_counts,
        "train_accuracy": train_acc,
        "cv_accuracy": cv_acc,
        "reg_c": c_val,
        "sens_threshold": sens_threshold,
        "quest_threshold": quest_threshold,
        "exp_threshold": exp_threshold,
        "protect_docs_screenshots": protect_docs_screenshots,
        "rescored": rescored,
        "preserved_manual": preserved_cnt,
        "distribution": dist_after,
        "elapsed_sec": elapsed,
    }
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    acc_txt = f"交叉验证准确率 {cv_acc * 100:.1f}%" if cv_acc is not None else f"训练准确率 {train_acc * 100:.1f}%"
    msg = (
        f"专属 NSFW 模型训练完成 ({elapsed}s · {len(train_indices)} 样本 · {acc_txt})！"
        f"已重评 {rescored:,} 张（保留人工标注 {preserved_cnt} 张）："
        f"全年龄 {dist_after['general']:,} / 微擦边 {dist_after['sensitive']:,} / "
        f"R15 {dist_after['questionable']:,} / R18 {dist_after['explicit']:,}"
    )
    return {"ok": True, **meta, "message": msg}
