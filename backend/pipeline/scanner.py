"""High-speed NTQQ-aware scanner and O(N) exact + perceptual duplicate grouper."""

from __future__ import annotations

import gc
import io
import os
import threading
import time
from collections import OrderedDict
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np
from PIL import Image, ImageOps

from backend.config import AppConfig
from backend.memory_guard import trim_process_memory
from backend.pipeline.metrics import ImageAnalysisResult, analyze_image_file, hamming_distance64
from backend.pipeline.ntqq import normalize_ntqq_stem, parse_ntqq_path_info
from backend.pipeline.video_pairing import pair_images_with_videos
from backend.storage.database import STAGE_SCANNED, Database
from backend.storage.thumb_store import ThumbStore

SKIP_EXTENSIONS = {
    ".db", ".db-wal", ".db-shm", ".sqlite", ".json", ".xml", ".txt", ".log",
    ".ini", ".cfg", ".dat", ".gft", ".m4a", ".mp4", ".mov", ".avi", ".mkv",
    ".webm", ".m4v", ".flv", ".ts", ".wmv", ".3gp", ".rmvb",
    ".mp3", ".amr", ".silk", ".wav", ".zip", ".rar", ".7z", ".exe", ".dll",
    ".tmp", ".bak", ".lnk", ".url",
}

ProgressCallback = Callable[[dict[str, Any]], None]


def _collect_candidate_files(
    root_dirs: list[str],
    skip_thumb_if_ori: bool = True,
    stop_event: threading.Event | None = None,
    on_progress: ProgressCallback | None = None,
) -> tuple[list[Path], int]:
    """
    Fast os.scandir traversal with dual Ori/Thumb deduplication pairing:
      - NTQQ: skips `Thumb/<hash>_720.jpg` when `Ori/<hash>.*` exists in the same month.
      - Legacy QQ (Group2/Group/C2C): skips `<md5>.jpg.t` / `<md5>.t` / `_thumb` when full `<md5>.*` exists in the same dir.
    Returns (files_to_scan, skipped_thumb_count).
    """
    ori_stems_by_month: set[tuple[str, str]] = set()
    legacy_full_by_dir: set[tuple[str, str]] = set()
    all_files: list[tuple[Path, str, str, str]] = []  # (path, parent_dir_lower, month, source_type)

    def walk_dir(d: str) -> None:
        if stop_event and stop_event.is_set():
            return
        d_low = d.lower()
        try:
            with os.scandir(d) as it:
                for entry in it:
                    if stop_event and stop_event.is_set():
                        return
                    try:
                        if entry.is_dir(follow_symlinks=False):
                            walk_dir(entry.path)
                        elif entry.is_file(follow_symlinks=False):
                            ext = os.path.splitext(entry.name)[1].lower()
                            if ext in SKIP_EXTENSIONS:
                                continue
                            p = Path(entry.path)
                            month, stype = parse_ntqq_path_info(p)
                            norm_stem = normalize_ntqq_stem(entry.name)
                            if stype == "ori":
                                ori_stems_by_month.add((month, norm_stem))
                            elif stype in ("legacy_group2", "legacy_group", "legacy_c2c", "other"):
                                legacy_full_by_dir.add((d_low, norm_stem))
                            all_files.append((p, d_low, month, stype))
                            if on_progress and len(all_files) % 5000 == 0:
                                on_progress(
                                    {
                                        "stage": "discover",
                                        "message": f"正在遍历目录（已发现 {len(all_files):,} 个候选文件）...",
                                        "done": 0,
                                        "total": len(all_files),
                                    }
                                )
                    except OSError:
                        continue
        except OSError:
            return

    for rd in root_dirs:
        if os.path.isdir(rd):
            walk_dir(rd)

    if not skip_thumb_if_ori:
        return [x[0] for x in all_files], 0

    filtered: list[Path] = []
    skipped_thumbs = 0
    for p, d_low, month, stype in all_files:
        norm_stem = normalize_ntqq_stem(p.name)
        if stype == "thumb" and (month, norm_stem) in ori_stems_by_month:
            skipped_thumbs += 1
            continue
        if stype == "legacy_thumb" and (d_low, norm_stem) in legacy_full_by_dir:
            skipped_thumbs += 1
            continue
        filtered.append(p)
    return filtered, skipped_thumbs


def run_scan_pipeline(
    db: Database,
    thumbs: ThumbStore,
    root_dirs: list[str],
    cfg: AppConfig,
    *,
    stop_event: threading.Event | None = None,
    pause_event: threading.Event | None = None,
    on_progress: ProgressCallback | None = None,
) -> dict[str, Any]:
    """Incrementally scan folders, compute metrics + thumbnails, and run exact/pHash dedup."""
    t0 = time.time()
    if on_progress:
        on_progress({"stage": "discover", "message": "正在遍历目录并配对 NTQQ 原图/缩略图...", "done": 0, "total": 0})

    candidates, skipped_thumbs = _collect_candidate_files(
        root_dirs,
        skip_thumb_if_ori=cfg.skip_ntqq_thumb_if_ori_exists,
        stop_event=stop_event,
        on_progress=on_progress,
    )

    # Filter out already-scanned unchanged paths for instant resume
    with db.read() as conn:
        existing_paths = {
            row["path"]: row["file_size"]
            for row in conn.execute("SELECT path, file_size FROM images").fetchall()
        }

    discovered_count = len(candidates)
    to_process: list[Path] = []
    skipped_existing = 0
    for p in candidates:
        sp = str(p)
        if sp in existing_paths:
            skipped_existing += 1
            continue
        to_process.append(p)
    # Free full-library path dict & candidate list immediately before starting image decoding
    existing_paths.clear()
    candidates.clear()

    # Register scan roots
    now = time.time()
    with db.write() as conn:
        for rd in root_dirs:
            conn.execute(
                """
                INSERT INTO scan_roots(path, root_type, total_files, last_scan_at)
                VALUES (?, 'ntqq_or_folder', ?, ?)
                ON CONFLICT(path) DO UPDATE SET total_files=excluded.total_files, last_scan_at=excluded.last_scan_at
                """,
                (rd, discovered_count, now),
            )

    total = len(to_process)
    processed = 0
    inserted = 0
    corrupted = 0
    batch_results: list[ImageAnalysisResult] = []
    flush_size = 200

    def flush_batch(results: list[ImageAnalysisResult]) -> None:
        nonlocal inserted, corrupted
        if not results:
            return
        # Collect unique tags across batch
        tag_defs_set: dict[str, tuple[str, str, str]] = {}
        for r in results:
            for tname, zh, ns, _ in r.rule_tags:
                tag_defs_set[tname] = (tname, zh, ns)
        tag_map = db.ensure_tags(list(tag_defs_set.values()))

        thumb_pairs: list[tuple[int, bytes]] = []
        tag_rows: list[tuple[int, int, float, str]] = []
        fts_ids: list[int] = []
        ts = time.time()

        with db.write() as conn:
            for r in results:
                cur = conn.execute(
                    """
                    INSERT OR IGNORE INTO images (
                        path, filename, rel_month, source_type, file_size, mtime, real_ext,
                        width, height, aspect_ratio, is_animated, frame_count,
                        has_exif, has_ai_meta, blake3_hash, phash, corrupted,
                        entropy, sharpness, edge_density, bloat_ratio,
                        info_score, waste_score, aesthetic_score,
                        primary_category, stage_flags, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        r.path, r.filename, r.rel_month, r.source_type, r.file_size, r.mtime, r.real_ext,
                        r.width, r.height, r.aspect_ratio, r.is_animated, r.frame_count,
                        r.has_exif, r.has_ai_meta, r.blake3_hash, r.phash, r.corrupted,
                        r.entropy, r.sharpness, r.edge_density, r.bloat_ratio,
                        r.info_score, r.waste_score, r.aesthetic_score,
                        r.primary_category, STAGE_SCANNED, ts,
                    ),
                )
                if cur.rowcount > 0:
                    img_id = int(cur.lastrowid)
                    inserted += 1
                    if r.corrupted:
                        corrupted += 1
                    if r.thumb_bytes:
                        thumb_pairs.append((img_id, r.thumb_bytes))
                    for tname, _, _, sc in r.rule_tags:
                        tid = tag_map.get(tname)
                        if tid is not None:
                            tag_rows.append((img_id, tid, sc, "rule"))
                    fts_ids.append(img_id)

        if thumb_pairs:
            thumbs.put_many(thumb_pairs)
        if tag_rows:
            db.upsert_image_tags(tag_rows)
        if fts_ids:
            db.sync_fts_batch(fts_ids)

    # Cap scan threads at 12 and disable nested OpenCV worker pools (prevents 12x16=192 OpenCV arenas!)
    workers = max(1, min(cfg.scan_workers, 12))
    max_in_flight = max(16, workers * 3)
    prev_cv_threads = cv2.getNumThreads()
    cv2.setNumThreads(1)
    try:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            idx_submit = 0
            in_flight: set[Future[ImageAnalysisResult]] = set()
            while idx_submit < total or in_flight:
                if stop_event and stop_event.is_set():
                    for f in in_flight:
                        f.cancel()
                    break
                while pause_event and pause_event.is_set():
                    if stop_event and stop_event.is_set():
                        break
                    time.sleep(0.25)
                if stop_event and stop_event.is_set():
                    for f in in_flight:
                        f.cancel()
                    break

                while idx_submit < total and len(in_flight) < max_in_flight:
                    if stop_event and stop_event.is_set():
                        break
                    p = to_process[idx_submit]
                    idx_submit += 1
                    in_flight.add(
                        pool.submit(
                            analyze_image_file,
                            p,
                            tiny_dim=cfg.tiny_dim_threshold,
                            tiny_size=cfg.tiny_size_threshold,
                            thumb_max_side=cfg.thumb_max_side,
                            thumb_quality=cfg.thumb_quality,
                        )
                    )

                if not in_flight:
                    break
                done_set, _ = wait(in_flight, timeout=0.5, return_when=FIRST_COMPLETED)
                for fut in done_set:
                    in_flight.discard(fut)
                    if stop_event and stop_event.is_set():
                        continue
                    try:
                        batch_results.append(fut.result())
                    except Exception:
                        corrupted += 1
                    processed += 1
                    if len(batch_results) >= flush_size:
                        flush_batch(batch_results)
                        batch_results.clear()
                        if processed % 2000 == 0:
                            trim_process_memory(db, trim_working_set=False)
                        if on_progress:
                            elapsed = max(0.01, time.time() - t0)
                            on_progress(
                                {
                                    "stage": "scan",
                                    "message": f"正在扫描分析图片 ({processed}/{total})",
                                    "done": processed,
                                    "total": total,
                                    "speed": round(processed / elapsed, 1),
                                    "skipped_thumbs": skipped_thumbs,
                                    "skipped_existing": skipped_existing,
                                }
                            )
    finally:
        cv2.setNumThreads(prev_cv_threads)
        to_process.clear()

    if batch_results:
        flush_batch(batch_results)
        batch_results.clear()
    trim_process_memory(db, trim_working_set=True)

    dedup_stats = {"groups": 0, "duplicate_files": 0}
    video_pair_stats: dict[str, Any] = {"paired_count": 0, "paired_total_bytes": 0, "orphan_cover_count": 0}
    if not (stop_event and stop_event.is_set()):
        if on_progress:
            on_progress({"stage": "dedup", "message": "正在执行精确哈希 + 精准感知哈希去重分组...", "done": total, "total": total})
        dedup_stats = run_dedup_grouping(
            db, thumbs=thumbs, hamming_threshold=cfg.phash_hamming_threshold, on_progress=on_progress
        )
        if on_progress:
            on_progress({"stage": "video_pair", "message": "正在自动配对目录内的原视频与封面图...", "done": total, "total": total})
        video_pair_stats = pair_images_with_videos(db, extra_roots=root_dirs)

    elapsed = round(time.time() - t0, 2)
    vp_note = (
        f" · 关联原视频 {video_pair_stats['paired_count']:,} 个"
        if video_pair_stats.get("paired_count", 0) > 0
        else ""
    )
    return {
        "discovered": discovered_count,
        "skipped_thumbs": skipped_thumbs,
        "skipped_existing": skipped_existing,
        "newly_inserted": inserted,
        "corrupted": corrupted,
        "dedup": dedup_stats,
        "video_pairing": video_pair_stats,
        "elapsed_sec": elapsed,
        "message": f"扫描完成 ({elapsed}s)：新增 {inserted:,} 张（已存在跳过 {skipped_existing:,} · 跳过缩略图 {skipped_thumbs:,}）{vp_note}",
    }


def _load_tiny_rgb16(thumbs: ThumbStore, image_id: int, cache: OrderedDict[int, np.ndarray | None]) -> np.ndarray | None:
    """Decode LMDB WebP thumbnail to a 16x16 RGB int16 array for ultra-fast color verification."""
    if image_id in cache:
        cache.move_to_end(image_id)
        return cache[image_id]
    raw = thumbs.get(image_id)
    arr: np.ndarray | None = None
    if raw:
        try:
            with Image.open(io.BytesIO(raw)) as im:
                with im.convert("RGB") as rgb_im:
                    with rgb_im.resize((16, 16), Image.Resampling.BILINEAR) as small_im:
                        arr = np.asarray(small_im, dtype=np.int16).copy()
        except Exception:
            arr = None
    cache[image_id] = arr
    if len(cache) > 16384:
        cache.popitem(last=False)
    return arr


def _rgb16_similar(
    a: np.ndarray | None,
    b: np.ndarray | None,
    max_mad: float = 10.0,
    max_p90: float = 24.0,
    min_corr: float = 0.92,
) -> bool:
    """Verify two 16x16 RGB thumbnails match in both absolute color (MAD/p90) and spatial structure (Pearson r)."""
    if a is None or b is None:
        return False
    diff = np.abs(a - b)
    if float(diff.mean()) > max_mad:
        return False
    if float(np.percentile(diff, 90)) > max_p90:
        return False
    af = a.astype(np.float32).ravel()
    bf = b.astype(np.float32).ravel()
    af -= af.mean()
    bf -= bf.mean()
    denom = float(np.linalg.norm(af) * np.linalg.norm(bf))
    if denom < 1e-4:
        # Both are nearly uniform solid colors -> rely on exact BLAKE3 only, never perceptual merge
        return False
    return float(np.dot(af, bf) / denom) >= min_corr


def run_dedup_grouping(
    db: Database,
    thumbs: ThumbStore | None = None,
    hamming_threshold: int = 3,
    on_progress: ProgressCallback | None = None,
) -> dict[str, int]:
    """
    Million-scale Zero-Snowball Deduplicator:
      1. Exact byte-for-byte BLAKE3 grouping (100% exact).
      2. Non-transitive Leader-Verified Star perceptual grouping (NO Union-Find chaining!):
         - Skips degenerate low-entropy dHashes (popcount < 10 or > 54).
         - Requires exact Hamming <= threshold directly to the group Leader.
         - Enforces aspect-ratio similarity (within 12%) & animation/frame-count match.
         - Verifies 16x16 RGB pixel MAD <= 12.0 via LMDB thumbnails to eliminate false merges!
    """
    if on_progress:
        on_progress({"stage": "dedup", "message": "正在加载去重元数据...", "done": 0, "total": 0})

    with db.read() as conn:
        rows = conn.execute(
            """
            SELECT id, blake3_hash, phash, width, height, aspect_ratio,
                   is_animated, frame_count, file_size, source_type
            FROM images WHERE corrupted = 0
            """
        ).fetchall()

    n = len(rows)
    if n == 0:
        return {"groups": 0, "duplicate_files": 0}

    # 1. Exact BLAKE3 duplicates
    exact_groups: dict[int, list[int]] = {}  # leader_idx -> [member row indices]
    by_blake: dict[str, int] = {}
    for i, r in enumerate(rows):
        h = r["blake3_hash"]
        if h:
            leader = by_blake.get(h)
            if leader is None:
                by_blake[h] = i
                exact_groups[i] = [i]
            else:
                exact_groups[leader].append(i)
        else:
            exact_groups[i] = [i]

    # 2. Non-transitive Leader-Verified Star perceptual near-duplicate grouping
    # Cap effective perceptual threshold at 4 bits to avoid hash collisions at 1M scale
    eff_thresh = min(max(0, int(hamming_threshold)), 4)
    final_groups: dict[int, list[int]] = {}

    if eff_thresh > 0:
        bands: list[dict[int, list[int]]] = [{}, {}, {}, {}]
        rgb_cache: OrderedDict[int, np.ndarray | None] = OrderedDict()
        reps = list(exact_groups.keys())
        total_reps = len(reps)

        for idx_pos, rep in enumerate(reps):
            if on_progress and idx_pos % 20000 == 0:
                on_progress(
                    {
                        "stage": "dedup",
                        "message": f"正在执行零误合并感知去重 ({idx_pos:,}/{total_reps:,})...",
                        "done": idx_pos,
                        "total": total_reps,
                    }
                )

            r = rows[rep]
            raw_ph = r["phash"]
            if raw_ph is None:
                final_groups[rep] = exact_groups[rep]
                continue

            ph = int(raw_ph) & 0xFFFFFFFFFFFFFFFF
            pop = ph.bit_count()
            # Skip low-entropy / solid-border / simple-gradient hashes where dHash collides wildly
            if pop < 10 or pop > 54:
                final_groups[rep] = exact_groups[rep]
                continue

            ar = float(r["aspect_ratio"] or 1.0)
            is_anim = int(r["is_animated"] or 0)
            fc = max(1, int(r["frame_count"] or 1))

            matched_leader: int | None = None
            best_dist = eff_thresh + 1
            checked: set[int] = set()
            rep_rgb: np.ndarray | None = None
            rep_rgb_loaded = False

            for b in range(4):
                key = (ph >> (b * 16)) & 0xFFFF
                bucket = bands[b].get(key)
                if not bucket:
                    continue
                for leader in bucket:
                    if leader in checked:
                        continue
                    checked.add(leader)
                    lr = rows[leader]
                    # Fast structural guards before Hamming / pixel check
                    if int(lr["is_animated"] or 0) != is_anim:
                        continue
                    if is_anim:
                        lfc = max(1, int(lr["frame_count"] or 1))
                        if min(fc, lfc) / max(fc, lfc) < 0.85:
                            continue
                    lar = float(lr["aspect_ratio"] or 1.0)
                    if min(ar, lar) / max(ar, lar) < 0.88:
                        continue

                    lph = int(lr["phash"]) & 0xFFFFFFFFFFFFFFFF
                    dist = hamming_distance64(ph, lph)
                    if dist > eff_thresh or dist >= best_dist:
                        continue

                    # Confirm with 16x16 RGB thumbnail pixel similarity via LMDB
                    if thumbs is not None:
                        if not rep_rgb_loaded:
                            rep_rgb = _load_tiny_rgb16(thumbs, int(r["id"]), rgb_cache)
                            rep_rgb_loaded = True
                        leader_rgb = _load_tiny_rgb16(thumbs, int(lr["id"]), rgb_cache)
                        if not _rgb16_similar(rep_rgb, leader_rgb):
                            continue

                    best_dist = dist
                    matched_leader = leader
                    if dist == 0:
                        break
                if best_dist == 0:
                    break

            if matched_leader is not None:
                # Attach strictly to verified Leader (never index `rep` as a leader -> zero snowballing!)
                final_groups[matched_leader].extend(exact_groups[rep])
            else:
                final_groups[rep] = exact_groups[rep]
                for b in range(4):
                    key = (ph >> (b * 16)) & 0xFFFF
                    bucket = bands[b].setdefault(key, [])
                    if len(bucket) < 128:
                        bucket.append(rep)
        rgb_cache.clear()
        bands.clear()
    else:
        final_groups = exact_groups

    updates: list[tuple[int, int, int, int]] = []  # (dup_group_id, dup_count, is_primary, id)
    high_freq_ids: list[int] = []
    dup_group_counter = 0
    extra_dups = 0

    for members in final_groups.values():
        cnt = len(members)
        if cnt == 1:
            idx = members[0]
            updates.append((0, 1, 1, int(rows[idx]["id"])))
            continue

        dup_group_counter += 1
        extra_dups += cnt - 1

        # Rank best image as primary: Ori > Legacy C2C/Group2 > other > Thumb/Legacy Thumb, then pixel area, then size
        def rank_key(idx: int) -> tuple[int, int, int]:
            r = rows[idx]
            st = r["source_type"]
            if st == "ori":
                src_prio = 3
            elif st in ("legacy_c2c", "legacy_group2", "legacy_group"):
                src_prio = 2
            elif st in ("thumb", "legacy_thumb"):
                src_prio = 0
            else:
                src_prio = 1
            area = int(r["width"]) * int(r["height"])
            return (src_prio, area, int(r["file_size"]))

        members.sort(key=rank_key, reverse=True)
        for rank, idx in enumerate(members):
            img_id = int(rows[idx]["id"])
            updates.append((dup_group_counter, cnt, 1 if rank == 0 else 0, img_id))
            if cnt >= 3:
                high_freq_ids.append(img_id)

    if on_progress:
        on_progress({"stage": "dedup", "message": f"正在写入 {len(updates):,} 条去重结果...", "done": n, "total": n})

    tmap = db.ensure_tags([("attr:high_freq", "高频转发(≥3次)", "attr")])
    hf_tid = tmap["attr:high_freq"]

    with db.write() as conn:
        conn.executemany(
            "UPDATE images SET dup_group_id=?, dup_count=?, is_primary_in_dup=? WHERE id=?",
            updates,
        )
        # Clear stale high-frequency tags from previous dedup runs before inserting fresh ones
        conn.execute("DELETE FROM image_tags WHERE tag_id=?", (hf_tid,))

    if high_freq_ids:
        db.upsert_image_tags([(iid, hf_tid, 0.95, "rule") for iid in high_freq_ids])

    updates.clear()
    high_freq_ids.clear()
    final_groups.clear()
    exact_groups.clear()
    by_blake.clear()
    del rows
    trim_process_memory(db, trim_working_set=True)
    return {"groups": dup_group_counter, "duplicate_files": extra_dups}


def run_prune_missing_pipeline(
    db: Database,
    thumbs: ThumbStore,
    cfg: AppConfig,
    *,
    stop_event: threading.Event | None = None,
    on_progress: ProgressCallback | None = None,
) -> dict[str, Any]:
    """
    Sync externally deleted files with the database without wiping surviving vectors/tags:
      - Checks all recorded `images.path` concurrently for disk existence.
      - Removes missing/ghost rows from `images`, `image_tags`, `images_fts`, `nsfw_manual_labels`,
        `sample_labels`, and LMDB `thumbs`.
      - Refreshes duplicate groups automatically if any records were removed.
    """
    t0 = time.time()
    with db.read() as conn:
        rows = conn.execute("SELECT id, path FROM images ORDER BY id ASC").fetchall()

    total = len(rows)
    if total == 0:
        return {"checked": 0, "removed": 0, "remaining": 0, "elapsed_sec": 0.0, "message": "当前图库为空"}

    if on_progress:
        on_progress({"stage": "prune", "message": f"正在校验 {total:,} 条记录的磁盘文件是否存在...", "done": 0, "total": total})

    missing_ids: list[int] = []
    checked = 0
    chunk_size = 4000
    workers = max(4, min(16, cfg.scan_workers))

    def _check_missing(item: tuple[int, str]) -> int | None:
        return None if os.path.exists(item[1]) else item[0]

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for start in range(0, total, chunk_size):
            if stop_event and stop_event.is_set():
                break
            batch = [(int(r["id"]), str(r["path"])) for r in rows[start : start + chunk_size]]
            for res in pool.map(_check_missing, batch):
                if res is not None:
                    missing_ids.append(res)
            checked += len(batch)
            if on_progress:
                on_progress(
                    {
                        "stage": "prune",
                        "message": f"正在校验磁盘文件 ({checked:,}/{total:,})，发现已删除 {len(missing_ids):,} 条...",
                        "done": checked,
                        "total": total,
                    }
                )

    removed = 0
    if missing_ids and not (stop_event and stop_event.is_set()):
        with db.write() as conn:
            for i in range(0, len(missing_ids), 500):
                chunk = missing_ids[i : i + 500]
                ph = ",".join("?" * len(chunk))
                conn.execute(f"DELETE FROM images WHERE id IN ({ph})", chunk)
                conn.execute(f"DELETE FROM image_tags WHERE image_id IN ({ph})", chunk)
                conn.execute(f"DELETE FROM images_fts WHERE rowid IN ({ph})", chunk)
                conn.execute(f"DELETE FROM nsfw_manual_labels WHERE image_id IN ({ph})", chunk)
                conn.execute(f"DELETE FROM category_manual_labels WHERE image_id IN ({ph})", chunk)
                conn.execute(f"DELETE FROM sample_labels WHERE image_id IN ({ph})", chunk)
                removed += len(chunk)
        for i in range(0, len(missing_ids), 500):
            thumbs.delete_many(missing_ids[i : i + 500])

    dedup_stats = {"groups": 0, "duplicate_files": 0}
    if removed > 0 and not (stop_event and stop_event.is_set()):
        if on_progress:
            on_progress({"stage": "dedup", "message": f"已清理 {removed:,} 条失效记录，正在刷新去重分组...", "done": total, "total": total})
        dedup_stats = run_dedup_grouping(
            db, thumbs=thumbs, hamming_threshold=cfg.phash_hamming_threshold, on_progress=on_progress
        )

    elapsed = round(time.time() - t0, 2)
    remaining = total - removed
    msg = (
        f"同步完成 ({elapsed}s)：检查 {checked:,} 条，清理已删除文件 {removed:,} 条，保留存活 {remaining:,} 条（向量与 AI 标签已完整保留）"
        if removed > 0
        else f"同步完成 ({elapsed}s)：已校验 {checked:,} 条记录，全部文件均存在，无需清理"
    )
    if on_progress:
        on_progress({"stage": "prune", "message": msg, "done": checked, "total": total})

    return {
        "checked": checked,
        "removed": removed,
        "remaining": remaining,
        "dedup": dedup_stats,
        "elapsed_sec": elapsed,
        "message": msg,
    }


def _build_single_thumb(path_str: str, max_side: int, quality: int) -> bytes | None:
    raw = b""
    try:
        raw = Path(path_str).read_bytes()
        with Image.open(io.BytesIO(raw)) as im:
            im.seek(0)
            if max(im.size) >= max_side * 2:
                try:
                    im.draft("RGB", (max_side * 2, max_side * 2))
                except Exception:
                    pass
            transposed: Image.Image | None = None
            rgb: Image.Image | None = None
            try:
                transposed = ImageOps.exif_transpose(im)
                rgb = transposed.convert("RGB")
                rgb.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
                buf = io.BytesIO()
                rgb.save(buf, format="WEBP", quality=quality, method=4)
                return buf.getvalue()
            finally:
                if rgb is not None:
                    try:
                        rgb.close()
                    except Exception:
                        pass
                if transposed is not None and transposed is not im:
                    try:
                        transposed.close()
                    except Exception:
                        pass
    except Exception:
        return None
    finally:
        raw = b""


def run_rebuild_thumbs_pipeline(
    db: Database,
    thumbs: ThumbStore,
    cfg: AppConfig,
    *,
    stop_event: threading.Event | None = None,
    on_progress: ProgressCallback | None = None,
) -> dict[str, Any]:
    """Regenerate fresh 256px WebP LMDB thumbnails for every alive image directly from disk files."""
    t0 = time.time()
    with db.read() as conn:
        rows = conn.execute("SELECT id, path FROM images WHERE corrupted = 0 ORDER BY id ASC").fetchall()
    total = len(rows)
    if total == 0:
        return {"rebuilt": 0, "failed": 0, "elapsed_sec": 0.0}

    rebuilt = 0
    failed = 0
    done = 0
    workers = max(2, min(12, int(cfg.scan_workers or 8)))
    max_side = int(cfg.thumb_max_side or 256)
    quality = int(cfg.thumb_quality or 78)

    prev_cv_threads = cv2.getNumThreads()
    cv2.setNumThreads(1)
    try:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for s in range(0, total, 128):
                if stop_event and stop_event.is_set():
                    break
                chunk = rows[s : s + 128]
                results = list(pool.map(lambda r: (int(r["id"]), _build_single_thumb(r["path"], max_side, quality)), chunk))
                pairs: list[tuple[int, bytes]] = []
                for iid, data in results:
                    if data:
                        pairs.append((iid, data))
                        rebuilt += 1
                    else:
                        failed += 1
                if pairs:
                    thumbs.put_many(pairs)
                done += len(chunk)
                if done % 1024 == 0:
                    trim_process_memory(db, trim_working_set=False)
                if on_progress:
                    spd = done / max(0.05, time.time() - t0)
                    on_progress(
                        {
                            "stage": "rebuild_thumbs",
                            "message": f"正在从原图重建缩略图缓存 ({done:,}/{total:,})",
                            "done": done,
                            "total": total,
                            "speed": round(spd, 1),
                        }
                    )
    finally:
        cv2.setNumThreads(prev_cv_threads)
        del rows
        trim_process_memory(db, trim_working_set=True)

    elapsed = round(time.time() - t0, 2)
    return {
        "rebuilt": rebuilt,
        "failed": failed,
        "elapsed_sec": elapsed,
        "message": f"缩略图缓存重建完成 ({elapsed}s)：成功 {rebuilt:,} 张，跳过/失败 {failed:,} 张",
    }
