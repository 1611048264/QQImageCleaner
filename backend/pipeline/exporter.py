"""
Dual-Channel Safe Exporter (SFW / NSFW Strict Separation) & Reversible Quarantine Cleanup.
"""

from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path
from typing import Any

from backend.storage.database import Database


def _safe_folder_name(name: str) -> str:
    clean = "".join(c if c.isalnum() or c in ("-", "_", ".", " ") else "_" for c in name).strip()
    return clean or "other"


def _unique_dest(dest: Path) -> Path:
    if not dest.exists():
        return dest
    stem = dest.stem
    suf = dest.suffix
    parent = dest.parent
    for i in range(1, 10000):
        cand = parent / f"{stem}_{i}{suf}"
        if not cand.exists():
            return cand
    return parent / f"{stem}_{int(time.time() * 1000)}{suf}"


def _transfer_file(src: Path, dest: Path, mode: str = "hardlink") -> str:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if mode == "hardlink":
        try:
            os.link(src, dest)
            return "hardlink"
        except OSError:
            # Cross-drive hardlink not supported -> transparent copy fallback
            shutil.copy2(src, dest)
            return "copy_fallback"
    shutil.copy2(src, dest)
    return "copy"


def export_kept_images(
    db: Database,
    *,
    sfw_dir: str,
    nsfw_dir: str = "",
    transfer_mode: str = "hardlink",  # hardlink | copy
    include_status: str = "keep",
    write_tag_txt: bool = False,
    write_eagle_json: bool = False,
    separate_nsfw: bool = False,
    only_primary_dup: bool = True,
    include_paired_videos: bool = True,
) -> dict[str, Any]:
    """
    Export curated kept images into a unified timestamped `keep_batch_*` folder
    mirroring the exact original drive-stripped directory structure & filenames
    (identical to Quarantine layout, with no SFW/NSFW separation), plus an
    `undo_manifest.json` so files & paired videos can be cleanly restored anytime.
    """
    _ = (nsfw_dir, separate_nsfw)  # Deprecated SFW/NSFW separation kept in signature for backwards compatibility
    export_root = Path(sfw_dir).resolve()
    export_root.mkdir(parents=True, exist_ok=True)
    ts_label = time.strftime("%Y%m%d_%H%M%S")
    batch_dir = export_root / f"keep_batch_{ts_label}"

    where = ["corrupted = 0", "user_status = ?"]
    if only_primary_dup:
        where.append("is_primary_in_dup = 1")

    with db.read() as conn:
        rows = conn.execute(
            f"SELECT * FROM images WHERE {' AND '.join(where)} ORDER BY id ASC",
            (include_status,),
        ).fetchall()
        img_ids = [int(r["id"]) for r in rows]
        tags_by_img: dict[int, list[dict[str, Any]]] = {}
        for start in range(0, len(img_ids), 500):
            chunk = img_ids[start : start + 500]
            ph = ",".join("?" * len(chunk))
            trows = conn.execute(
                f"""
                SELECT it.image_id, t.name, t.zh_name, t.namespace, it.score
                FROM image_tags it JOIN tags t ON t.id = it.tag_id
                WHERE it.image_id IN ({ph})
                ORDER BY it.score DESC
                """,
                chunk,
            ).fetchall()
            for tr in trows:
                tags_by_img.setdefault(int(tr["image_id"]), []).append(dict(tr))

    exported_count = 0
    exported_sfw = 0
    exported_nsfw = 0
    exported_videos = 0
    missing_src = 0
    total_bytes = 0
    exported_video_srcs: set[str] = set()
    manifest_records: list[dict[str, Any]] = []

    if rows:
        batch_dir.mkdir(parents=True, exist_ok=True)

    for r in rows:
        src = Path(r["path"])
        if not src.exists():
            missing_src += 1
            continue

        img_id = int(r["id"])
        rating = r["nsfw_rating"] or "general"
        is_nsfw = rating in ("questionable", "explicit")
        img_tags = tags_by_img.get(img_id, [])

        # Mirror exact original drive-stripped relative directory & filename (identical to Quarantine!)
        rel = Path(*src.parts[1:]) if len(src.parts) > 1 else Path(src.name)
        dest = _unique_dest(batch_dir / rel)
        actual_mode = _transfer_file(src, dest, mode=transfer_mode)
        total_bytes += int(r["file_size"])
        exported_count += 1
        if is_nsfw:
            exported_nsfw += 1
        else:
            exported_sfw += 1

        # Mirror paired original video at its own exact original relative directory & filename
        paired_vid_rec: dict[str, str] | None = None
        paired_video_src_str = str(r["paired_video_path"] or "") if "paired_video_path" in r.keys() else ""
        if include_paired_videos and paired_video_src_str:
            vsrc = Path(paired_video_src_str)
            vkey = str(vsrc).lower()
            if vsrc.is_file() and vkey not in exported_video_srcs:
                exported_video_srcs.add(vkey)
                vrel = Path(*vsrc.parts[1:]) if len(vsrc.parts) > 1 else Path(vsrc.name)
                vdest = _unique_dest(batch_dir / vrel)
                try:
                    _transfer_file(vsrc, vdest, mode=transfer_mode)
                    paired_vid_rec = {"src": str(vsrc), "dest": str(vdest)}
                    exported_videos += 1
                    total_bytes += int(vsrc.stat().st_size)
                except Exception:
                    pass

        tag_list_zh = [t["zh_name"] or t["name"] for t in img_tags]
        tag_list_en = [t["name"] for t in img_tags]

        if write_tag_txt and tag_list_zh:
            dest.with_name(f"{dest.name}.txt").write_text(", ".join(tag_list_zh), encoding="utf-8")

        rec: dict[str, Any] = {
            "id": img_id,
            "src": str(src),
            "dest": str(dest),
            "mode": actual_mode,
            "is_nsfw": is_nsfw,
            "nsfw_rating": rating,
            "category": r["primary_category"],
            "info_score": r["info_score"],
            "aesthetic_score": r["aesthetic_score"],
            "tags_zh": tag_list_zh,
            "tags_en": tag_list_en,
        }
        if paired_vid_rec is not None:
            rec["paired_video"] = paired_vid_rec
            rec["paired_video_src"] = paired_vid_rec["src"]
            rec["paired_video_dest"] = paired_vid_rec["dest"]
        manifest_records.append(rec)

    if not manifest_records:
        try:
            if batch_dir.exists():
                batch_dir.rmdir()
        except OSError:
            pass
        return {
            "exported_count": 0,
            "exported_sfw": 0,
            "exported_nsfw": 0,
            "exported_videos": 0,
            "missing_src": missing_src,
            "total_bytes": 0,
            "batch_dir": "",
            "manifest_path": "",
        }

    manifest_path = batch_dir / "undo_manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "kind": "export_keep",
                "created_at": time.time(),
                "exported_at": time.time(),
                "transfer_mode": transfer_mode,
                "exported_count": exported_count,
                "sfw_count": exported_sfw,
                "nsfw_count": exported_nsfw,
                "video_count": exported_videos,
                "missing_src": missing_src,
                "total_bytes": total_bytes,
                "items": manifest_records,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    if write_eagle_json:
        eagle_path = batch_dir / f"eagle_tags_import_{ts_label}.json"
        eagle_payload = [
            {
                "path": rec["dest"],
                "tags": rec["tags_zh"][:25],
                "annotation": f"Category:{rec['category']} | Rating:{rec['nsfw_rating']} | Info:{rec['info_score']} | Aesthetic:{rec['aesthetic_score']}",
            }
            for rec in manifest_records
        ]
        eagle_path.write_text(json.dumps(eagle_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    with db.write() as conn:
        conn.execute(
            """
            INSERT INTO export_history(mode, target_dir, item_count, total_bytes, manifest_path, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                f"export_{transfer_mode}",
                str(batch_dir),
                exported_count,
                total_bytes,
                str(manifest_path),
                time.time(),
            ),
        )

    return {
        "exported_count": exported_count,
        "exported_sfw": exported_sfw,
        "exported_nsfw": exported_nsfw,
        "exported_videos": exported_videos,
        "missing_src": missing_src,
        "total_bytes": total_bytes,
        "batch_dir": str(batch_dir),
        "manifest_path": str(manifest_path),
    }


def restore_exported_batch(manifest_path: str) -> dict[str, Any]:
    """
    Non-destructively copy any missing original images & paired videos from an exported
    `keep_batch_*` archive back to their exact original paths recorded in `undo_manifest.json`.
    Never overwrites files that still exist at their original location and keeps the exported archive intact.
    """
    mpath = Path(manifest_path) if manifest_path else None
    if mpath is None or not mpath.is_file():
        raise FileNotFoundError("导出清单文件不存在或已被移除")

    data = json.loads(mpath.read_text(encoding="utf-8"))
    items = data.get("items", [])
    restored = 0
    restored_videos = 0
    already_exists = 0
    missing_backup = 0
    failed = 0

    for item in items:
        src = Path(item["src"])
        dest = Path(item["dest"])
        if src.exists():
            already_exists += 1
        elif not dest.exists():
            missing_backup += 1
        else:
            try:
                src.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(dest, src)
                restored += 1
            except Exception:
                failed += 1

        pv = item.get("paired_video")
        if not isinstance(pv, dict) and item.get("paired_video_src") and item.get("paired_video_dest"):
            pv = {"src": item["paired_video_src"], "dest": item["paired_video_dest"]}
        if isinstance(pv, dict) and pv.get("src") and pv.get("dest"):
            vsrc = Path(str(pv["src"]))
            vdest = Path(str(pv["dest"]))
            if not vsrc.exists() and vdest.exists():
                try:
                    vsrc.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(vdest, vsrc)
                    restored_videos += 1
                except Exception:
                    failed += 1

    msg = (
        f"已还原缺失原文件：图片 {restored:,} 张"
        + (f" + 配对视频 {restored_videos:,} 个" if restored_videos > 0 else "")
        + (f"，原位已存在跳过 {already_exists:,} 张" if already_exists > 0 else "")
        + (f"，归档文件缺失 {missing_backup:,} 张" if missing_backup > 0 else "")
        + (f"，失败 {failed:,} 个" if failed > 0 else "")
        + "（导出归档备份本身完整保留）"
    )
    return {
        "restored": restored,
        "restored_videos": restored_videos,
        "already_exists": already_exists,
        "missing_backup": missing_backup,
        "failed": failed,
        "message": msg,
    }


def quarantine_trash_images(
    db: Database,
    *,
    quarantine_dir: str,
    dry_run: bool = False,
    include_paired_videos: bool = True,
) -> dict[str, Any]:
    """
    Safely move `user_status='trash'` files into a timestamped quarantine folder
    with a 100% reversible undo_manifest.json. Never permanently deletes files automatically!
    """
    qroot = Path(quarantine_dir).resolve()
    ts_label = time.strftime("%Y%m%d_%H%M%S")
    batch_dir = qroot / f"trash_batch_{ts_label}"

    with db.read() as conn:
        rows = conn.execute(
            "SELECT * FROM images WHERE user_status='trash' ORDER BY id ASC"
        ).fetchall()
        row_ids = [int(r["id"]) for r in rows]
        tags_by_img: dict[int, list[dict[str, Any]]] = {}
        for start in range(0, len(row_ids), 500):
            chunk = row_ids[start : start + 500]
            ph = ",".join("?" * len(chunk))
            trows = conn.execute(
                f"""
                SELECT it.image_id, t.name, t.zh_name, t.namespace, it.score, it.source
                FROM image_tags it JOIN tags t ON t.id = it.tag_id
                WHERE it.image_id IN ({ph})
                """,
                chunk,
            ).fetchall()
            for tr in trows:
                tags_by_img.setdefault(int(tr["image_id"]), []).append(
                    {
                        "name": tr["name"],
                        "zh_name": tr["zh_name"],
                        "namespace": tr["namespace"],
                        "score": float(tr["score"]),
                        "source": tr["source"],
                    }
                )

    if dry_run:
        existing_cnt = 0
        total_b = 0
        seen_vids: set[str] = set()
        vid_cnt = 0
        vid_b = 0
        for r in rows:
            if Path(r["path"]).exists():
                existing_cnt += 1
                total_b += int(r["file_size"])
            if include_paired_videos and "paired_video_path" in r.keys():
                vp_s = str(r["paired_video_path"] or "")
                if vp_s and vp_s.lower() not in seen_vids:
                    vp = Path(vp_s)
                    if vp.is_file():
                        seen_vids.add(vp_s.lower())
                        vid_cnt += 1
                        try:
                            vid_b += int(vp.stat().st_size)
                        except OSError:
                            vid_b += int(r["paired_video_size"] or 0)
        return {
            "dry_run": True,
            "would_move": existing_cnt,
            "reclaimable_bytes": total_b + vid_b,
            "reclaimable_image_bytes": total_b,
            "would_move_videos": vid_cnt,
            "reclaimable_video_bytes": vid_b,
            "target_dir": str(batch_dir),
        }

    batch_dir.mkdir(parents=True, exist_ok=True)
    moved_records: list[dict[str, Any]] = []
    moved_ids: list[int] = []
    moved_video_srcs: set[str] = set()
    moved_videos_count = 0
    total_bytes = 0
    video_bytes = 0
    errors = 0

    for r in rows:
        src = Path(r["path"])
        if not src.exists():
            continue
        # Preserve drive-stripped relative path inside quarantine
        rel = Path(*src.parts[1:]) if len(src.parts) > 1 else Path(src.name)
        dest = _unique_dest(batch_dir / rel)
        dest.parent.mkdir(parents=True, exist_ok=True)
        try:
            shutil.move(str(src), str(dest))
            img_id = int(r["id"])
            row_dict = dict(r)
            paired_vid_rec: dict[str, str] | None = None
            if include_paired_videos and row_dict.get("paired_video_path"):
                vsrc = Path(str(row_dict["paired_video_path"]))
                vkey = str(vsrc).lower()
                if vsrc.is_file() and vkey not in moved_video_srcs:
                    vrel = Path(*vsrc.parts[1:]) if len(vsrc.parts) > 1 else Path(vsrc.name)
                    vdest = _unique_dest(batch_dir / vrel)
                    vdest.parent.mkdir(parents=True, exist_ok=True)
                    try:
                        vsz = int(vsrc.stat().st_size)
                        shutil.move(str(vsrc), str(vdest))
                        moved_video_srcs.add(vkey)
                        moved_videos_count += 1
                        video_bytes += vsz
                        total_bytes += vsz
                        paired_vid_rec = {"src": str(vsrc), "dest": str(vdest)}
                    except Exception:
                        errors += 1
            rec_item: dict[str, Any] = {
                "id": img_id,
                "src": str(src),
                "dest": str(dest),
                "db_row": row_dict,
                "tags": tags_by_img.get(img_id, []),
            }
            if paired_vid_rec is not None:
                rec_item["paired_video"] = paired_vid_rec
            moved_records.append(rec_item)
            moved_ids.append(img_id)
            total_bytes += int(r["file_size"])
        except Exception:
            errors += 1

    if not moved_records:
        try:
            batch_dir.rmdir()
        except OSError:
            pass
        return {
            "dry_run": False,
            "moved_count": 0,
            "reclaimed_bytes": 0,
            "errors": errors,
            "manifest_path": "",
        }

    manifest_path = batch_dir / "undo_manifest.json"
    manifest_path.write_text(
        json.dumps({"created_at": time.time(), "items": moved_records}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    with db.write() as conn:
        for i in range(0, len(moved_ids), 500):
            chunk = moved_ids[i : i + 500]
            ph = ",".join("?" * len(chunk))
            conn.execute(f"DELETE FROM images WHERE id IN ({ph})", chunk)
            conn.execute(f"DELETE FROM image_tags WHERE image_id IN ({ph})", chunk)
            conn.execute(f"DELETE FROM images_fts WHERE rowid IN ({ph})", chunk)
        conn.execute(
            """
            INSERT INTO export_history(mode, target_dir, item_count, total_bytes, manifest_path, created_at)
            VALUES ('quarantine', ?, ?, ?, ?, ?)
            """,
            (str(batch_dir), len(moved_records), total_bytes, str(manifest_path), time.time()),
        )

    return {
        "dry_run": False,
        "moved_count": len(moved_records),
        "moved_videos": moved_videos_count,
        "reclaimed_bytes": total_bytes,
        "reclaimed_video_bytes": video_bytes,
        "errors": errors,
        "manifest_path": str(manifest_path),
    }


_OS_JUNK_FILES = {"thumbs.db", "desktop.ini", ".ds_store"}


def _prune_empty_dirs(root: Path) -> bool:
    """Remove OS junk files (Thumbs.db/desktop.ini) and empty subdirectories including `root` itself."""
    if not root.exists() or not root.is_dir():
        return True
    for dirpath, _dirnames, filenames in os.walk(root, topdown=False):
        dp = Path(dirpath)
        for fn in filenames:
            if fn.lower() in _OS_JUNK_FILES:
                try:
                    (dp / fn).unlink(missing_ok=True)
                except OSError:
                    pass
        try:
            dp.rmdir()
        except OSError:
            pass
    return not root.exists()


def undo_quarantine_batch(
    db: Database,
    manifest_path: str,
    *,
    history_id: int | None = None,
) -> dict[str, Any]:
    """
    Restore every file moved in a quarantine batch back to its original path,
    restore snapshotted DB records (with user_status='unreviewed'), delete the
    empty `trash_batch_*` folder, and remove the completed record from export_history.
    """
    mpath = Path(manifest_path) if manifest_path else None
    if mpath is None or not mpath.exists():
        # Clean up stale history row & any empty leftover `trash_batch_*` directory
        leftover_dirs: list[Path] = []
        if mpath is not None and mpath.parent.name.startswith("trash_batch_"):
            leftover_dirs.append(mpath.parent)
        with db.write() as conn:
            if history_id is not None:
                row = conn.execute("SELECT target_dir, mode FROM export_history WHERE id=?", (int(history_id),)).fetchone()
                if row and row["mode"] == "quarantine" and row["target_dir"]:
                    td = Path(row["target_dir"])
                    if td.name.startswith("trash_batch_"):
                        leftover_dirs.append(td)
                conn.execute("DELETE FROM export_history WHERE id=?", (int(history_id),))
            elif manifest_path:
                rows = conn.execute(
                    "SELECT target_dir FROM export_history WHERE mode='quarantine' AND manifest_path=?",
                    (manifest_path,),
                ).fetchall()
                for r in rows:
                    if r["target_dir"]:
                        td = Path(r["target_dir"])
                        if td.name.startswith("trash_batch_"):
                            leftover_dirs.append(td)
                conn.execute(
                    "DELETE FROM export_history WHERE mode='quarantine' AND manifest_path=?",
                    (manifest_path,),
                )
        dir_removed = True
        for ld in leftover_dirs:
            dir_removed = _prune_empty_dirs(ld) and dir_removed
        return {
            "restored": 0,
            "db_restored": 0,
            "failed": 0,
            "removed_from_history": True,
            "dir_removed": dir_removed,
            "already_empty": True,
        }

    data = json.loads(mpath.read_text(encoding="utf-8"))
    items = data.get("items", [])
    restored = 0
    restored_videos = 0
    failed = 0
    remaining_items: list[dict[str, Any]] = []
    restored_items: list[dict[str, Any]] = []

    for item in items:
        src = Path(item["src"])
        dest = Path(item["dest"])
        img_moved_back = False
        item_failed = False

        if dest.exists():
            try:
                src.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(dest), str(src))
                restored += 1
                img_moved_back = True
            except Exception:
                failed += 1
                item_failed = True

        # Also restore linked paired video file if it was quarantined alongside the image
        pv = item.get("paired_video")
        if isinstance(pv, dict) and pv.get("src") and pv.get("dest"):
            vsrc = Path(str(pv["src"]))
            vdest = Path(str(pv["dest"]))
            if vdest.exists():
                try:
                    vsrc.parent.mkdir(parents=True, exist_ok=True)
                    shutil.move(str(vdest), str(vsrc))
                    restored_videos += 1
                except Exception:
                    failed += 1
                    item_failed = True

        if img_moved_back:
            restored_items.append(item)
        if item_failed:
            remaining_items.append(item)

    # Restore snapshotted SQLite rows (resetting user_status -> 'unreviewed') if present
    db_restored = 0
    if restored_items:
        with db.read() as conn:
            valid_cols = {
                str(r["name"])
                for r in conn.execute("PRAGMA table_info(images)").fetchall()
            }
        tag_defs_map: dict[str, tuple[str, str, str]] = {}
        for it in restored_items:
            for t in it.get("tags") or []:
                tname = str(t.get("name") or "")
                if tname:
                    tag_defs_map[tname] = (
                        tname,
                        str(t.get("zh_name") or tname),
                        str(t.get("namespace") or "general"),
                    )
        tag_id_map = db.ensure_tags(list(tag_defs_map.values())) if tag_defs_map else {}
        tag_rows: list[tuple[int, int, float, str]] = []
        fts_ids: list[int] = []

        with db.write() as conn:
            for it in restored_items:
                row_snap = it.get("db_row")
                if not isinstance(row_snap, dict) or not row_snap.get("path"):
                    continue
                row_copy = {k: v for k, v in row_snap.items() if k in valid_cols}
                row_copy["user_status"] = "unreviewed"
                cols = list(row_copy.keys())
                ph = ",".join("?" * len(cols))
                cur = conn.execute(
                    f"INSERT OR IGNORE INTO images ({','.join(cols)}) VALUES ({ph})",
                    [row_copy[c] for c in cols],
                )
                if cur.rowcount > 0:
                    iid = int(row_copy.get("id") or cur.lastrowid)
                    db_restored += 1
                    fts_ids.append(iid)
                    for t in it.get("tags") or []:
                        tid = tag_id_map.get(str(t.get("name") or ""))
                        if tid is not None:
                            tag_rows.append(
                                (iid, tid, float(t.get("score") or 1.0), str(t.get("source") or "rule"))
                            )

        if tag_rows:
            db.upsert_image_tags(tag_rows)
        if fts_ids:
            db.sync_fts_batch(fts_ids)

    removed_from_history = False
    dir_removed = False
    if failed == 0:
        # Entire batch restored (or already empty): remove manifest, prune empty folders, remove history record
        try:
            mpath.unlink(missing_ok=True)
            dir_removed = _prune_empty_dirs(mpath.parent)
        except OSError:
            pass
        with db.write() as conn:
            if history_id is not None:
                conn.execute("DELETE FROM export_history WHERE id=?", (int(history_id),))
            else:
                conn.execute(
                    "DELETE FROM export_history WHERE mode='quarantine' AND manifest_path=?",
                    (manifest_path,),
                )
        removed_from_history = True
    else:
        # Partial failure: keep only failed items in manifest & update remaining count in history
        mpath.write_text(
            json.dumps({"created_at": data.get("created_at", time.time()), "items": remaining_items}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        with db.write() as conn:
            if history_id is not None:
                conn.execute(
                    "UPDATE export_history SET item_count=? WHERE id=?",
                    (len(remaining_items), int(history_id)),
                )
            else:
                conn.execute(
                    "UPDATE export_history SET item_count=? WHERE mode='quarantine' AND manifest_path=?",
                    (len(remaining_items), manifest_path),
                )

    return {
        "restored": restored,
        "restored_videos": restored_videos,
        "db_restored": db_restored,
        "failed": failed,
        "removed_from_history": removed_from_history,
        "dir_removed": dir_removed,
        "already_empty": restored == 0 and restored_videos == 0 and failed == 0,
    }
