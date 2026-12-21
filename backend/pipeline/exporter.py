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
    write_tag_txt: bool = True,
    write_eagle_json: bool = True,
    separate_nsfw: bool = True,
    only_primary_dup: bool = True,
) -> dict[str, Any]:
    """
    Export curated images into strictly separated SFW and NSFW archive trees,
    fixing NTQQ broken extensions automatically and optionally emitting tag sidecars.
    """
    sfw_root = Path(sfw_dir).resolve()
    sfw_root.mkdir(parents=True, exist_ok=True)
    nsfw_root = Path(nsfw_dir).resolve() if nsfw_dir.strip() else (sfw_root / "Archive_NSFW")
    if separate_nsfw:
        nsfw_root.mkdir(parents=True, exist_ok=True)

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

    exported_sfw = 0
    exported_nsfw = 0
    missing_src = 0
    total_bytes = 0
    manifest_records: list[dict[str, Any]] = []

    for r in rows:
        src = Path(r["path"])
        if not src.exists():
            missing_src += 1
            continue

        img_id = int(r["id"])
        rating = r["nsfw_rating"] or "general"
        is_nsfw = rating in ("questionable", "explicit")
        real_ext = r["real_ext"] or src.suffix or ".jpg"
        if not real_ext.startswith("."):
            real_ext = "." + real_ext
        stem = src.stem
        out_name = f"{stem}{real_ext}"

        img_tags = tags_by_img.get(img_id, [])
        month_seg = _safe_folder_name(r["rel_month"] or "unknown_date")

        if separate_nsfw and is_nsfw:
            medium_seg = _safe_folder_name(r["nsfw_medium"] or "mixed")
            rating_seg = _safe_folder_name(rating)
            # Group by character tag if detected, else month
            char_tag = next((t["zh_name"] for t in img_tags if t["namespace"] == "char"), None)
            leaf_seg = _safe_folder_name(char_tag) if char_tag else month_seg
            dest = _unique_dest(nsfw_root / medium_seg / rating_seg / leaf_seg / out_name)
            exported_nsfw += 1
        else:
            cat_seg = _safe_folder_name(r["primary_category"] or "uncategorized")
            dest = _unique_dest(sfw_root / "Archive_SFW" / cat_seg / month_seg / out_name)
            exported_sfw += 1

        actual_mode = _transfer_file(src, dest, mode=transfer_mode)
        total_bytes += int(r["file_size"])

        tag_list_zh = [t["zh_name"] or t["name"] for t in img_tags]
        tag_list_en = [t["name"] for t in img_tags]

        if write_tag_txt and tag_list_zh:
            dest.with_suffix(".txt").write_text(", ".join(tag_list_zh), encoding="utf-8")

        manifest_records.append(
            {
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
        )

    ts_label = time.strftime("%Y%m%d_%H%M%S")
    manifest_path = sfw_root / f"export_manifest_{ts_label}.json"
    manifest_path.write_text(
        json.dumps(
            {
                "exported_at": time.time(),
                "sfw_count": exported_sfw,
                "nsfw_count": exported_nsfw,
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
        eagle_path = sfw_root / f"eagle_tags_import_{ts_label}.json"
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
                str(sfw_root),
                exported_sfw + exported_nsfw,
                total_bytes,
                str(manifest_path),
                time.time(),
            ),
        )

    return {
        "exported_sfw": exported_sfw,
        "exported_nsfw": exported_nsfw,
        "missing_src": missing_src,
        "total_bytes": total_bytes,
        "manifest_path": str(manifest_path),
    }


def quarantine_trash_images(
    db: Database,
    *,
    quarantine_dir: str,
    dry_run: bool = False,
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
            "SELECT id, path, file_size FROM images WHERE user_status='trash' ORDER BY id ASC"
        ).fetchall()

    if dry_run:
        existing_cnt = sum(1 for r in rows if Path(r["path"]).exists())
        total_b = sum(int(r["file_size"]) for r in rows if Path(r["path"]).exists())
        return {
            "dry_run": True,
            "would_move": existing_cnt,
            "reclaimable_bytes": total_b,
            "target_dir": str(batch_dir),
        }

    batch_dir.mkdir(parents=True, exist_ok=True)
    moved_records: list[dict[str, Any]] = []
    moved_ids: list[int] = []
    total_bytes = 0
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
            moved_records.append({"id": int(r["id"]), "src": str(src), "dest": str(dest)})
            moved_ids.append(int(r["id"]))
            total_bytes += int(r["file_size"])
        except Exception:
            errors += 1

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
        "reclaimed_bytes": total_bytes,
        "errors": errors,
        "manifest_path": str(manifest_path),
    }


def undo_quarantine_batch(manifest_path: str) -> dict[str, Any]:
    """Restore every file moved in a quarantine batch back to its original path."""
    mpath = Path(manifest_path)
    if not mpath.exists():
        raise FileNotFoundError("找不到撤销清单文件")
    data = json.loads(mpath.read_text(encoding="utf-8"))
    restored = 0
    failed = 0
    for item in data.get("items", []):
        src = Path(item["src"])
        dest = Path(item["dest"])
        if not dest.exists():
            continue
        try:
            src.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(dest), str(src))
            restored += 1
        except Exception:
            failed += 1
    return {"restored": restored, "failed": failed}
