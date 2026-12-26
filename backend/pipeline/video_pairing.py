"""
Image <-> Paired Video Associator (Zero-Decode, Instant Disk Index):
  - Pairs image thumbnails/covers/Live-Photo stills with their corresponding video files
    across:
      1. New NTQQ `nt_data/Video/YYYY-MM/Thumb/<hash>.jpg` <-> `Ori/<hash>.mp4`
      2. Legacy PC QQ `Tencent Files/<qq>/Video/<md5>.jpg` <-> `<md5>.mp4`
      3. Apple Live Photos (`IMG_1234.HEIC/.JPG` <-> `IMG_1234.MOV`)
      4. Any mixed video + cover/image folder sharing filename stems.
  - Tags paired images with `attr:has_paired_video` ("关联原视频") and orphan covers inside
    QQ/Video folders (where no video exists) with `attr:video_cover_orphan` ("仅视频封面(无原片)").
"""

from __future__ import annotations

import os
import re
import time
from pathlib import Path
from typing import Any

from backend.storage.database import Database

VIDEO_EXTENSIONS: frozenset[str] = frozenset(
    {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v", ".flv", ".ts", ".wmv", ".3gp"}
)

VIDEO_MIME_MAP: dict[str, str] = {
    ".mp4": "video/mp4",
    ".m4v": "video/mp4",
    ".mov": "video/quicktime",
    ".webm": "video/webm",
    ".mkv": "video/x-matroska",
    ".avi": "video/x-msvideo",
    ".flv": "video/x-flv",
    ".ts": "video/mp2t",
    ".wmv": "video/x-ms-wmv",
    ".3gp": "video/3gpp",
}

_MEDIA_EXTS_RE = re.compile(
    r"\.(jpg|jpeg|png|gif|webp|bmp|tif|tiff|avif|heic|mp4|mov|mkv|webm|avi|m4v|flv|ts|wmv|3gp)$",
    re.IGNORECASE,
)
_VIDEO_DIR_NAMES = {"video", "videos", "shortvideo", "short_video"}


def normalize_media_pair_stem(filename: str) -> str:
    """
    Normalize image/video filenames to a canonical pairing stem so NTQQ/Legacy QQ covers
    like `<md5>_0.jpg`, `<md5>.jpg.t`, `<md5>_thumb.jpg`, `<md5>_720.jpg` match `<md5>.mp4`,
    and `IMG_1234.HEIC` matches `IMG_1234.MOV`.
    """
    name = filename.strip().lower()
    for _ in range(4):
        prev = name
        name = re.sub(r"\.(t|thumb)$", "", name)
        name = _MEDIA_EXTS_RE.sub("", name)
        name = re.sub(r"_(0|198|360|720|1080|thumb|cover|hd|fp|ori)$", "", name)
        if name == prev:
            break
    return name


def is_in_video_directory(path: Path) -> bool:
    """Return True if any ancestor folder of `path` is a QQ/system Video folder."""
    for p in path.parts[:-1]:
        if p.lower() in _VIDEO_DIR_NAMES:
            return True
    return False


def _find_video_root_dir(path: Path) -> str:
    """Return the lowercased path of the nearest `Video` ancestor directory, or ''."""
    for anc in path.parents:
        if anc.name.lower() in _VIDEO_DIR_NAMES:
            return str(anc).lower()
    return ""


def _scan_dir_videos_shallow(
    dir_path: Path,
    by_dir: dict[tuple[str, str], tuple[str, int]],
    by_parent: dict[tuple[str, str], tuple[str, int]],
    by_vroot: dict[tuple[str, str], tuple[str, int]],
    scanned_dirs: set[str],
) -> int:
    """Scan a single directory (non-recursive) for video files and register them into lookup maps."""
    key_dir = str(dir_path).lower()
    if key_dir in scanned_dirs:
        return 0
    scanned_dirs.add(key_dir)
    if not dir_path.is_dir():
        return 0

    found = 0
    parent_key = str(dir_path.parent).lower()
    vroot_key = _find_video_root_dir(dir_path / "dummy")
    try:
        with os.scandir(dir_path) as it:
            for entry in it:
                try:
                    if not entry.is_file(follow_symlinks=False):
                        continue
                    ext = os.path.splitext(entry.name)[1].lower()
                    if ext not in VIDEO_EXTENSIONS:
                        continue
                    st = entry.stat(follow_symlinks=False)
                    sz = int(st.st_size)
                    if sz <= 0:
                        continue
                    stem = normalize_media_pair_stem(entry.name)
                    if not stem:
                        continue
                    vpath = entry.path
                    found += 1

                    k1 = (key_dir, stem)
                    if k1 not in by_dir or sz > by_dir[k1][1]:
                        by_dir[k1] = (vpath, sz)

                    k2 = (parent_key, stem)
                    if k2 not in by_parent or sz > by_parent[k2][1]:
                        by_parent[k2] = (vpath, sz)

                    if vroot_key and len(stem) >= 12:
                        k3 = (vroot_key, stem)
                        if k3 not in by_vroot or sz > by_vroot[k3][1]:
                            by_vroot[k3] = (vpath, sz)
                except OSError:
                    continue
    except OSError:
        pass
    return found


def _scan_tree_videos_bounded(
    root_dir: Path,
    by_dir: dict[tuple[str, str], tuple[str, int]],
    by_parent: dict[tuple[str, str], tuple[str, int]],
    by_vroot: dict[tuple[str, str], tuple[str, int]],
    scanned_dirs: set[str],
    max_depth: int = 4,
) -> int:
    """Recursively index videos under a scan root up to `max_depth`."""
    if not root_dir.is_dir():
        return 0
    total = 0

    def _walk(cur: Path, depth: int) -> None:
        nonlocal total
        total += _scan_dir_videos_shallow(cur, by_dir, by_parent, by_vroot, scanned_dirs)
        if depth >= max_depth:
            return
        try:
            with os.scandir(cur) as it:
                for entry in it:
                    try:
                        if entry.is_dir(follow_symlinks=False):
                            _walk(Path(entry.path), depth + 1)
                    except OSError:
                        continue
        except OSError:
            pass

    _walk(root_dir, 0)
    return total


def pair_images_with_videos(
    db: Database,
    *,
    extra_roots: list[str] | None = None,
) -> dict[str, Any]:
    """
    Match images in the database with sibling/corresponding video files on disk,
    update `paired_video_path` / `paired_video_size`, and sync `attr:has_paired_video`
    and `attr:video_cover_orphan` tags for instant Gallery filtering & sorting.
    """
    t0 = time.time()
    with db.read() as conn:
        rows = conn.execute(
            """
            SELECT id, path, filename, paired_video_path, paired_video_size
            FROM images
            WHERE corrupted = 0
            """
        ).fetchall()
        root_rows = conn.execute("SELECT path FROM scan_roots").fetchall()

    if not rows:
        return {
            "paired_count": 0,
            "paired_total_bytes": 0,
            "orphan_cover_count": 0,
            "scanned_video_files": 0,
            "elapsed_sec": 0.0,
            "message": "当前图库暂无图片可配对",
        }

    # Build zero-decode disk index of candidate video files
    by_dir: dict[tuple[str, str], tuple[str, int]] = {}
    by_parent: dict[tuple[str, str], tuple[str, int]] = {}
    by_vroot: dict[tuple[str, str], tuple[str, int]] = {}
    scanned_dirs: set[str] = set()
    scanned_videos = 0

    # Collect unique directories to inspect from image locations
    candidate_dirs: set[Path] = set()
    for r in rows:
        p = Path(r["path"])
        parent = p.parent
        candidate_dirs.add(parent)
        p_low = parent.name.lower()
        # NTQQ layout: Video/YYYY-MM/Thumb/<hash>.jpg <-> Video/YYYY-MM/Ori/<hash>.mp4 (or Video/YYYY-MM/<hash>.mp4)
        if p_low in ("thumb", "thumbs", "cover", "covers"):
            grand = parent.parent
            candidate_dirs.add(grand)
            candidate_dirs.add(grand / "Ori")
            candidate_dirs.add(grand / "ori")
            candidate_dirs.add(grand / "Video")
        elif p_low in ("ori",):
            candidate_dirs.add(parent.parent)

    for d in candidate_dirs:
        scanned_videos += _scan_dir_videos_shallow(d, by_dir, by_parent, by_vroot, scanned_dirs)

    # Also scan known scan_roots / extra_roots if they are Video directories (catches cross-subfolder NTQQ Video)
    all_roots: list[str] = list(extra_roots or []) + [str(rr["path"]) for rr in root_rows if rr["path"]]
    for rd in all_roots:
        rp = Path(rd)
        if rp.is_dir() and (rp.name.lower() in _VIDEO_DIR_NAMES or is_in_video_directory(rp / "dummy")):
            scanned_videos += _scan_tree_videos_bounded(rp, by_dir, by_parent, by_vroot, scanned_dirs, max_depth=3)

    # Match every image against the video index
    tmap = db.ensure_tags(
        [
            ("attr:has_paired_video", "关联原视频", "attr"),
            ("attr:video_cover_orphan", "仅视频封面(无原片)", "attr"),
        ]
    )
    tid_paired = tmap.get("attr:has_paired_video")
    tid_orphan = tmap.get("attr:video_cover_orphan")

    db_updates: list[tuple[str, int, int]] = []
    add_tags: list[tuple[int, int, float, str]] = []
    remove_paired_ids: list[int] = []
    remove_orphan_ids: list[int] = []

    paired_count = 0
    paired_bytes = 0
    orphan_count = 0

    for r in rows:
        iid = int(r["id"])
        p = Path(r["path"])
        stem = normalize_media_pair_stem(r["filename"] or p.name)
        dir_key = str(p.parent).lower()
        parent_key = str(p.parent.parent).lower()
        vroot_key = _find_video_root_dir(p)

        match: tuple[str, int] | None = None
        if stem:
            # Priority 1: exact same directory (Legacy QQ Video, Apple Live Photo, mixed folder)
            match = by_dir.get((dir_key, stem))
            # Priority 2: sibling Ori / parent directory (NTQQ Video/YYYY-MM/Thumb <-> Ori)
            if match is None and p.parent.name.lower() in ("thumb", "thumbs", "cover", "covers", "ori"):
                match = by_parent.get((parent_key, stem)) or by_dir.get((parent_key, stem))
            # Priority 3: same QQ Video root for long unique hashes (>= 12 chars)
            if match is None and vroot_key and len(stem) >= 12:
                match = by_vroot.get((vroot_key, stem))

        old_vp = str(r["paired_video_path"] or "")
        old_vs = int(r["paired_video_size"] or 0)

        if match is not None:
            vp, vs = match
            paired_count += 1
            paired_bytes += vs
            if vp != old_vp or vs != old_vs:
                db_updates.append((vp, vs, iid))
            if tid_paired is not None:
                add_tags.append((iid, tid_paired, 1.0, "video_pair"))
            remove_orphan_ids.append(iid)
        else:
            if old_vp != "" or old_vs != 0:
                db_updates.append(("", 0, iid))
            remove_paired_ids.append(iid)
            if is_in_video_directory(p):
                orphan_count += 1
                if tid_orphan is not None:
                    add_tags.append((iid, tid_orphan, 1.0, "video_pair"))
            else:
                remove_orphan_ids.append(iid)

    with db.write() as conn:
        if db_updates:
            conn.executemany(
                "UPDATE images SET paired_video_path = ?, paired_video_size = ? WHERE id = ?",
                db_updates,
            )
        if tid_paired is not None and remove_paired_ids:
            for i in range(0, len(remove_paired_ids), 500):
                ch = remove_paired_ids[i : i + 500]
                ph = ",".join("?" * len(ch))
                conn.execute(f"DELETE FROM image_tags WHERE tag_id = ? AND image_id IN ({ph})", [tid_paired, *ch])
        if tid_orphan is not None and remove_orphan_ids:
            for i in range(0, len(remove_orphan_ids), 500):
                ch = remove_orphan_ids[i : i + 500]
                ph = ",".join("?" * len(ch))
                conn.execute(f"DELETE FROM image_tags WHERE tag_id = ? AND image_id IN ({ph})", [tid_orphan, *ch])

    if add_tags:
        db.upsert_image_tags(add_tags)

    elapsed = round(time.time() - t0, 2)
    mb = paired_bytes / (1024.0 * 1024.0)
    size_str = f"{paired_bytes / (1024.0 ** 3):.2f} GB" if paired_bytes >= 1024 ** 3 else f"{mb:.1f} MB"
    msg = (
        f"视频配对完成 ({elapsed}s)：发现 {scanned_videos:,} 个视频文件，成功关联 {paired_count:,} 张图（配对原视频共 {size_str}）"
        + (f"，识别出 {orphan_count:,} 张仅封面无原片缓存" if orphan_count > 0 else "")
    )
    return {
        "paired_count": paired_count,
        "paired_total_bytes": paired_bytes,
        "orphan_cover_count": orphan_count,
        "scanned_video_files": scanned_videos,
        "elapsed_sec": elapsed,
        "message": msg,
    }
