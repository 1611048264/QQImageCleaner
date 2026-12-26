"""
New QQ (NTQQ) & Legacy QQ (Image/Group2, Group, C2C) directory auto-detection,
magic-byte sniffing, Ori/Thumb & Legacy .t pairing, and remote folder browsing.
"""

from __future__ import annotations

import os
import re
import string
from pathlib import Path
from typing import Any

MONTH_RE = re.compile(r"^(20\d{2}-\d{2})$")
LEGACY_THUMB_RE = re.compile(r"(\.t|\.thumb|_thumb|_198|_0|_fp)(\.[a-z0-9]{1,5})?$", re.IGNORECASE)
IMAGE_EXTS_RE = re.compile(r"\.(jpg|jpeg|png|gif|webp|bmp|tif|tiff|avif|heic)$", re.IGNORECASE)


def detect_magic_ext(header: bytes) -> str:
    """Detect real image format from file magic bytes (never trust QQ extensions)."""
    if len(header) < 4:
        return ""
    if header[:3] == b"\xff\xd8\xff":
        return ".jpg"
    if header[:8] == b"\x89PNG\r\n\x1a\n":
        return ".png"
    if header[:6] in (b"GIF87a", b"GIF89a"):
        return ".gif"
    if len(header) >= 12 and header[:4] == b"RIFF" and header[8:12] == b"WEBP":
        return ".webp"
    if header[:2] == b"BM":
        return ".bmp"
    if header[:4] in (b"II*\x00", b"MM\x00*"):
        return ".tif"
    if len(header) >= 12 and header[4:8] == b"ftyp":
        brand = header[8:12]
        if brand in (b"avif", b"avis"):
            return ".avif"
        if brand in (b"heic", b"heix", b"hevc", b"mif1"):
            return ".heic"
    return ""


def is_legacy_thumb_filename(filename: str) -> bool:
    """Detect Legacy QQ Group2/Group/C2C cached thumbnails like `<md5>.jpg.t`, `<md5>.t`, `<md5>_thumb.jpg`."""
    low = filename.lower()
    if low.endswith(".t") or low.endswith(".thumb") or "_thumb" in low:
        return True
    if re.search(r"_(198|0|fp)\.[a-z0-9]{2,5}$", low):
        return True
    return False


def parse_ntqq_path_info(file_path: Path) -> tuple[str, str]:
    """
    Extract (rel_month, source_type) from both NTQQ and Legacy QQ (Image/Group2, Group, C2C) paths.

    NTQQ layout:
      .../nt_qq/nt_data/Pic/2025-03/Ori/<hash>.jpg
      .../nt_qq/nt_data/Pic/2025-03/Thumb/<hash>_720.jpg
      .../nt_qq/nt_data/Emoji/...

    Legacy PC QQ layout:
      .../Tencent Files/<qq>/Image/Group2/0A/3F/<md5>.jpg
      .../Tencent Files/<qq>/Image/Group2/0A/3F/<md5>.jpg.t   (legacy thumb)
      .../Tencent Files/<qq>/Image/Group/<md5>.jpg
      .../Tencent Files/<qq>/Image/C2C/<md5>.jpg              (private chat - high value!)
    """
    parts = [p for p in file_path.parts[:-1]]
    parts_lower = [p.lower() for p in parts]

    rel_month = ""
    for p in reversed(parts):
        m = MONTH_RE.match(p)
        if m:
            rel_month = m.group(1)
            break

    source_type = "other"
    if "video" in parts_lower or "videos" in parts_lower or "shortvideo" in parts_lower:
        source_type = "video_cover"
    elif "ori" in parts_lower:
        source_type = "ori"
    elif "thumb" in parts_lower:
        source_type = "thumb"
    elif "emoji" in parts_lower or "marketface" in parts_lower:
        source_type = "emoji"
    elif "group2" in parts_lower:
        source_type = "legacy_thumb" if is_legacy_thumb_filename(file_path.name) else "legacy_group2"
    elif "group" in parts_lower:
        source_type = "legacy_thumb" if is_legacy_thumb_filename(file_path.name) else "legacy_group"
    elif "c2c" in parts_lower:
        source_type = "legacy_thumb" if is_legacy_thumb_filename(file_path.name) else "legacy_c2c"
    elif is_legacy_thumb_filename(file_path.name):
        source_type = "legacy_thumb"

    return rel_month, source_type


def normalize_ntqq_stem(filename: str) -> str:
    """
    Normalize both NTQQ Ori/Thumb filenames and Legacy QQ Group2 `<md5>.jpg.t` / `<md5>.jpg`
    filenames to a canonical hash stem for accurate Ori-vs-Thumb deduplication pairing.
    """
    name = filename.strip().lower()
    # Repeatedly strip .t / .thumb and known image extensions (handles `abc.jpg.t` -> `abc`)
    for _ in range(3):
        prev = name
        name = re.sub(r"\.(t|thumb)$", "", name)
        name = IMAGE_EXTS_RE.sub("", name)
        name = re.sub(r"_(0|198|360|720|1080|thumb|hd|fp)$", "", name)
        if name == prev:
            break
    return name


def _discover_tencent_files_bases() -> list[Path]:
    """Find `Tencent Files` bases including custom paths like `D:\\QQ_Files\\Tencent Files`."""
    bases: list[Path] = []
    seen: set[str] = set()

    def add_base(p: Path) -> None:
        if not p.exists() or not p.is_dir():
            return
        key = str(p.resolve()).lower()
        if key not in seen:
            seen.add(key)
            bases.append(p.resolve())

    user_profile = Path(os.environ.get("USERPROFILE", "C:/Users/Administrator"))
    add_base(user_profile / "Documents" / "Tencent Files")
    add_base(user_profile / "My Documents" / "Tencent Files")

    # Scan all mounted drives up to 2 levels for QQ / Tencent directories
    for letter in string.ascii_uppercase:
        drive = Path(f"{letter}:\\")
        if not drive.exists():
            continue
        add_base(drive / "Tencent Files")
        add_base(drive / "ProgramData" / "Tencent Files")
        add_base(drive / "Users" / "Public" / "Documents" / "Tencent Files")
        try:
            for top in drive.iterdir():
                if not top.is_dir():
                    continue
                low = top.name.lower()
                if "tencent" in low or "qq" in low:
                    if low == "tencent files":
                        add_base(top)
                    add_base(top / "Tencent Files")
                    # Also handle one more nested folder if named like D:\Data\QQ_Files\Tencent Files
                    try:
                        for sub in top.iterdir():
                            if sub.is_dir() and "tencent" in sub.name.lower():
                                add_base(sub)
                    except PermissionError:
                        pass
        except PermissionError:
            continue

    return bases


def auto_detect_ntqq_dirs() -> list[dict[str, Any]]:
    """Auto-discover both NTQQ (`nt_data/Pic`) and Legacy QQ (`Image/Group2`, `Group`, `C2C`) folders."""
    found: list[dict[str, Any]] = []
    seen: set[str] = set()

    def register(path: Path, label: str, dtype: str, qq_num: str, months: list[str] | None = None) -> None:
        if not path.exists() or not path.is_dir():
            return
        key = str(path.resolve()).lower()
        if key in seen:
            return
        seen.add(key)
        found.append(
            {
                "path": str(path.resolve()),
                "label": label,
                "type": dtype,
                "qq_id": qq_num,
                "months": months or [],
            }
        )

    for base in _discover_tencent_files_bases():
        try:
            for qq_dir in base.iterdir():
                if not qq_dir.is_dir():
                    continue
                qq_num = qq_dir.name
                # Skip non-account utility folders inside Tencent Files
                if qq_num.lower() in ("all users", "default", "common"):
                    continue

                # 1. NTQQ Pic & Emoji
                ntqq_pic = qq_dir / "nt_qq" / "nt_data" / "Pic"
                if ntqq_pic.exists() and ntqq_pic.is_dir():
                    month_dirs = [d.name for d in ntqq_pic.iterdir() if d.is_dir() and MONTH_RE.match(d.name)]
                    register(
                        ntqq_pic,
                        f"新版 NTQQ ({qq_num}) · Pic ({len(month_dirs)} 个月)",
                        "ntqq_pic",
                        qq_num,
                        sorted(month_dirs, reverse=True)[:12],
                    )
                register(
                    qq_dir / "nt_qq" / "nt_data" / "Emoji",
                    f"新版 NTQQ ({qq_num}) · Emoji 表情",
                    "ntqq_emoji",
                    qq_num,
                )
                ntqq_video = qq_dir / "nt_qq" / "nt_data" / "Video"
                if ntqq_video.exists() and ntqq_video.is_dir():
                    v_months = [d.name for d in ntqq_video.iterdir() if d.is_dir() and MONTH_RE.match(d.name)]
                    register(
                        ntqq_video,
                        f"新版 NTQQ ({qq_num}) · Video 视频目录 ({len(v_months)} 个月 · 封面自动配对原视频)",
                        "ntqq_video",
                        qq_num,
                        sorted(v_months, reverse=True)[:12],
                    )

                # 2. Legacy QQ Image & Video subdirectories (Group2, C2C, Group, Video)
                legacy_img = qq_dir / "Image"
                if legacy_img.exists() and legacy_img.is_dir():
                    g2 = legacy_img / "Group2"
                    c2c = legacy_img / "C2C"
                    grp = legacy_img / "Group"
                    register(g2, f"旧版 QQ ({qq_num}) · Image\\Group2 (海量群图主力)", "legacy_group2", qq_num)
                    register(c2c, f"旧版 QQ ({qq_num}) · Image\\C2C (私聊图·高价值)", "legacy_c2c", qq_num)
                    register(grp, f"旧版 QQ ({qq_num}) · Image\\Group (早期群图)", "legacy_group", qq_num)
                    if not (g2.exists() or c2c.exists() or grp.exists()):
                        register(legacy_img, f"旧版 QQ ({qq_num}) · Image", "legacy_qq", qq_num)
                legacy_vid = qq_dir / "Video"
                if legacy_vid.exists() and legacy_vid.is_dir():
                    register(
                        legacy_vid,
                        f"旧版 QQ ({qq_num}) · Video 视频目录 (封面自动配对原视频)",
                        "legacy_video",
                        qq_num,
                    )
        except PermissionError:
            continue

    return found


def browse_remote_dirs(path: str | None = None) -> dict[str, Any]:
    """Safe remote filesystem directory browser so users can pick NTQQ/Group2/export folders via Web UI."""
    if not path or not path.strip():
        drives = []
        for letter in string.ascii_uppercase:
            d = Path(f"{letter}:\\")
            if d.exists():
                drives.append({"name": f"{letter}:\\", "path": f"{letter}:\\", "is_dir": True})
        return {"current": "", "parent": "", "entries": drives}

    target = Path(path).resolve()
    if not target.exists() or not target.is_dir():
        return {"current": str(target), "parent": str(target.parent), "entries": [], "error": "目录不存在"}

    entries = []
    try:
        for child in sorted(target.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower())):
            if child.is_dir():
                entries.append({"name": child.name, "path": str(child), "is_dir": True})
            if len(entries) >= 300:
                break
    except PermissionError:
        return {"current": str(target), "parent": str(target.parent), "entries": [], "error": "无权访问该目录"}

    parent = str(target.parent) if target.parent != target else ""
    return {"current": str(target), "parent": parent, "entries": entries}
