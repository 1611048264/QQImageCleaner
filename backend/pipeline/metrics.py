"""Fast image decoding, WebP thumbnail generation, dHash, and Information Density / Waste metrics."""

from __future__ import annotations

import io
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import blake3
import cv2
import numpy as np
from PIL import Image, ImageOps

from backend.pipeline.embedded_inspector import detect_embedded_special, has_ai_metadata_fast
from backend.pipeline.ntqq import detect_magic_ext, parse_ntqq_path_info

# Allow ultra-high-resolution panoramas, long screenshots & 10K+ illustrations without DecompressionBombError
Image.MAX_IMAGE_PIXELS = None


@dataclass
class ImageAnalysisResult:
    path: str
    filename: str
    rel_month: str
    source_type: str
    file_size: int
    mtime: float
    real_ext: str = ""
    width: int = 0
    height: int = 0
    aspect_ratio: float = 1.0
    is_animated: int = 0
    frame_count: int = 1
    has_exif: int = 0
    has_ai_meta: int = 0
    blake3_hash: str = ""
    phash: int | None = None
    corrupted: int = 0
    entropy: float = 0.0
    sharpness: float = 0.0
    edge_density: float = 0.0
    bloat_ratio: float = 1.0
    info_score: float = 0.0
    waste_score: float = 0.0
    aesthetic_score: float = 50.0
    primary_category: str = "uncategorized"
    thumb_bytes: bytes | None = None
    rule_tags: list[tuple[str, str, str, float]] = field(default_factory=list)


# Only formats that actually represent multi-frame animation (MPO/TIFF/ICO are static multi-image containers!)
_ANIMATED_FORMATS = {"GIF", "WEBP", "PNG", "APNG", "AVIF"}


def is_truly_animated_image(img: Image.Image) -> tuple[bool, int]:
    """Return (is_animated, frame_count) while ignoring static multi-picture containers like camera MPO JPEGs / TIFFs."""
    fmt = (getattr(img, "format", None) or "").upper()
    if fmt not in _ANIMATED_FORMATS:
        return False, 1
    n_frames = int(getattr(img, "n_frames", 1) or 1)
    is_anim = bool(getattr(img, "is_animated", False) or n_frames > 1)
    return is_anim, (n_frames if is_anim else 1)


def compute_dhash64(gray_img: np.ndarray) -> int:
    """Compute signed 64-bit dHash (for SQLite INTEGER compatibility)."""
    resized = cv2.resize(gray_img, (9, 8), interpolation=cv2.INTER_AREA)
    diff = resized[:, 1:] > resized[:, :-1]
    bits = 0
    for b in diff.flatten():
        bits = (bits << 1) | int(b)
    # Convert unsigned 64-bit to signed int64 for SQLite
    if bits >= (1 << 63):
        bits -= 1 << 64
    return bits


def hamming_distance64(a: int, b: int) -> int:
    ua = a & 0xFFFFFFFFFFFFFFFF
    ub = b & 0xFFFFFFFFFFFFFFFF
    return (ua ^ ub).bit_count()


def _detect_ai_metadata(img: Image.Image) -> bool:
    return has_ai_metadata_fast(img)


def _detect_camera_exif(img: Image.Image) -> tuple[bool, str]:
    """Return (has_camera_exif, exif_month_YYYY_MM)."""
    has_exif = False
    exif_month = ""
    try:
        exif = img.getexif()
        if not exif:
            return False, ""
        # Standard EXIF tags: 271 Make, 272 Model, 36867 DateTimeOriginal, 306 DateTime, 33434 ExposureTime, 34853 GPS
        for tag_id in (271, 272, 36867, 33434, 34853):
            if tag_id in exif and exif[tag_id]:
                has_exif = True
        for dt_tag in (36867, 306):
            raw_dt = exif.get(dt_tag)
            if raw_dt and len(str(raw_dt)) >= 7:
                s = str(raw_dt).strip().replace(":", "-")
                if len(s) >= 7 and s[0:4].isdigit() and s[4] == "-" and s[5:7].isdigit():
                    exif_month = s[:7]
                    break
    except Exception:
        pass
    return has_exif, exif_month


def analyze_image_file(
    file_path: Path,
    *,
    tiny_dim: int = 128,
    tiny_size: int = 8192,
    thumb_max_side: int = 256,
    thumb_quality: int = 78,
) -> ImageAnalysisResult:
    """
    Safely read, hash, decode, score information density / waste / preliminary aesthetics,
    and build a 256px WebP thumbnail — 100% compatible with Windows Chinese/long paths.
    """
    stat = file_path.stat()
    file_size = int(stat.st_size)
    mtime = float(stat.st_mtime)
    rel_month, source_type = parse_ntqq_path_info(file_path)

    res = ImageAnalysisResult(
        path=str(file_path),
        filename=file_path.name,
        rel_month=rel_month,
        source_type=source_type,
        file_size=file_size,
        mtime=mtime,
    )

    if file_size <= 0:
        res.corrupted = 1
        res.primary_category = "junk_tiny"
        return res

    try:
        raw_bytes = file_path.read_bytes()
    except Exception:
        res.corrupted = 1
        return res

    res.blake3_hash = blake3.blake3(raw_bytes).hexdigest()
    magic_ext = detect_magic_ext(raw_bytes[:32])
    res.real_ext = magic_ext or file_path.suffix.lower() or ".bin"
    embedded_special = detect_embedded_special(raw_bytes)
    is_16bit_hdr = False

    work_side = max(512, int(thumb_max_side))
    arr: np.ndarray | None = None
    thumb_bytes = b""
    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            res.width, res.height = img.size
            if res.width <= 0 or res.height <= 0:
                res.corrupted = 1
                return res

            res.aspect_ratio = round(res.width / max(res.height, 1), 3)
            is_anim_bool, true_frames = is_truly_animated_image(img)
            res.frame_count = true_frames
            res.is_animated = 1 if is_anim_bool else 0
            has_exif_bool, exif_month = _detect_camera_exif(img)
            res.has_exif = 1 if has_exif_bool else 0
            res.has_ai_meta = 1 if _detect_ai_metadata(img) else 0
            is_16bit_hdr = str(img.mode) in {"I", "I;16", "I;16B", "I;16L", "I;16N", "F"}
            # For Legacy Group2/Group/C2C (hex shard dirs without YYYY-MM), recover month from EXIF or mtime!
            if not res.rel_month:
                if exif_month:
                    res.rel_month = exif_month
                elif mtime > 946684800:  # >= year 2000
                    res.rel_month = time.strftime("%Y-%m", time.localtime(mtime))

            # Normalize orientation on first frame and convert to RGB.
            # Use libjpeg DCT downscale draft() on multi-megapixel static JPEGs to avoid decoding 80MB+ buffers!
            img.seek(0)
            if not is_anim_bool and max(res.width, res.height) >= work_side * 2:
                try:
                    img.draft("RGB", (work_side * 2, work_side * 2))
                except Exception:
                    pass

            transposed: Image.Image | None = None
            rgb: Image.Image | None = None
            thumb_im: Image.Image | None = None
            work_im: Image.Image | None = None
            try:
                transposed = ImageOps.exif_transpose(img)
                rgb = transposed.convert("RGB")
                # Downscale ONCE in-place to work_side (<=512px) instead of duplicating full-res RGB twice!
                if max(rgb.size) > work_side:
                    rgb.thumbnail((work_side, work_side), Image.Resampling.LANCZOS)

                # Derive 256px WebP thumbnail from the already-downscaled canvas (tiny memory footprint)
                thumb_im = rgb.copy()
                if max(thumb_im.size) > thumb_max_side:
                    thumb_im.thumbnail((thumb_max_side, thumb_max_side), Image.Resampling.LANCZOS)
                buf = io.BytesIO()
                thumb_im.save(buf, format="WEBP", quality=thumb_quality, method=4)
                thumb_bytes = buf.getvalue()
                res.thumb_bytes = thumb_bytes

                # Visual metrics canvas (max 512px)
                if max(rgb.size) > 512:
                    work_im = rgb.copy()
                    work_im.thumbnail((512, 512), Image.Resampling.BILINEAR)
                    arr = np.asarray(work_im, dtype=np.uint8).copy()
                else:
                    arr = np.asarray(rgb, dtype=np.uint8).copy()
            finally:
                for obj in (work_im, thumb_im, rgb):
                    if obj is not None:
                        try:
                            obj.close()
                        except Exception:
                            pass
                if transposed is not None and transposed is not img:
                    try:
                        transposed.close()
                    except Exception:
                        pass

    except Exception:
        res.corrupted = 1
        return res
    finally:
        # Release compressed file bytes immediately before OpenCV metric calculation
        raw_bytes = b""

    if arr is None:
        res.corrupted = 1
        return res

    # ---- Visual Information Density, Sharpness, Edge Complexity & Bloat ----
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    hsv = cv2.cvtColor(arr, cv2.COLOR_RGB2HSV)

    res.phash = compute_dhash64(gray)

    # 1. Shannon Entropy (luminance + hue/saturation combined, range 0..8)
    hist_l = cv2.calcHist([gray], [0], None, [64], [0, 256]).ravel()
    prob_l = hist_l / max(hist_l.sum(), 1.0)
    prob_l = prob_l[prob_l > 0]
    ent_l = float(-np.sum(prob_l * np.log2(prob_l)))  # max 6.0 for 64 bins -> scale to 8
    ent_scaled = min(8.0, ent_l * (8.0 / 6.0))

    # Colorfulness / saturation richness
    sat_mean = float(hsv[:, :, 1].mean()) / 255.0
    sat_std = float(hsv[:, :, 1].std()) / 255.0
    res.entropy = round(ent_scaled, 3)

    # 2. Sharpness (Laplacian variance on normalized 512px canvas)
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    # Log-scale mapping: 20 -> ~25, 150 -> ~55, 600 -> ~78, 2000+ -> ~95+
    sharp_score = min(100.0, max(0.0, (math.log1p(lap_var) / math.log1p(2500.0)) * 100.0))
    res.sharpness = round(sharp_score, 2)

    # 3. Edge / structural density (Canny edges + non-flat block ratio)
    edges = cv2.Canny(gray, 60, 150)
    edge_ratio = float(np.count_nonzero(edges)) / max(edges.size, 1)
    # 0.01 -> ~12, 0.08 -> ~55, 0.20+ -> ~100
    edge_score = min(100.0, (math.sqrt(edge_ratio) / math.sqrt(0.22)) * 100.0)
    res.edge_density = round(edge_score, 2)

    # 4. Flat-area penalty (detects giant mostly-white/black screenshots or empty frames)
    small_gray = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA)
    gx = np.abs(np.diff(small_gray.astype(np.int16), axis=1))
    gy = np.abs(np.diff(small_gray.astype(np.int16), axis=0))
    active_ratio = float(np.mean(gx > 6) * 0.5 + np.mean(gy > 6) * 0.5)

    # 5. Bloat Ratio: compare file bytes per pixel vs expected efficient WebP bytes
    # Estimate expected full-res WebP size from 256px WebP size scaled by pixel count^0.70 (and frame factor for animated GIFs)
    thumb_w, thumb_h = max(1, min(res.width, thumb_max_side)), max(1, min(res.height, thumb_max_side))
    scale_area = (res.width * res.height) / max(thumb_w * thumb_h, 1)
    anim_factor = (min(max(res.frame_count, 1), 40) ** 0.65) if res.is_animated else 1.0
    expected_efficient_bytes = max(4096.0, len(thumb_bytes) * (scale_area ** 0.70) * anim_factor)
    bloat = file_size / expected_efficient_bytes
    res.bloat_ratio = round(min(50.0, max(0.1, bloat)), 2)

    # 6. Composite Information Score (0..100)
    ent_norm = (ent_scaled / 8.0) * 100.0
    res_bonus = min(100.0, (math.log1p(res.width * res.height) / math.log1p(1920 * 1080)) * 100.0)
    active_norm = min(100.0, active_ratio * 135.0)

    info_score = (
        0.30 * ent_norm
        + 0.25 * edge_score
        + 0.20 * sharp_score
        + 0.15 * active_norm
        + 0.10 * res_bonus
    )
    # Penalize ultra-low-entropy blank/monochrome images hard
    if ent_scaled < 2.2 or active_ratio < 0.08:
        info_score *= 0.45
    res.info_score = round(min(100.0, max(0.0, info_score)), 2)

    # 7. Storage Waste Score (highlights "big file size + low information density")
    size_mb = file_size / (1024.0 * 1024.0)
    bloat_factor = 1.0 + min(2.5, max(0.0, (res.bloat_ratio - 1.5) * 0.35))
    low_info_factor = max(0.05, (100.0 - res.info_score) / 100.0)
    res.waste_score = round(size_mb * low_info_factor * bloat_factor * 10.0, 3)

    # 8. Preliminary Aesthetic Score (refined later by SigLIP 2 aesthetic head)
    contrast_norm = min(100.0, (float(gray.std()) / 70.0) * 100.0)
    color_norm = min(100.0, (sat_mean * 0.55 + sat_std * 0.9) * 115.0)
    prelim_aes = (
        0.32 * sharp_score
        + 0.25 * res_bonus
        + 0.20 * ent_norm
        + 0.13 * color_norm
        + 0.10 * contrast_norm
    )
    if min(res.width, res.height) < 300:
        prelim_aes *= 0.65
    if res.is_animated:
        prelim_aes *= 0.78
    res.aesthetic_score = round(min(100.0, max(0.0, prelim_aes)), 2)

    # ---- Initial Rule-Based Classification & Rich Quality Tags ----
    min_side = min(res.width, res.height)
    max_side = max(res.width, res.height)
    tags: list[tuple[str, str, str, float]] = []

    if min_side < tiny_dim or file_size < tiny_size:
        res.primary_category = "junk_tiny"
        tags.append(("quality:tiny_junk", "小图碎片", "quality", 1.0))
    elif res.is_animated:
        res.primary_category = "meme"
        tags.append(("attr:animated_gif", "动图GIF", "attr", 1.0))
        tags.append(("cat:meme", "表情包/梗图", "cat", 0.92))
    elif res.has_exif and min_side >= 600:
        res.primary_category = "photo"
        tags.append(("attr:has_exif", "带相机EXIF", "attr", 1.0))
        tags.append(("cat:photo", "实拍照片", "cat", 0.90))
    elif res.has_ai_meta:
        res.primary_category = "anime_art"
    elif res.aspect_ratio < 0.42 or res.aspect_ratio > 2.6:
        res.primary_category = "screenshot_chat"
        tags.append(("attr:tall_screenshot", "长截图/拼接长图", "attr", 0.95))

    # Always tag AI metadata, Motion Photos, and HDR GainMaps independently of category/EXIF
    if res.has_ai_meta:
        tags.append(("attr:ai_generated", "含AI绘图参数", "attr", 1.0))
    if embedded_special == "motion_photo":
        tags.append(("attr:motion_photo", "实况动态照", "attr", 1.0))
    if embedded_special == "hdr_gainmap" or is_16bit_hdr:
        tags.append(("attr:hdr_gainmap", "HDR增益图", "attr", 1.0))

    if max_side >= 3200:
        tags.append(("quality:4k", "超清4K", "quality", 1.0))
    elif max_side >= 1400 and min_side >= 800:
        tags.append(("quality:hd_large", "高清大图", "quality", 1.0))

    if res.sharpness < 24.0 and max_side >= 400:
        tags.append(("quality:blurry", "低清模糊", "quality", 0.9))

    if res.file_size >= 512 * 1024 and (res.bloat_ratio >= 3.0 or res.info_score <= 42.0):
        tags.append(("quality:bloated", "体积虚胖(大而水)", "quality", 0.95))

    if res.info_score >= 68.0:
        tags.append(("quality:high_info", "高信息量", "quality", 0.9))
    elif res.info_score <= 32.0:
        tags.append(("quality:low_info", "低信息量", "quality", 0.9))

    if res.source_type == "ori":
        tags.append(("source:ori", "NTQQ原图", "source", 1.0))
    elif res.source_type == "thumb":
        tags.append(("source:thumb_only", "NTQQ仅缩略图", "source", 1.0))
    elif res.source_type == "legacy_group2":
        tags.append(("source:legacy_group2", "旧版群图Group2", "source", 1.0))
    elif res.source_type == "legacy_group":
        tags.append(("source:legacy_group", "旧版群图Group", "source", 1.0))
    elif res.source_type == "legacy_c2c":
        tags.append(("source:legacy_c2c", "旧版私聊C2C", "source", 1.0))
    elif res.source_type == "legacy_thumb":
        tags.append(("source:legacy_thumb_only", "旧版仅缩略图", "source", 1.0))
    elif res.source_type == "emoji":
        tags.append(("source:ntqq_emoji", "QQ表情目录", "source", 1.0))
        if res.primary_category == "uncategorized":
            res.primary_category = "meme"

    if res.rel_month:
        tags.append((f"month:{res.rel_month}", f"月份:{res.rel_month}", "month", 1.0))

    res.rule_tags = tags
    return res
