"""
On-Demand Embedded Media & Hidden Metadata Inspector:
  1. Android Motion Photo (embedded trailing MP4) exact locator & validator
     - Properly walks JPEG marker segments to find the true primary EOI (FF D9),
       distinguishing real trailing MP4 payloads from empty static XMP flags
       like `GCamera:MotionPhoto="0"` (fixes false-positive compression skips!).
     - Supports XMP Container:Directory (Android Motion Photo v2), GCamera:MicroVideoOffset,
       Samsung `MotionPhoto_Data`, and post-EOI ISO-BMFF `ftyp` box scanning.
  2. HDR Gain Map (Ultra HDR / Apple HDR GainMap / 16-bit HDR) extractor
     - Parses XMP `hdrgm:*` & Apple `aux:hdrgainmap` parameters in both primary and
       MPF secondary JPEG frames, and locates the exact embedded Gain Map JPEG slice.
  3. AI Generation Metadata parser (SD WebUI / Forge / ComfyUI / NovelAI)
     - Reads PNG text chunks (`parameters`, `prompt`, `workflow`, `Comment`, `Description`),
       JPEG/WebP EXIF `UserComment` (tag 37510), JPEG COM comments, and XMP.
     - Splits A1111 `parameters` into Positive Prompt / Negative Prompt / Key-Value specs,
       and summarizes ComfyUI graphs (checkpoints, LoRAs, prompts, node count).
  4. Camera EXIF & ICC color profile summary.
"""

from __future__ import annotations

import io
import json
import re
import struct
from pathlib import Path
from typing import Any

from PIL import Image

from backend.pipeline.ntqq import detect_magic_ext

Image.MAX_IMAGE_PIXELS = None

_MP4_BRANDS = {
    b"mp41",
    b"mp42",
    b"isom",
    b"iso2",
    b"iso5",
    b"iso6",
    b"avc1",
    b"M4V ",
    b"M4A ",
    b"qt  ",
    b"3gp4",
    b"3gp5",
    b"3gp6",
    b"hevc",
    b"mp71",
    b"msnv",
    b"dash",
}

_HDR_MODES = {"I", "I;16", "I;16B", "I;16L", "I;16N", "F"}

_AI_HINTS = (
    "novelai",
    "stable diffusion",
    "comfyui",
    "midjourney",
    "automatic1111",
    "nai diffusion",
    "fooocus",
    "invokeai",
    "draw things",
)


# =====================================================================
# Low-Level JPEG / XMP / MP4 / MPF Byte Parsers
# =====================================================================

def _find_jpeg_end_offset(raw: bytes, start: int = 0) -> int | None:
    """
    Walk a single JPEG stream starting at `start` (pointing at FF D8) and return the
    exact byte offset immediately AFTER its true EOI (FF D9).
    Handles APPn / DQT / DHT / SOF / DRI segment lengths and SOS entropy-coded scans
    (skipping byte-stuffed FF 00 and RST0..RST7 markers) so embedded thumbnails or
    compressed bytes never trick EOI detection.
    """
    n = len(raw)
    if start < 0 or start + 4 > n or raw[start] != 0xFF or raw[start + 1] != 0xD8:
        return None

    pos = start + 2
    while pos + 1 < n:
        if raw[pos] != 0xFF:
            nxt = raw.find(b"\xff", pos)
            if nxt < 0:
                return None
            pos = nxt
        while pos < n and raw[pos] == 0xFF:
            pos += 1
        if pos >= n:
            return None
        marker = raw[pos]
        pos += 1

        if marker == 0x00:
            continue
        if marker == 0xD9:  # EOI
            return pos
        if marker == 0xD8 or (0xD0 <= marker <= 0xD7) or marker == 0x01:
            continue

        if pos + 2 > n:
            return None
        seg_len = (raw[pos] << 8) | raw[pos + 1]
        if seg_len < 2 or pos + seg_len > n:
            return None
        pos += seg_len

        if marker == 0xDA:  # Start of Scan (entropy-coded data until real marker)
            while pos < n:
                ff = raw.find(b"\xff", pos)
                if ff < 0 or ff + 1 >= n:
                    return None
                mpos = ff + 1
                while mpos < n and raw[mpos] == 0xFF:
                    mpos += 1
                if mpos >= n:
                    return None
                m = raw[mpos]
                if m == 0x00 or (0xD0 <= m <= 0xD7):
                    pos = mpos + 1
                    continue
                if m == 0xD9:
                    return mpos + 1
                pos = ff
                break
    return None


def _extract_xmp_blocks(data: bytes) -> list[str]:
    """Extract all UTF-8 `<x:xmpmeta ...>...</x:xmpmeta>` or `<rdf:RDF ...>...</rdf:RDF>` blocks."""
    blocks: list[str] = []
    search_pos = 0
    n = len(data)
    while search_pos < n and len(blocks) < 6:
        s = data.find(b"<x:xmpmeta", search_pos)
        end_tag = b"</x:xmpmeta>"
        if s < 0:
            s = data.find(b"<rdf:RDF", search_pos)
            end_tag = b"</rdf:RDF>"
        if s < 0:
            break
        e = data.find(end_tag, s)
        if e < 0:
            chunk = data[s : min(n, s + 131072)]
            blocks.append(chunk.decode("utf-8", errors="ignore"))
            break
        end_pos = e + len(end_tag)
        blocks.append(data[s:end_pos].decode("utf-8", errors="ignore"))
        search_pos = end_pos
    return blocks


def _xmp_get_attr_or_elem(xmp: str, names: tuple[str, ...]) -> str:
    """Read an XMP attribute `name="val"` or element `<name>val</name>`."""
    for name in names:
        m = re.search(rf'(?:^|[\s<])(?:[\w-]+:)?{re.escape(name)}\s*=\s*"([^"]*)"', xmp)
        if m:
            return m.group(1).strip()
        m2 = re.search(
            rf"<(?:[\w-]+:)?{re.escape(name)}(?:\s[^>]*)?>\s*(.*?)\s*</(?:[\w-]+:)?{re.escape(name)}>",
            xmp,
            flags=re.DOTALL,
        )
        if m2:
            inner = m2.group(1).strip()
            li_vals = re.findall(r"<rdf:li[^>]*>\s*([^<]+?)\s*</rdf:li>", inner)
            if li_vals:
                return ", ".join(v.strip() for v in li_vals)
            cleaned = re.sub(r"<[^>]+>", " ", inner).strip()
            if cleaned:
                return " ".join(cleaned.split())
    return ""


def _parse_xmp_container_video_length(xmp: str) -> int:
    """Parse Android Motion Photo v2 `Container:Directory` video `Item:Length`."""
    for block in re.findall(
        r"<(?:[\w-]+:)?Item\b[^>]*>|<(?:[\w-]+:)?li\b[^>]*>.*?</(?:[\w-]+:)?li>",
        xmp,
        flags=re.DOTALL,
    ):
        low = block.lower()
        if "video/mp4" in low or "video/quicktime" in low or 'semantic="motionphoto"' in low:
            m = re.search(r'(?:[\w-]+:)?Length\s*=\s*"(\d+)"', block)
            if not m:
                m = re.search(r"<(?:[\w-]+:)?Length>(\d+)</(?:[\w-]+:)?Length>", block)
            if m:
                val = int(m.group(1))
                if val >= 1024:
                    return val
    return 0


def _validate_mp4_at(raw: bytes, offset: int) -> tuple[bool, str]:
    """Verify `raw[offset:]` starts with a valid ISO-BMFF `ftyp` box with a video/MP4 brand."""
    n = len(raw)
    if offset < 0 or offset + 16 > n:
        return False, ""
    if raw[offset + 4 : offset + 8] != b"ftyp":
        return False, ""
    box_size = struct.unpack(">I", raw[offset : offset + 4])[0]
    if box_size < 16 or box_size > 256 or offset + box_size > n:
        return False, ""
    major_brand = raw[offset + 8 : offset + 12]
    brands_ok = major_brand in _MP4_BRANDS
    if not brands_ok:
        compat = raw[offset + 16 : offset + box_size]
        for i in range(0, len(compat) - 3, 4):
            if compat[i : i + 4] in _MP4_BRANDS:
                brands_ok = True
                break
    if not brands_ok:
        return False, ""
    brand_str = major_brand.decode("ascii", errors="ignore").strip() or "mp4"
    if (n - offset) < 1024:
        return False, ""
    return True, brand_str


def locate_embedded_motion_video(
    raw: bytes,
    *,
    primary_eoi: int | None = None,
    xmp_texts: list[str] | None = None,
) -> dict[str, Any]:
    """
    Locate an actual embedded MP4 video inside a Motion Photo file.
    Returns dict with detected/offset/size/brand/method/xmp_flag/is_empty_flag.
    """
    n = len(raw)
    info: dict[str, Any] = {
        "detected": False,
        "offset": 0,
        "size": 0,
        "brand": "",
        "method": "",
        "xmp_flag": "",
        "is_empty_flag": False,
    }
    if n < 2048:
        return info

    # Exclude native ISO-BMFF image containers (AVIF / HEIC) starting with ftyp at byte 4
    if raw[4:8] == b"ftyp":
        return info

    is_jpeg = raw[:2] == b"\xff\xd8"
    if is_jpeg and primary_eoi is None:
        primary_eoi = _find_jpeg_end_offset(raw, 0)

    if xmp_texts is None:
        probe_end = min(n, primary_eoi if primary_eoi else 131072)
        xmp_texts = _extract_xmp_blocks(raw[: min(probe_end, 262144)])

    mp_flag = ""
    mv_flag = ""
    mv_offset = 0
    v2_len = 0
    for xmp in xmp_texts:
        if not mp_flag:
            mp_flag = _xmp_get_attr_or_elem(xmp, ("MotionPhoto",))
        if not mv_flag:
            mv_flag = _xmp_get_attr_or_elem(xmp, ("MicroVideo",))
        if not mv_offset:
            s_off = _xmp_get_attr_or_elem(xmp, ("MicroVideoOffset",))
            if s_off.isdigit():
                mv_offset = int(s_off)
        if not v2_len:
            v2_len = _parse_xmp_container_video_length(xmp)

    eff_flag = mp_flag or mv_flag
    info["xmp_flag"] = eff_flag

    # Strategy 1: Android Motion Photo v2 Item:Length
    if v2_len >= 1024 and v2_len < n:
        cand = n - v2_len
        ok, brand = _validate_mp4_at(raw, cand)
        if ok:
            info.update(
                {"detected": True, "offset": cand, "size": n - cand, "brand": brand, "method": "xmp_container_v2"}
            )
            return info

    # Strategy 2: Legacy GCamera MicroVideoOffset (bytes from EOF)
    if mv_offset >= 1024 and mv_offset < n:
        cand = n - mv_offset
        ok, brand = _validate_mp4_at(raw, cand)
        if ok:
            info.update(
                {"detected": True, "offset": cand, "size": n - cand, "brand": brand, "method": "xmp_microvideo"}
            )
            return info

    # Strategy 3: Samsung `MotionPhoto_Data` marker after primary image
    scan_start = primary_eoi if (primary_eoi and primary_eoi < n) else (1024 if not is_jpeg else 0)
    if scan_start > 0 and scan_start < n - 1024:
        sam_pos = raw.find(b"MotionPhoto_Data", scan_start)
        if sam_pos >= 0:
            after_sam = sam_pos + len(b"MotionPhoto_Data")
            ok, brand = _validate_mp4_at(raw, after_sam)
            if ok:
                info.update(
                    {
                        "detected": True,
                        "offset": after_sam,
                        "size": n - after_sam,
                        "brand": brand,
                        "method": "samsung_motionphoto",
                    }
                )
                return info

        # Strategy 4: Scan post-EOI tail for genuine ISO-BMFF `ftyp` box
        search_pos = scan_start
        while search_pos < n - 16:
            fpos = raw.find(b"ftyp", search_pos)
            if fpos < 4:
                break
            cand = fpos - 4
            if cand >= scan_start:
                ok, brand = _validate_mp4_at(raw, cand)
                if ok:
                    info.update(
                        {"detected": True, "offset": cand, "size": n - cand, "brand": brand, "method": "post_eoi_mp4"}
                    )
                    return info
            search_pos = fpos + 4

    # XMP mentions MotionPhoto (e.g. MotionPhoto="0" or stripped by chat app) without real video bytes
    if eff_flag in ("0", "1") or mv_offset > 0 or v2_len > 0:
        info["is_empty_flag"] = True
    return info


def locate_hdr_gainmap(
    raw: bytes,
    *,
    primary_eoi: int | None = None,
    xmp_texts: list[str] | None = None,
    video_offset: int = 0,
) -> dict[str, Any]:
    """
    Detect Ultra HDR / Apple HDR GainMap metadata and locate the embedded secondary Gain Map JPEG frame.
    """
    n = len(raw)
    info: dict[str, Any] = {
        "detected": False,
        "hdr_type": "",
        "has_gainmap_image": False,
        "gainmap_offset": 0,
        "gainmap_size": 0,
        "gainmap_width": 0,
        "gainmap_height": 0,
        "gainmap_mode": "",
        "params": {},
    }
    if n < 256:
        return info

    is_jpeg = raw[:2] == b"\xff\xd8"
    if is_jpeg and primary_eoi is None:
        primary_eoi = _find_jpeg_end_offset(raw, 0)

    if xmp_texts is None:
        probe_end = min(n, primary_eoi if primary_eoi else 131072)
        xmp_texts = _extract_xmp_blocks(raw[: min(probe_end, 262144)])

    # Locate secondary embedded JPEG image(s) after primary EOI (before any trailing MP4 video)
    secondary_jpegs: list[tuple[int, int]] = []
    if is_jpeg and primary_eoi and primary_eoi < n - 32:
        limit_end = video_offset if (video_offset > primary_eoi) else n
        pos = primary_eoi
        while pos < limit_end - 32 and len(secondary_jpegs) < 4:
            soi = raw.find(b"\xff\xd8\xff", pos, limit_end)
            if soi < 0:
                break
            eoi = _find_jpeg_end_offset(raw, soi)
            if eoi and eoi <= limit_end and (eoi - soi) >= 256:
                secondary_jpegs.append((soi, eoi))
                pos = eoi
            else:
                pos = soi + 3

    # Collect XMP from primary AND secondary JPEGs (Ultra HDR / Apple often puts `hdrgm:` inside secondary JPEG!)
    all_xmp = list(xmp_texts)
    sec_xmp_map: list[tuple[int, int, str]] = []
    for s_off, e_off in secondary_jpegs:
        sub_xmps = _extract_xmp_blocks(raw[s_off : min(e_off, s_off + 131072)])
        joined = "\n".join(sub_xmps)
        sec_xmp_map.append((s_off, e_off, joined))
        all_xmp.extend(sub_xmps)

    combined_xmp = "\n".join(all_xmp)
    has_hdrgm = (
        "hdrgm:" in combined_xmp
        or "http://ns.adobe.com/hdr-gain-map/" in combined_xmp
        or "GainMapMax" in combined_xmp
        or "HDRCapacityMax" in combined_xmp
    )
    has_apple_hdr = (
        "urn:com:apple:photo:2020:aux:hdrgainmap" in combined_xmp
        or "HDRGainMapVersion" in combined_xmp
        or "HDRGainMapHeadroom" in combined_xmp
        or "apdi:AuxiliaryImageType" in combined_xmp
    )

    if not has_hdrgm and not has_apple_hdr:
        return info

    param_keys = [
        ("Version", ("Version", "HDRGainMapVersion")),
        ("GainMapMax", ("GainMapMax",)),
        ("GainMapMin", ("GainMapMin",)),
        ("Gamma", ("Gamma",)),
        ("OffsetSDR", ("OffsetSDR",)),
        ("OffsetHDR", ("OffsetHDR",)),
        ("HDRCapacityMin", ("HDRCapacityMin",)),
        ("HDRCapacityMax", ("HDRCapacityMax",)),
        ("BaseRenditionIsHDR", ("BaseRenditionIsHDR",)),
        ("HDRGainMapHeadroom", ("HDRGainMapHeadroom",)),
        ("AuxiliaryImageType", ("AuxiliaryImageType",)),
    ]
    params: dict[str, str] = {}
    for label, names in param_keys:
        val = _xmp_get_attr_or_elem(combined_xmp, names)
        if val:
            params[label] = val

    hdr_type = "Ultra HDR (ISO/Google GainMap)" if has_hdrgm else "Apple HDR GainMap"
    if has_hdrgm and has_apple_hdr:
        hdr_type = "Ultra HDR + Apple GainMap"

    info["detected"] = True
    info["hdr_type"] = hdr_type
    info["params"] = params

    chosen: tuple[int, int] | None = None
    for s_off, e_off, sx in sec_xmp_map:
        if "hdrgm:" in sx or "hdrgainmap" in sx.lower() or "GainMapMax" in sx or "HDRGainMap" in sx:
            chosen = (s_off, e_off)
            break
    if chosen is None and secondary_jpegs:
        chosen = secondary_jpegs[0]

    if chosen is not None:
        s_off, e_off = chosen
        gm_bytes = raw[s_off:e_off]
        try:
            with Image.open(io.BytesIO(gm_bytes)) as gm_im:
                gw, gh = gm_im.size
                gmode = str(gm_im.mode)
            if gw > 0 and gh > 0:
                info.update(
                    {
                        "has_gainmap_image": True,
                        "gainmap_offset": s_off,
                        "gainmap_size": e_off - s_off,
                        "gainmap_width": gw,
                        "gainmap_height": gh,
                        "gainmap_mode": gmode,
                    }
                )
        except Exception:
            pass

    return info


def detect_embedded_special(raw: bytes) -> str | None:
    """
    Fast, accurate detector used by `compressor.py` and `metrics.py` to decide whether
    a file has REAL embedded Motion Photo MP4 video or HDR GainMap auxiliary data.
    Fixes the legacy `MotionPhoto="0"` false positive!
    """
    n = len(raw)
    if n < 2048:
        return None

    # Native AVIF / HEIC starts with ftyp at byte 4 — not an appended JPEG MotionPhoto
    if raw[4:8] == b"ftyp":
        head = raw[:131072]
        if b"hdrgm:Version" in head or b"GainMapMax" in head or b"aux:hdrgainmap" in head:
            return "hdr_gainmap"
        return None

    is_jpeg = raw[:2] == b"\xff\xd8"
    primary_eoi = _find_jpeg_end_offset(raw, 0) if is_jpeg else None

    head = raw[: min(n, primary_eoi if primary_eoi else 131072, 262144)]
    has_trailing = bool(primary_eoi and (n - primary_eoi) >= 256)

    if is_jpeg and not has_trailing:
        if b"hdrgm:" in head or b"GainMapMax" in head or b"aux:hdrgainmap" in head:
            return "hdr_gainmap"
        return None

    xmp_texts = _extract_xmp_blocks(head)
    mp = locate_embedded_motion_video(raw, primary_eoi=primary_eoi, xmp_texts=xmp_texts)
    if mp["detected"]:
        return "motion_photo"

    hdr = locate_hdr_gainmap(raw, primary_eoi=primary_eoi, xmp_texts=xmp_texts, video_offset=0)
    if hdr["detected"]:
        return "hdr_gainmap"

    return None


# =====================================================================
# AI Generation Metadata Parser (SD WebUI / Forge / ComfyUI / NovelAI)
# =====================================================================

def _decode_exif_user_comment(val: Any) -> str:
    """Decode EXIF tag 37510 (UserComment) which uses an 8-byte charset prefix (ASCII/UNICODE/JIS)."""
    if isinstance(val, str):
        return val.strip("\x00 ").strip()
    if not isinstance(val, (bytes, bytearray)) or len(val) < 8:
        return ""
    b = bytes(val)
    prefix = b[:8]
    body = b[8:]
    if prefix.startswith(b"UNICODE"):
        dec_be = body.decode("utf-16-be", errors="ignore").strip("\x00 ")
        dec_le = body.decode("utf-16-le", errors="ignore").strip("\x00 ")
        score_be = sum(1 for c in dec_be[:200] if 32 <= ord(c) < 127)
        score_le = sum(1 for c in dec_le[:200] if 32 <= ord(c) < 127)
        return (dec_be if score_be >= score_le else dec_le).strip()
    if prefix.startswith(b"ASCII"):
        return body.decode("utf-8", errors="ignore").strip("\x00 ")
    if prefix.startswith(b"JIS"):
        return body.decode("shift_jis", errors="ignore").strip("\x00 ")
    return b.decode("utf-8", errors="ignore").strip("\x00 ")


def has_ai_metadata_fast(im: Image.Image) -> bool:
    """Fast check for AI generation metadata in PNG chunks, JPEG COM, or EXIF UserComment."""
    info = getattr(im, "info", None) or {}
    for key in ("parameters", "prompt", "workflow"):
        val = info.get(key)
        if val and len(str(val)) > 15:
            return True
    for key in ("Software", "Comment", "Description", "comment"):
        val = info.get(key)
        if not val:
            continue
        s = val.decode("utf-8", errors="ignore").lower() if isinstance(val, bytes) else str(val).lower()
        if any(h in s for h in _AI_HINTS):
            return True
        if key == "comment" and ("steps:" in s or "negative prompt:" in s):
            return True
    try:
        exif_dict = im.getexif()
        if exif_dict:
            uc_raw = None
            try:
                sub = exif_dict.get_ifd(0x8769)
                if sub and 37510 in sub:
                    uc_raw = sub[37510]
            except Exception:
                pass
            if uc_raw is None and 37510 in exif_dict:
                uc_raw = exif_dict[37510]
            if uc_raw is not None:
                uc = _decode_exif_user_comment(uc_raw)
                low = uc.lower()
                if (
                    ("steps:" in low and ("sampler:" in low or "cfg scale:" in low or "seed:" in low))
                    or ("negative prompt:" in low)
                    or any(h in low for h in _AI_HINTS)
                ):
                    return True
    except Exception:
        pass
    return False


def _parse_sd_parameters_text(text: str) -> dict[str, Any]:
    """Split Automatic1111 / Forge `parameters` block into Positive, Negative, and key-value specs."""
    cleaned = text.replace("\r\n", "\n").strip()
    positive = ""
    negative = ""
    params_line = ""
    params_kv: dict[str, str] = {}

    neg_idx = cleaned.find("Negative prompt:")
    steps_match = re.search(r"(?:^|\n)(Steps:\s*[^\n]+)", cleaned)

    if neg_idx >= 0:
        positive = cleaned[:neg_idx].strip()
        rest = cleaned[neg_idx + len("Negative prompt:") :]
        m_st = re.search(r"(?:^|\n)(Steps:\s*[^\n]+)", rest)
        if m_st:
            negative = rest[: m_st.start()].strip()
            params_line = rest[m_st.start() :].strip()
        else:
            negative = rest.strip()
    elif steps_match:
        positive = cleaned[: steps_match.start()].strip()
        params_line = cleaned[steps_match.start() :].strip()
    else:
        positive = cleaned

    if params_line:
        flat_line = " ".join(params_line.splitlines())
        for m in re.finditer(r'([A-Za-z0-9 _./-]+?):\s*("(?:[^"\\]|\\.)*"|[^,]+)(?:,|$)', flat_line):
            k = m.group(1).strip()
            v = m.group(2).strip().strip('"')
            if k and v and len(k) <= 40:
                params_kv[k] = v[:200]

    return {
        "positive_prompt": positive,
        "negative_prompt": negative,
        "params": params_kv,
    }


def _summarize_comfy_prompt(prompt_json_str: str) -> dict[str, Any]:
    """Extract readable summary (checkpoints, LoRAs, samplers, positive/negative text) from ComfyUI `prompt` JSON."""
    summary: dict[str, Any] = {
        "node_count": 0,
        "checkpoints": [],
        "loras": [],
        "texts": [],
        "samplers": [],
    }
    try:
        obj = json.loads(prompt_json_str)
    except Exception:
        return summary
    if not isinstance(obj, dict):
        return summary

    summary["node_count"] = len(obj)
    ckpts: list[str] = []
    loras: list[str] = []
    texts: list[str] = []
    samplers: list[str] = []

    for _nid, node in obj.items():
        if not isinstance(node, dict):
            continue
        ctype = str(node.get("class_type") or "")
        inputs = node.get("inputs")
        if not isinstance(inputs, dict):
            continue
        low_ct = ctype.lower()
        if "checkpoint" in low_ct or "unet" in low_ct or "model" in low_ct:
            for k in ("ckpt_name", "unet_name", "model_name"):
                v = inputs.get(k)
                if isinstance(v, str) and v.strip():
                    ckpts.append(v.strip())
        if "lora" in low_ct:
            v = inputs.get("lora_name")
            if isinstance(v, str) and v.strip():
                loras.append(v.strip())
        if "cliptextencode" in low_ct or "prompt" in low_ct or "string" in low_ct:
            for k in ("text", "text_g", "text_l", "positive", "negative", "string"):
                v = inputs.get(k)
                if isinstance(v, str) and len(v.strip()) >= 3:
                    texts.append(v.strip()[:1200])
        if "sampler" in low_ct:
            parts = []
            if "steps" in inputs and isinstance(inputs["steps"], (int, float)):
                parts.append(f"Steps {inputs['steps']}")
            if "cfg" in inputs and isinstance(inputs["cfg"], (int, float)):
                parts.append(f"CFG {inputs['cfg']}")
            if "sampler_name" in inputs and isinstance(inputs["sampler_name"], str):
                parts.append(inputs["sampler_name"])
            if "scheduler" in inputs and isinstance(inputs["scheduler"], str):
                parts.append(inputs["scheduler"])
            if "seed" in inputs and isinstance(inputs["seed"], (int, float)):
                parts.append(f"Seed {int(inputs['seed'])}")
            if parts:
                samplers.append(" · ".join(parts))

    summary["checkpoints"] = list(dict.fromkeys(ckpts))[:8]
    summary["loras"] = list(dict.fromkeys(loras))[:12]
    summary["texts"] = list(dict.fromkeys(texts))[:6]
    summary["samplers"] = list(dict.fromkeys(samplers))[:4]
    return summary


def _extract_ai_metadata(im: Image.Image, exif_dict: Any, xmp_texts: list[str]) -> dict[str, Any]:
    """Parse AI generation parameters from PNG chunks, EXIF UserComment, JPEG COM, and XMP."""
    res: dict[str, Any] = {
        "detected": False,
        "generator": "",
        "positive_prompt": "",
        "negative_prompt": "",
        "params": {},
        "raw_text": "",
        "comfy_prompt": "",
        "comfy_workflow": "",
        "comfy_summary": None,
        "extra_fields": {},
    }
    info = getattr(im, "info", None) or {}

    def _as_str(v: Any) -> str:
        if isinstance(v, bytes):
            return v.decode("utf-8", errors="ignore").strip("\x00 ")
        if isinstance(v, str):
            return v.strip("\x00 ")
        return ""

    params_txt = _as_str(info.get("parameters"))
    comfy_prompt = _as_str(info.get("prompt"))
    comfy_workflow = _as_str(info.get("workflow"))
    nai_comment = _as_str(info.get("Comment"))
    nai_desc = _as_str(info.get("Description"))
    software = _as_str(info.get("Software"))
    source_str = _as_str(info.get("Source"))
    jpeg_com = _as_str(info.get("comment"))

    exif_uc = ""
    if exif_dict is not None:
        try:
            exif_ifd = exif_dict.get_ifd(0x8769)
            if exif_ifd and 37510 in exif_ifd:
                exif_uc = _decode_exif_user_comment(exif_ifd[37510])
        except Exception:
            pass
        if not exif_uc and 37510 in exif_dict:
            exif_uc = _decode_exif_user_comment(exif_dict[37510])
        if not software and 305 in exif_dict:
            software = _as_str(exif_dict[305])

    # Case A: ComfyUI
    if comfy_prompt or comfy_workflow:
        res["detected"] = True
        res["generator"] = "ComfyUI"
        if comfy_prompt:
            try:
                parsed_p = json.loads(comfy_prompt)
                res["comfy_prompt"] = json.dumps(parsed_p, ensure_ascii=False, indent=2)[:24000]
            except Exception:
                res["comfy_prompt"] = comfy_prompt[:24000]
            summ = _summarize_comfy_prompt(comfy_prompt)
            res["comfy_summary"] = summ
            if summ["texts"]:
                res["positive_prompt"] = summ["texts"][0]
                if len(summ["texts"]) > 1:
                    res["negative_prompt"] = summ["texts"][1]
        if comfy_workflow:
            try:
                parsed_w = json.loads(comfy_workflow)
                res["comfy_workflow"] = json.dumps(parsed_w, ensure_ascii=False, indent=2)[:24000]
            except Exception:
                res["comfy_workflow"] = comfy_workflow[:24000]

    # Case B: NovelAI
    if "novelai" in software.lower() or (nai_comment.startswith("{") and ("uc" in nai_comment or "sm" in nai_comment)):
        res["detected"] = True
        res["generator"] = res["generator"] or (software or "NovelAI")
        if nai_desc and not res["positive_prompt"]:
            res["positive_prompt"] = nai_desc
        if nai_comment:
            try:
                nc = json.loads(nai_comment)
                if isinstance(nc, dict):
                    if nc.get("prompt") and not res["positive_prompt"]:
                        res["positive_prompt"] = str(nc["prompt"])
                    if nc.get("uc") and not res["negative_prompt"]:
                        res["negative_prompt"] = str(nc["uc"])
                    for k in ("steps", "sampler", "seed", "scale", "strength", "noise", "sm", "sm_dyn", "cfg_rescale"):
                        if k in nc and nc[k] is not None:
                            res["params"][k] = str(nc[k])
                    res["raw_text"] = json.dumps(nc, ensure_ascii=False, indent=2)[:16000]
            except Exception:
                res["raw_text"] = nai_comment[:16000]
        if source_str:
            res["extra_fields"]["Source"] = source_str

    # Case C: SD WebUI / Forge `parameters` (PNG chunk or EXIF UserComment or JPEG COM)
    sd_raw = params_txt
    if not sd_raw and exif_uc and ("Steps:" in exif_uc or "Negative prompt:" in exif_uc or "Sampler:" in exif_uc):
        sd_raw = exif_uc
    if not sd_raw and jpeg_com and ("Steps:" in jpeg_com or "Negative prompt:" in jpeg_com):
        sd_raw = jpeg_com

    if sd_raw:
        parsed_sd = _parse_sd_parameters_text(sd_raw)
        res["detected"] = True
        if not res["generator"]:
            res["generator"] = "SD WebUI / Forge"
        if not res["positive_prompt"]:
            res["positive_prompt"] = parsed_sd["positive_prompt"]
        if not res["negative_prompt"]:
            res["negative_prompt"] = parsed_sd["negative_prompt"]
        if parsed_sd["params"]:
            res["params"].update(parsed_sd["params"])
        res["raw_text"] = sd_raw[:16000]

    # Case D: Generic AI markers
    if not res["detected"]:
        for label, txt in (
            ("Software", software),
            ("UserComment", exif_uc),
            ("Comment", nai_comment),
            ("Description", nai_desc),
            ("JPEG Comment", jpeg_com),
        ):
            if txt and any(h in txt.lower() for h in _AI_HINTS):
                res["detected"] = True
                res["generator"] = software or label
                res["raw_text"] = txt[:16000]
                res["extra_fields"][label] = txt[:4000]
                break
        if not res["detected"] and xmp_texts:
            joined_xmp = "\n".join(xmp_texts)
            if any(h in joined_xmp.lower() for h in _AI_HINTS):
                res["detected"] = True
                res["generator"] = "XMP AI Metadata"
                desc_x = _xmp_get_attr_or_elem(joined_xmp, ("description", "parameters", "prompt"))
                res["raw_text"] = (desc_x or joined_xmp)[:12000]

    if software and res["detected"] and "Software" not in res["extra_fields"]:
        res["extra_fields"]["Software"] = software
    return res


# =====================================================================
# Camera EXIF Summary
# =====================================================================

def _fmt_rational(v: Any) -> float | None:
    try:
        if hasattr(v, "numerator") and hasattr(v, "denominator"):
            return float(v.numerator) / float(v.denominator) if v.denominator else None
        if isinstance(v, tuple) and len(v) == 2 and v[1]:
            return float(v[0]) / float(v[1])
        return float(v)
    except Exception:
        return None


def _parse_gps_coord(vals: Any, ref: str) -> float | None:
    try:
        if not isinstance(vals, (tuple, list)) or len(vals) != 3:
            return None
        d = _fmt_rational(vals[0])
        m = _fmt_rational(vals[1])
        s = _fmt_rational(vals[2])
        if d is None or m is None or s is None:
            return None
        deg = d + m / 60.0 + s / 3600.0
        if ref.upper() in ("S", "W"):
            deg = -deg
        return round(deg, 6)
    except Exception:
        return None


def _extract_camera_exif_summary(exif_dict: Any) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if not exif_dict:
        return out
    try:
        make = str(exif_dict.get(271) or "").strip("\x00 ").strip()
        model = str(exif_dict.get(272) or "").strip("\x00 ").strip()
        software = str(exif_dict.get(305) or "").strip("\x00 ").strip()
        dt = str(exif_dict.get(36867) or exif_dict.get(306) or "").strip("\x00 ").strip()
        if make:
            out["make"] = make
        if model:
            out["model"] = model
        if software:
            out["software"] = software
        if dt:
            out["datetime"] = dt

        sub = None
        try:
            sub = exif_dict.get_ifd(0x8769)
        except Exception:
            sub = None
        if sub:
            if not out.get("datetime") and sub.get(36867):
                out["datetime"] = str(sub.get(36867)).strip("\x00 ").strip()
            lens = str(sub.get(42036) or "").strip("\x00 ").strip()
            if lens:
                out["lens"] = lens
            fl = _fmt_rational(sub.get(37386))
            fl35 = sub.get(41989)
            if fl is not None and fl > 0:
                fl_str = f"{fl:.1f}mm".replace(".0mm", "mm")
                if fl35 and int(fl35) > 0:
                    fl_str += f" (等效{int(fl35)}mm)"
                out["focal_length"] = fl_str
            fn = _fmt_rational(sub.get(33437))
            if fn is not None and fn > 0:
                out["f_number"] = f"f/{fn:.1f}".replace(".0", "")
            exp = _fmt_rational(sub.get(33434))
            if exp is not None and exp > 0:
                if exp < 0.5:
                    out["exposure_time"] = f"1/{max(1, round(1.0 / exp))}s"
                else:
                    out["exposure_time"] = f"{exp:.2f}s".rstrip("0").rstrip(".")
            iso = sub.get(34855) or sub.get(34867)
            if iso:
                if isinstance(iso, (tuple, list)):
                    iso = iso[0]
                out["iso"] = f"ISO {iso}"

        try:
            gps = exif_dict.get_ifd(0x8825)
            if gps:
                lat = _parse_gps_coord(gps.get(2), str(gps.get(1) or "N"))
                lon = _parse_gps_coord(gps.get(4), str(gps.get(3) or "E"))
                if lat is not None and lon is not None:
                    out["has_gps"] = True
                    out["gps_lat"] = lat
                    out["gps_lon"] = lon
        except Exception:
            pass
    except Exception:
        pass
    return out


# =====================================================================
# High-Level On-Demand File Inspector
# =====================================================================

def inspect_embedded_media(file_path: Path) -> dict[str, Any]:
    """
    Perform complete on-demand inspection of an image file:
      - Embedded Motion Photo MP4 video locator & validator
      - Embedded HDR Gain Map JPEG locator & XMP hdrgm parameter parser
      - AI generation metadata (SD WebUI / Forge / ComfyUI / NovelAI)
      - Camera EXIF & ICC profile summary
    """
    if not file_path.is_file():
        raise FileNotFoundError(f"文件不存在: {file_path}")

    raw = file_path.read_bytes()
    file_size = len(raw)
    magic_ext = detect_magic_ext(raw[:32]) or file_path.suffix.lower() or ".bin"

    is_jpeg = raw[:2] == b"\xff\xd8"
    primary_eoi = _find_jpeg_end_offset(raw, 0) if is_jpeg else None
    head_probe = raw[: min(file_size, primary_eoi if primary_eoi else 131072, 262144)]
    xmp_texts = _extract_xmp_blocks(head_probe)

    motion = locate_embedded_motion_video(raw, primary_eoi=primary_eoi, xmp_texts=xmp_texts)
    hdr = locate_hdr_gainmap(
        raw,
        primary_eoi=primary_eoi,
        xmp_texts=xmp_texts,
        video_offset=motion["offset"] if motion["detected"] else 0,
    )

    image_mode = ""
    is_16bit_hdr = False
    icc_size = 0
    ai_meta: dict[str, Any] = {
        "detected": False,
        "generator": "",
        "positive_prompt": "",
        "negative_prompt": "",
        "params": {},
        "raw_text": "",
        "comfy_prompt": "",
        "comfy_workflow": "",
        "comfy_summary": None,
        "extra_fields": {},
    }
    exif_summary: dict[str, Any] = {}

    try:
        with Image.open(io.BytesIO(raw)) as im:
            image_mode = str(im.mode)
            is_16bit_hdr = image_mode in _HDR_MODES
            icc = im.info.get("icc_profile")
            if isinstance(icc, (bytes, bytearray)):
                icc_size = len(icc)
            exif_dict = None
            try:
                exif_dict = im.getexif()
            except Exception:
                exif_dict = None
            ai_meta = _extract_ai_metadata(im, exif_dict, xmp_texts)
            exif_summary = _extract_camera_exif_summary(exif_dict)
    except Exception:
        pass
    finally:
        del raw

    if is_16bit_hdr and not hdr["detected"]:
        hdr["detected"] = True
        hdr["hdr_type"] = f"16-bit / High-Bit-Depth ({image_mode})"

    return {
        "file_size": file_size,
        "real_ext": magic_ext,
        "image_mode": image_mode,
        "is_16bit_hdr": is_16bit_hdr,
        "icc_size": icc_size,
        "motion_photo": motion,
        "hdr_gainmap": hdr,
        "ai_meta": ai_meta,
        "exif": exif_summary,
    }


def extract_embedded_video_slice(file_path: Path) -> tuple[int, int, str] | None:
    """Return `(offset, size, brand)` of embedded MP4 video in `file_path`, or None."""
    if not file_path.is_file():
        return None
    raw = file_path.read_bytes()
    try:
        mp = locate_embedded_motion_video(raw)
        if not mp["detected"] or mp["size"] <= 0:
            return None
        return int(mp["offset"]), int(mp["size"]), str(mp["brand"] or "mp4")
    finally:
        del raw


def extract_hdr_gainmap_bytes(file_path: Path) -> bytes | None:
    """Return raw JPEG bytes of embedded HDR Gain Map in `file_path`, or None."""
    if not file_path.is_file():
        return None
    raw = file_path.read_bytes()
    try:
        is_jpeg = raw[:2] == b"\xff\xd8"
        primary_eoi = _find_jpeg_end_offset(raw, 0) if is_jpeg else None
        mp = locate_embedded_motion_video(raw, primary_eoi=primary_eoi)
        hdr = locate_hdr_gainmap(
            raw,
            primary_eoi=primary_eoi,
            video_offset=mp["offset"] if mp["detected"] else 0,
        )
        if not hdr["has_gainmap_image"] or hdr["gainmap_size"] <= 0:
            return None
        s = int(hdr["gainmap_offset"])
        sz = int(hdr["gainmap_size"])
        return raw[s : s + sz]
    finally:
        del raw
