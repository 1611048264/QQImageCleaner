"""
ONNX GPU/CPU AI Pipeline:
  1. SigLIP 2 (vision + text) + DINOv2 (global + 1+4 local tiles)
  2. Ultra-fast Matrix-Dot Zero-Shot Tagging & Aesthetic Scoring (< 1s for 500k images)
  3. WD14 SwinV2 Tagger v3 (10,000+ granular anime/CG tags + native 4-level NSFW rating)
  4. 3D/Photo NSFW Classifier (separates realistic NSFW from anime NSFW)
  5. MiniBatchKMeans Visual Clustering (1-click cluster cleanup)
  6. Optional RapidOCR Full-Text Indexing
"""

from __future__ import annotations

import csv
import gc
import io
import json
import os
import queue
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Iterator

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps
from sklearn.cluster import AgglomerativeClustering, MiniBatchKMeans
from tokenizers import Tokenizer

from backend.config import AppConfig, MODELS_DIR, resolve_engine_device
from backend.memory_guard import trim_process_memory
from backend.data_dicts.zh_tags import (
    AESTHETIC_NEG_PROMPTS,
    AESTHETIC_POS_PROMPTS,
    CATEGORY_DEFS,
    NSFW_PROMPT_ANCHORS,
    SIGLIP_TAG_BANK,
    translate_wd14_tag,
)
from backend.pipeline.geometry import (
    build_clustering_time_features,
    build_geometry_features,
    l2_normalize_geometry,
)
from backend.pipeline.models_registry import is_model_ready
from backend.storage.database import (
    STAGE_CLUSTERED,
    STAGE_EMBEDDED,
    STAGE_NSFW3D,
    STAGE_OCR,
    STAGE_WD14,
    Database,
)
from backend.storage.vector_store import VectorStore

ProgressCallback = Callable[[dict[str, Any]], None]


_LAYERNORM_FUSIONS = [
    "SimplifiedLayerNormFusion",
    "SkipSimplifiedLayerNormFusion",
    "LayerNormFusion",
]


def _is_ort_graph_opt_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return any(
        k in msg
        for k in (
            "getindexfromname",
            "simplifiedlayernormfusion",
            "layernormfusion",
            "insertedprecisionfreecast",
            "exception during initialization",
            "graph_utils",
        )
    )


def session_device_label(sess: ort.InferenceSession | None) -> str:
    """Return human-readable active device label ('CUDA' | 'DirectML' | 'CPU') for an ORT session."""
    if sess is None:
        return "CPU"
    try:
        provs = sess.get_providers()
        if "CUDAExecutionProvider" in provs:
            return "CUDA"
        if "DmlExecutionProvider" in provs:
            return "DirectML"
    except Exception:
        pass
    return "CPU"


def build_ort_session(
    onnx_path: Path, device: str = "auto", vram_limit_gb: float = 5.5
) -> ort.InferenceSession:
    """Create ONNX Runtime session preferring CUDA/DirectML (with strict VRAM cap) & CPU fallback.
    Uses tiered graph-optimization fallback to avoid ORT FP16-on-CPU fusion crashes
    (e.g. InsertCastTransformer + SimplifiedLayerNormFusion GetIndexFromName).
    """
    available = ort.get_available_providers()
    providers: list[Any] = []
    use_cuda = (device in ("auto", "cuda")) and ("CUDAExecutionProvider" in available)
    use_dml = (not use_cuda) and (device in ("auto", "dml")) and ("DmlExecutionProvider" in available)
    if use_cuda:
        providers.append(
            (
                "CUDAExecutionProvider",
                {
                    "device_id": 0,
                    "arena_extend_strategy": "kSameAsRequested",
                    "gpu_mem_limit": int(max(0.5, vram_limit_gb) * 1024 * 1024 * 1024),
                    "cudnn_conv_algo_search": "HEURISTIC",
                    "do_copy_in_default_stream": True,
                },
            )
        )
    elif use_dml:
        providers.append(("DmlExecutionProvider", {"device_id": 0}))
    providers.append("CPUExecutionProvider")

    use_gpu = use_cuda or use_dml
    if use_gpu:
        attempts: list[tuple[ort.GraphOptimizationLevel, list[str] | None]] = [
            (ort.GraphOptimizationLevel.ORT_ENABLE_ALL, None),
            (ort.GraphOptimizationLevel.ORT_ENABLE_ALL, _LAYERNORM_FUSIONS),
            (ort.GraphOptimizationLevel.ORT_ENABLE_BASIC, _LAYERNORM_FUSIONS),
            (ort.GraphOptimizationLevel.ORT_DISABLE_ALL, None),
        ]
    else:
        # FP16 ONNX graphs (such as SigLIP2 text_model_fp16.onnx) run InsertCastTransformer on CPU,
        # which crashes ORT's Level-2+ SimplifiedLayerNormFusion pass. Start safely at BASIC without
        # LayerNorm fusions and fall back to DISABLE_ALL if needed.
        attempts = [
            (ort.GraphOptimizationLevel.ORT_ENABLE_BASIC, _LAYERNORM_FUSIONS),
            (ort.GraphOptimizationLevel.ORT_DISABLE_ALL, None),
        ]

    last_exc: Exception | None = None
    for opt_level, disabled_opts in attempts:
        opts = ort.SessionOptions()
        opts.graph_optimization_level = opt_level
        opts.enable_mem_pattern = True
        opts.enable_mem_reuse = True
        opts.intra_op_num_threads = 2 if use_gpu else max(2, min(8, (os.cpu_count() or 4)))
        if not use_gpu:
            # Disable unbounded CPU BFCArena on CPU sessions so host RAM returns to OS immediately
            opts.enable_cpu_mem_arena = False
        else:
            # Allow ORT to shrink unused CPU/GPU memory arena blocks between batches
            try:
                opts.add_session_config_entry("session.memory.enable_memory_arena_shrinkage", "cpu:0;gpu:0")
            except Exception:
                pass
        try:
            if disabled_opts:
                return ort.InferenceSession(
                    str(onnx_path),
                    sess_options=opts,
                    providers=providers,
                    disabled_optimizers=disabled_opts,
                )
            return ort.InferenceSession(str(onnx_path), sess_options=opts, providers=providers)
        except Exception as exc:
            last_exc = exc
            if not _is_ort_graph_opt_error(exc):
                raise

    assert last_exc is not None
    raise last_exc


def _is_cuda_oom_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return any(k in msg for k in ("bfcarena", "allocaterawinternal", "out of memory", "cuda_error_out_of_memory", "available memory"))


def _run_oom_safe(
    items: list[Any],
    get_mb: Callable[[], int],
    set_mb: Callable[[int], None],
    fn: Callable[[list[Any]], np.ndarray],
) -> np.ndarray:
    """Run micro-batched inference with automatic halving backoff on CUDA BFCArena OOM."""
    n = len(items)
    if n == 0:
        return np.empty((0, 0), dtype=np.float32)
    parts: list[np.ndarray] = []
    pos = 0
    while pos < n:
        mb = max(1, get_mb())
        sub = items[pos : pos + mb]
        try:
            parts.append(fn(sub))
            pos += len(sub)
        except Exception as exc:
            if _is_cuda_oom_error(exc) and mb > 1:
                new_mb = max(1, mb // 2)
                set_mb(new_mb)
                gc.collect()
                continue
            raise
    return np.concatenate(parts, axis=0)


def _run_oom_safe_array(
    arr: np.ndarray,
    get_mb: Callable[[], int],
    set_mb: Callable[[int], None],
    fn: Callable[[np.ndarray], np.ndarray],
) -> np.ndarray:
    """Run micro-batched inference directly on a pre-built contiguous numpy tensor with CUDA OOM backoff."""
    n = int(arr.shape[0])
    if n == 0:
        return np.empty((0, 0), dtype=np.float32)
    parts: list[np.ndarray] = []
    pos = 0
    while pos < n:
        mb = max(1, get_mb())
        sub = arr[pos : pos + mb]
        try:
            parts.append(fn(sub))
            pos += int(sub.shape[0])
        except Exception as exc:
            if _is_cuda_oom_error(exc) and mb > 1:
                new_mb = max(1, mb // 2)
                set_mb(new_mb)
                gc.collect()
                continue
            raise
    return parts[0] if len(parts) == 1 else np.concatenate(parts, axis=0)


def _match_input_dtype(arr: np.ndarray, session: ort.InferenceSession, input_idx: int = 0) -> np.ndarray:
    itype = session.get_inputs()[input_idx].type
    if "float16" in itype:
        return arr.astype(np.float16, copy=False)
    return arr.astype(np.float32, copy=False)


def _extract_embedding_output(outputs: list[np.ndarray], out_names: list[str]) -> np.ndarray:
    """Safely pick pooled 2D embedding from diverse ONNX export conventions."""
    for prefer in ("image_embeds", "text_embeds", "pooler_output", "sentence_embedding"):
        for name, val in zip(out_names, outputs):
            if prefer in name.lower() and val.ndim == 2:
                return val.astype(np.float32)
    # Fallback: first 2D output or CLS token of 3D last_hidden_state
    for val in outputs:
        if val.ndim == 2:
            return val.astype(np.float32)
    for val in outputs:
        if val.ndim == 3:
            return val[:, 0, :].astype(np.float32)
    return outputs[0].reshape(outputs[0].shape[0], -1).astype(np.float32)


def _open_rgb_safe(path: str, max_side: int | None = None) -> Image.Image | None:
    raw = b""
    try:
        raw = Path(path).read_bytes()
        with Image.open(io.BytesIO(raw)) as img:
            img.seek(0)
            if max_side and max(img.size) >= max_side * 2:
                try:
                    img.draft("RGB", (max_side * 2, max_side * 2))
                except Exception:
                    pass
            transposed = ImageOps.exif_transpose(img)
            try:
                rgb = transposed.convert("RGB")
            finally:
                if transposed is not img:
                    try:
                        transposed.close()
                    except Exception:
                        pass
            if max_side and max(rgb.size) > max_side:
                rgb.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
            return rgb
    except Exception:
        return None
    finally:
        raw = b""


def _iter_prefetched_batches(
    rows: list[Any],
    batch_size: int,
    workers: int,
    *,
    max_side: int | None = None,
    stop_event: threading.Event | None = None,
    pause_event: threading.Event | None = None,
    prefetch: int = 2,
) -> Iterator[list[tuple[Any, Image.Image | None]]]:
    """
    Bounded producer-consumer async image decoder:
    Decodes `prefetch` batches ahead on multi-core CPU without letting full-res PIL images pile up in RAM.
    """
    q: queue.Queue[list[tuple[Any, Image.Image | None]] | None] = queue.Queue(maxsize=max(1, min(3, int(prefetch or 1))))

    def producer() -> None:
        prev_cv = cv2.getNumThreads()
        cv2.setNumThreads(1)
        try:
            with ThreadPoolExecutor(max_workers=max(2, min(8, workers))) as pool:
                for start in range(0, len(rows), batch_size):
                    if stop_event and stop_event.is_set():
                        break
                    while pause_event and pause_event.is_set():
                        if stop_event and stop_event.is_set():
                            return
                        time.sleep(0.2)
                    chunk = rows[start : start + batch_size]
                    decoded = list(pool.map(lambda r: (r, _open_rgb_safe(r["path"], max_side=max_side)), chunk))
                    placed = False
                    while not (stop_event and stop_event.is_set()):
                        try:
                            q.put(decoded, timeout=0.25)
                            placed = True
                            break
                        except queue.Full:
                            continue
                    if not placed:
                        for _, im in decoded:
                            if im is not None:
                                try:
                                    im.close()
                                except Exception:
                                    pass
        finally:
            cv2.setNumThreads(prev_cv)
            while True:
                try:
                    q.put(None, timeout=0.25)
                    break
                except queue.Full:
                    if stop_event and stop_event.is_set():
                        try:
                            stale = q.get_nowait()
                            if stale:
                                for _, im in stale:
                                    if im is not None:
                                        try:
                                            im.close()
                                        except Exception:
                                            pass
                        except queue.Empty:
                            pass

    t = threading.Thread(target=producer, name="img-prefetch-producer", daemon=True)
    t.start()
    try:
        while True:
            item = q.get()
            if item is None:
                break
            if stop_event and stop_event.is_set():
                for _, im in item:
                    if im is not None:
                        try:
                            im.close()
                        except Exception:
                            pass
                break
            yield item
    finally:
        # Drain any queued images so PIL pixel buffers are released immediately on cancel/error
        while True:
            try:
                stale = q.get_nowait()
                if stale:
                    for _, im in stale:
                        if im is not None:
                            try:
                                im.close()
                            except Exception:
                                pass
            except queue.Empty:
                break
        t.join(timeout=2.0)


_DINO_MEAN_255 = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1) * 255.0
_DINO_INV_STD_255 = (1.0 / (np.array([0.229, 0.224, 0.225], dtype=np.float32) * 255.0)).reshape(1, 3, 1, 1)


def _decode_fast_rgb_array(path: str, width: int = 0, height: int = 0) -> np.ndarray | None:
    """
    GIL-free C++ OpenCV image decoder with native EXIF orientation + fast JPEG DCT downscaling
    for multi-megapixel photos (4x-8x faster than PIL, falls back to PIL for animated/exotic formats).
    """
    try:
        raw = Path(path).read_bytes()
    except Exception:
        return None
    if not raw:
        return None
    try:
        is_jpeg = len(raw) >= 2 and raw[0] == 0xFF and raw[1] == 0xD8
        max_dim = max(int(width or 0), int(height or 0))
        if is_jpeg and max_dim >= 2400:
            flag = cv2.IMREAD_REDUCED_COLOR_4
        elif is_jpeg and max_dim >= 1200:
            flag = cv2.IMREAD_REDUCED_COLOR_2
        else:
            flag = cv2.IMREAD_COLOR
        bgr = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), flag)
        raw = b""
        if bgr is not None and bgr.size > 0:
            try:
                if bgr.ndim == 2:
                    return cv2.cvtColor(bgr, cv2.COLOR_GRAY2RGB)
                if bgr.shape[2] == 4:
                    return cv2.cvtColor(bgr, cv2.COLOR_BGRA2RGB)
                return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            finally:
                del bgr
    except Exception:
        raw = b""
    im = _open_rgb_safe(path, max_side=1280)
    if im is None:
        return None
    try:
        return np.asarray(im, dtype=np.uint8).copy()
    finally:
        try:
            im.close()
        except Exception:
            pass


def _prepare_wd14_u8_bgr(rgb: np.ndarray, size: int = 448) -> np.ndarray:
    """Fast OpenCV white-pad to square + resize + RGB->BGR (uint8) for WD14 v3."""
    h, w = rgb.shape[:2]
    max_dim = max(h, w)
    if h != w:
        top = (max_dim - h) // 2
        bottom = max_dim - h - top
        left = (max_dim - w) // 2
        right = max_dim - w - left
        sq = cv2.copyMakeBorder(rgb, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    else:
        sq = rgb
    interp = cv2.INTER_AREA if max_dim > size else cv2.INTER_LINEAR
    resized = cv2.resize(sq, (size, size), interpolation=interp)
    return resized[:, :, ::-1]  # RGB -> BGR


def _iter_prefetched_tensors(
    rows: list[Any],
    batch_size: int,
    workers: int,
    *,
    need_siglip: bool = False,
    siglip_dtype: Any = np.float16,
    need_dino5: bool = False,
    dino_dtype: Any = np.float16,
    need_wd14: bool = False,
    wd14_size: int = 448,
    wd14_dtype: Any = np.float32,
    stop_event: threading.Event | None = None,
    pause_event: threading.Event | None = None,
    prefetch: int = 4,
) -> Iterator[dict[str, Any]]:
    """
    Zero-stall multi-core CPU producer -> GPU consumer tensor pipeline:
      - Decodes & OpenCV-resizes all crops/tiles on multi-core worker threads (GIL-free C++!)
      - Converts uint8 batches into contiguous target-dtype (FP16/FP32) NCHW/NHWC tensors OFF the GPU thread
      - Keeps 2 batches in-flight simultaneously so giant PNG stragglers never starve the GPU!
    """
    q: queue.Queue[dict[str, Any] | None] = queue.Queue(maxsize=max(1, min(3, int(prefetch or 2))))
    need_224 = need_siglip or need_dino5
    max_workers = max(4, min(12, int(workers or 8)))

    def worker_fn(r: Any) -> tuple[Any, np.ndarray | None, tuple[np.ndarray, ...] | None, np.ndarray | None]:
        try:
            w_hint = int(r["width"]) if "width" in r.keys() else 0
            h_hint = int(r["height"]) if "height" in r.keys() else 0
        except Exception:
            w_hint = h_hint = 0
        rgb = _decode_fast_rgb_array(r["path"], w_hint, h_hint)
        if rgb is None:
            return r, None, None, None
        h, w = rgb.shape[:2]
        interp_g = cv2.INTER_AREA if max(h, w) > 224 else cv2.INTER_LINEAR
        g224 = cv2.resize(rgb, (224, 224), interpolation=interp_g) if need_224 else None
        dino5 = None
        if need_dino5 and g224 is not None:
            cw = max(16, int(w * 0.62))
            ch = max(16, int(h * 0.62))
            interp_t = cv2.INTER_AREA if max(cw, ch) > 224 else cv2.INTER_LINEAR
            t0 = cv2.resize(rgb[0:ch, 0:cw], (224, 224), interpolation=interp_t)
            t1 = cv2.resize(rgb[0:ch, max(0, w - cw) : w], (224, 224), interpolation=interp_t)
            t2 = cv2.resize(rgb[max(0, h - ch) : h, 0:cw], (224, 224), interpolation=interp_t)
            t3 = cv2.resize(rgb[max(0, h - ch) : h, max(0, w - cw) : w], (224, 224), interpolation=interp_t)
            dino5 = (g224, t0, t1, t2, t3)
        wd_u8 = _prepare_wd14_u8_bgr(rgb, wd14_size) if need_wd14 else None
        return r, g224, dino5, wd_u8

    def pack_batch(
        results: list[tuple[Any, np.ndarray | None, tuple[np.ndarray, ...] | None, np.ndarray | None]],
    ) -> dict[str, Any]:
        valid_rows: list[Any] = []
        corrupt_ids: list[int] = []
        g_list: list[np.ndarray] = []
        d5_list: list[np.ndarray] = []
        w_list: list[np.ndarray] = []

        for r, g224, dino5, wd_u8 in results:
            if (need_224 and g224 is None) or (need_wd14 and wd_u8 is None):
                corrupt_ids.append(int(r["id"]))
                continue
            valid_rows.append(r)
            if need_siglip and g224 is not None:
                g_list.append(g224)
            if need_dino5 and dino5 is not None:
                d5_list.extend(dino5)
            if need_wd14 and wd_u8 is not None:
                w_list.append(wd_u8)

        sig_tensor = None
        if need_siglip and g_list:
            g_u8 = np.stack(g_list, axis=0)  # (N, 224, 224, 3)
            g_list.clear()
            sig_f32 = np.transpose(g_u8, (0, 3, 1, 2)).astype(np.float32) * (1.0 / 127.5) - 1.0
            del g_u8
            sig_tensor = np.ascontiguousarray(sig_f32.astype(siglip_dtype, copy=False))
            del sig_f32

        dino5_tensor = None
        if need_dino5 and d5_list:
            d5_u8 = np.stack(d5_list, axis=0)  # (5N, 224, 224, 3)
            d5_list.clear()
            d5_f32 = (np.transpose(d5_u8, (0, 3, 1, 2)).astype(np.float32) - _DINO_MEAN_255) * _DINO_INV_STD_255
            del d5_u8
            dino5_tensor = np.ascontiguousarray(d5_f32.astype(dino_dtype, copy=False)).reshape(len(valid_rows), 5, 3, 224, 224)
            del d5_f32

        wd_tensor = None
        if need_wd14 and w_list:
            w_u8 = np.stack(w_list, axis=0)  # (N, 448, 448, 3) BGR
            w_list.clear()
            wd_tensor = np.ascontiguousarray(w_u8.astype(wd14_dtype, copy=False))
            del w_u8

        return {
            "rows": valid_rows,
            "corrupt_ids": corrupt_ids,
            "total_in_batch": len(results),
            "siglip": sig_tensor,
            "dino5": dino5_tensor,
            "wd14": wd_tensor,
        }

    def producer() -> None:
        prev_cv = cv2.getNumThreads()
        cv2.setNumThreads(1)
        try:
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                starts = list(range(0, len(rows), batch_size))
                # Keep at most 1 batch decoding ahead (instead of 2) so RAM stays bounded while GPU stays fed
                pending_futs: list[list[Any]] = []
                next_s_idx = 0

                def submit_next() -> bool:
                    nonlocal next_s_idx
                    if next_s_idx >= len(starts) or (stop_event and stop_event.is_set()):
                        return False
                    st = starts[next_s_idx]
                    next_s_idx += 1
                    chunk = rows[st : st + batch_size]
                    pending_futs.append([pool.submit(worker_fn, r) for r in chunk])
                    return True

                submit_next()

                while pending_futs:
                    if stop_event and stop_event.is_set():
                        for fl in pending_futs:
                            for f in fl:
                                f.cancel()
                        break
                    while pause_event and pause_event.is_set():
                        if stop_event and stop_event.is_set():
                            return
                        time.sleep(0.2)
                    cur_futs = pending_futs.pop(0)
                    results = [f.result() for f in cur_futs]
                    cur_futs.clear()
                    # Wait for queue space before launching next batch so decoded arrays don't pile up in RAM
                    packed = pack_batch(results)
                    results.clear()
                    submit_next()
                    while not (stop_event and stop_event.is_set()):
                        try:
                            q.put(packed, timeout=0.25)
                            break
                        except queue.Full:
                            continue
                    packed = {}
        finally:
            cv2.setNumThreads(prev_cv)
            while True:
                try:
                    q.put(None, timeout=0.25)
                    break
                except queue.Full:
                    if stop_event and stop_event.is_set():
                        try:
                            q.get_nowait()
                        except queue.Empty:
                            pass

    t = threading.Thread(target=producer, name="tensor-prefetch-producer", daemon=True)
    t.start()
    try:
        while True:
            item = q.get()
            if item is None:
                break
            if stop_event and stop_event.is_set():
                break
            yield item
    finally:
        while True:
            try:
                q.get_nowait()
            except queue.Empty:
                break
        t.join(timeout=2.0)


def preprocess_siglip_rgb(img: Image.Image, size: int = 224) -> np.ndarray:
    """Resize RGB image to (3, 224, 224) normalized to [-1, 1] for SigLIP 2."""
    resized = img.resize((size, size), Image.Resampling.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32) / 255.0
    arr = (arr - 0.5) / 0.5
    return np.transpose(arr, (2, 0, 1))


def preprocess_dino_rgb(img: Image.Image, size: int = 224) -> np.ndarray:
    """Resize RGB image to (3, 224, 224) ImageNet-normalized for DINOv2."""
    resized = img.resize((size, size), Image.Resampling.BICUBIC)
    arr = np.asarray(resized, dtype=np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    arr = (arr - mean) / std
    return np.transpose(arr, (2, 0, 1))


def extract_4_overlapping_tiles(img: Image.Image) -> list[Image.Image]:
    """
    Split image into 4 overlapping quadrants (each 62% x 62%) so objects near center
    or corners are captured cleanly without slicing targets in half.
    """
    w, h = img.size
    cw = max(16, int(w * 0.62))
    ch = max(16, int(h * 0.62))
    boxes = [
        (0, 0, cw, ch),                # 0: top-left
        (max(0, w - cw), 0, w, ch),    # 1: top-right
        (0, max(0, h - ch), cw, h),    # 2: bottom-left
        (max(0, w - cw), max(0, h - ch), w, h),  # 3: bottom-right
    ]
    return [img.crop(b) for b in boxes]


def preprocess_wd14_rgb(img: Image.Image, size: int = 448) -> np.ndarray:
    """
    Official SmilingWolf WD14 v3 preprocessing:
    pad to square with white (255,255,255) -> resize 448x448 -> RGB->BGR -> float32 NHWC (0..255).
    """
    w, h = img.size
    max_dim = max(w, h)
    canvas = Image.new("RGB", (max_dim, max_dim), (255, 255, 255))
    canvas.paste(img, ((max_dim - w) // 2, (max_dim - h) // 2))
    resized = canvas.resize((size, size), Image.Resampling.BICUBIC)
    arr = np.asarray(resized, dtype=np.float32)
    arr = arr[:, :, ::-1]  # RGB -> BGR
    return arr


class SigLIP2Engine:
    """Lightweight ONNX wrapper for SigLIP 2 vision + text encoding with independent GPU/CPU toggles."""

    def __init__(
        self,
        device: str = "auto",
        *,
        text_device: str | None = None,
        load_vision: bool = True,
        load_text: bool = False,
        vram_limit_gb: float = 2.0,
        max_batch: int = 32,
    ) -> None:
        self.mdir = MODELS_DIR / "siglip2"
        self.device = device
        self.text_device = text_device if text_device is not None else device
        self.max_batch = max(1, max_batch)
        self.vision_sess: ort.InferenceSession | None = None
        self.text_sess: ort.InferenceSession | None = None
        self.tokenizer: Tokenizer | None = None
        self.vision_in = ""
        self.vision_outs: list[str] = []
        self.vision_dtype: Any = np.float32
        self.text_in = ""
        self.text_outs: list[str] = []
        self.max_len = 64

        if load_vision:
            self.vision_sess = build_ort_session(
                self.mdir / "vision_model.onnx", device=device, vram_limit_gb=vram_limit_gb
            )
            self.vision_in = self.vision_sess.get_inputs()[0].name
            self.vision_outs = [o.name for o in self.vision_sess.get_outputs()]
            self.vision_dtype = (
                np.float16 if "float16" in self.vision_sess.get_inputs()[0].type else np.float32
            )
        if load_text:
            self._ensure_text()

    def _ensure_text(self) -> None:
        if self.text_sess is not None:
            return
        avail = ort.get_available_providers()
        has_gpu = ("CUDAExecutionProvider" in avail) or ("DmlExecutionProvider" in avail)
        want_gpu = (self.text_device in ("auto", "cuda", "dml")) and has_gpu
        if want_gpu:
            # Prefer GPU when enabled; fall back gracefully to CPU if VRAM is temporarily full.
            try:
                self.text_sess = build_ort_session(
                    self.mdir / "text_model.onnx", device=self.text_device, vram_limit_gb=1.0
                )
            except Exception:
                self.text_sess = build_ort_session(self.mdir / "text_model.onnx", device="cpu")
        else:
            # CPU mode with safety fallback to GPU if an FP16 graph still fails on CPU.
            try:
                self.text_sess = build_ort_session(self.mdir / "text_model.onnx", device="cpu")
            except Exception:
                if has_gpu:
                    self.text_sess = build_ort_session(
                        self.mdir / "text_model.onnx", device="auto", vram_limit_gb=1.0
                    )
                else:
                    raise
        self.tokenizer = Tokenizer.from_file(str(self.mdir / "tokenizer.json"))
        self.text_in = self.text_sess.get_inputs()[0].name
        self.text_outs = [o.name for o in self.text_sess.get_outputs()]
        shape = self.text_sess.get_inputs()[0].shape
        self.max_len = int(shape[1]) if len(shape) > 1 and isinstance(shape[1], int) else 64

    def _encode_vision_tensor_chunk(self, sub_arr: np.ndarray) -> np.ndarray:
        assert self.vision_sess is not None
        inp = sub_arr if sub_arr.dtype == self.vision_dtype else sub_arr.astype(self.vision_dtype, copy=False)
        outs = self.vision_sess.run(None, {self.vision_in: inp})
        emb = _extract_embedding_output(outs, self.vision_outs)
        norms = np.maximum(np.linalg.norm(emb, axis=-1, keepdims=True), 1e-8)
        return emb / norms

    def encode_tensor(self, batch_nchw: np.ndarray) -> np.ndarray:
        return _run_oom_safe_array(
            batch_nchw,
            lambda: self.max_batch,
            lambda v: setattr(self, "max_batch", v),
            self._encode_vision_tensor_chunk,
        )

    def _encode_vision_chunk(self, sub: list[Image.Image]) -> np.ndarray:
        batch = np.stack([preprocess_siglip_rgb(im) for im in sub], axis=0)
        return self._encode_vision_tensor_chunk(batch)

    def encode_images(self, pil_images: list[Image.Image]) -> np.ndarray:
        return _run_oom_safe(
            pil_images,
            lambda: self.max_batch,
            lambda v: setattr(self, "max_batch", v),
            self._encode_vision_chunk,
        )

    def encode_texts(self, texts: list[str]) -> np.ndarray:
        self._ensure_text()
        assert self.text_sess is not None and self.tokenizer is not None
        pad_id = self.tokenizer.token_to_id("<pad>")
        if pad_id is None:
            pad_id = self.tokenizer.token_to_id("</s>") or 1
        eos_id = self.tokenizer.token_to_id("</s>") or self.tokenizer.token_to_id("<eos>") or 1

        ids_batch = np.full((len(texts), self.max_len), pad_id, dtype=np.int64)
        for i, txt in enumerate(texts):
            enc = self.tokenizer.encode(txt.strip().lower())
            toks = enc.ids[: self.max_len - 1] + [eos_id]
            ids_batch[i, : len(toks)] = toks

        feed: dict[str, Any] = {self.text_in: ids_batch}
        for inp in self.text_sess.get_inputs()[1:]:
            if "mask" in inp.name.lower():
                feed[inp.name] = (ids_batch != pad_id).astype(np.int64)
        outs = self.text_sess.run(None, feed)
        emb = _extract_embedding_output(outs, self.text_outs)
        norms = np.maximum(np.linalg.norm(emb, axis=-1, keepdims=True), 1e-8)
        return emb / norms

    def close(self) -> None:
        self.vision_sess = None
        self.text_sess = None
        self.tokenizer = None
        gc.collect()


class DINOv2Engine:
    """Lightweight ONNX wrapper for DINOv2 global + 1+4 local tile encoding."""

    def __init__(self, device: str = "auto", *, vram_limit_gb: float = 2.5, max_batch: int = 128) -> None:
        mdir = MODELS_DIR / "dinov2"
        self.max_batch = max(1, max_batch)
        self.sess = build_ort_session(mdir / "model.onnx", device=device, vram_limit_gb=vram_limit_gb)
        self.in_name = self.sess.get_inputs()[0].name
        self.out_names = [o.name for o in self.sess.get_outputs()]
        self.input_dtype: Any = np.float16 if "float16" in self.sess.get_inputs()[0].type else np.float32

    def _encode_tensor_chunk(self, sub_arr: np.ndarray) -> np.ndarray:
        inp = sub_arr if sub_arr.dtype == self.input_dtype else sub_arr.astype(self.input_dtype, copy=False)
        outs = self.sess.run(None, {self.in_name: inp})
        emb = _extract_embedding_output(outs, self.out_names)
        norms = np.maximum(np.linalg.norm(emb, axis=-1, keepdims=True), 1e-8)
        return emb / norms

    def encode_tensor(self, batch_nchw: np.ndarray) -> np.ndarray:
        return _run_oom_safe_array(
            batch_nchw,
            lambda: self.max_batch,
            lambda v: setattr(self, "max_batch", v),
            self._encode_tensor_chunk,
        )

    def _encode_chunk(self, sub: list[Image.Image]) -> np.ndarray:
        batch = np.stack([preprocess_dino_rgb(im) for im in sub], axis=0)
        return self._encode_tensor_chunk(batch)

    def encode_images(self, pil_images: list[Image.Image]) -> np.ndarray:
        return _run_oom_safe(
            pil_images,
            lambda: self.max_batch,
            lambda v: setattr(self, "max_batch", v),
            self._encode_chunk,
        )

    def close(self) -> None:
        if getattr(self, "sess", None) is not None:
            self.sess = None  # type: ignore[assignment]
        gc.collect()


class WD14TaggerEngine:
    """WD14 SwinV2 v3 ONNX tagger: 10,000+ tags + characters + native 4-level NSFW ratings.
    Caps micro-batch at 8 by default because 448x448 FP32 SwinV2 attention activations are ~40MB/image.
    """

    def __init__(self, device: str = "auto", *, vram_limit_gb: float = 3.2, max_batch: int = 16) -> None:
        mdir = MODELS_DIR / "wd14_v3"
        self.max_batch = max(1, max_batch)
        self.sess = build_ort_session(mdir / "model.onnx", device=device, vram_limit_gb=vram_limit_gb)
        self.in_name = self.sess.get_inputs()[0].name
        self.input_dtype: Any = np.float16 if "float16" in self.sess.get_inputs()[0].type else np.float32
        in_shape = self.sess.get_inputs()[0].shape
        self.img_size = int(in_shape[1]) if len(in_shape) == 4 and isinstance(in_shape[1], int) else 448

        self.tag_names: list[str] = []
        self.tag_cats: list[int] = []  # 9=rating, 0=general, 4=character
        with (mdir / "selected_tags.csv").open("r", encoding="utf-8") as fp:
            reader = csv.DictReader(fp)
            for row in reader:
                self.tag_names.append(row["name"].strip())
                self.tag_cats.append(int(row["category"]))

        self.rating_indices = [i for i, c in enumerate(self.tag_cats) if c == 9]
        self.general_indices = [i for i, c in enumerate(self.tag_cats) if c == 0]
        self.char_indices = [i for i, c in enumerate(self.tag_cats) if c == 4]

    def _run_tensor_chunk(self, sub_arr: np.ndarray) -> np.ndarray:
        inp = sub_arr if sub_arr.dtype == self.input_dtype else sub_arr.astype(self.input_dtype, copy=False)
        return self.sess.run(None, {self.in_name: inp})[0].astype(np.float32)

    def _run_chunk(self, sub: list[Image.Image]) -> np.ndarray:
        batch = np.stack([preprocess_wd14_rgb(im, self.img_size) for im in sub], axis=0)
        return self._run_tensor_chunk(batch)

    def _decode_probs(
        self,
        probs: np.ndarray,
        general_thresh: float = 0.35,
        char_thresh: float = 0.75,
        max_tags: int = 35,
    ) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        for row in probs:
            ratings = {self.tag_names[i]: float(row[i]) for i in self.rating_indices}
            best_rating = max(ratings.items(), key=lambda x: x[1])[0] if ratings else "general"
            nsfw_score = float(
                ratings.get("explicit", 0.0)
                + 0.75 * ratings.get("questionable", 0.0)
                + 0.30 * ratings.get("sensitive", 0.0)
            )
            nsfw_score = min(1.0, max(0.0, nsfw_score))

            tags: list[tuple[str, str, str, float]] = []
            char_hits = [(i, float(row[i])) for i in self.char_indices if row[i] >= char_thresh]
            char_hits.sort(key=lambda x: x[1], reverse=True)
            for idx, sc in char_hits[:5]:
                tname = self.tag_names[idx]
                tags.append((f"char:{tname}", f"角色:{translate_wd14_tag(tname)}", "char", sc))

            gen_hits = [(i, float(row[i])) for i in self.general_indices if row[i] >= general_thresh]
            gen_hits.sort(key=lambda x: x[1], reverse=True)
            for idx, sc in gen_hits[:max_tags]:
                tname = self.tag_names[idx]
                tags.append((f"wd14:{tname}", translate_wd14_tag(tname), "wd14", sc))

            results.append(
                {
                    "rating": best_rating,
                    "nsfw_score": round(nsfw_score, 4),
                    "ratings_map": ratings,
                    "tags": tags,
                }
            )
        return results

    def predict_tensor(
        self,
        batch_nhwc: np.ndarray,
        general_thresh: float = 0.35,
        char_thresh: float = 0.75,
        max_tags: int = 35,
    ) -> list[dict[str, Any]]:
        probs = _run_oom_safe_array(
            batch_nhwc,
            lambda: self.max_batch,
            lambda v: setattr(self, "max_batch", v),
            self._run_tensor_chunk,
        )
        return self._decode_probs(probs, general_thresh=general_thresh, char_thresh=char_thresh, max_tags=max_tags)

    def predict_batch(
        self,
        pil_images: list[Image.Image],
        general_thresh: float = 0.35,
        char_thresh: float = 0.75,
        max_tags: int = 35,
    ) -> list[dict[str, Any]]:
        probs = _run_oom_safe(
            pil_images,
            lambda: self.max_batch,
            lambda v: setattr(self, "max_batch", v),
            self._run_chunk,
        )
        return self._decode_probs(probs, general_thresh=general_thresh, char_thresh=char_thresh, max_tags=max_tags)

    def close(self) -> None:
        if getattr(self, "sess", None) is not None:
            self.sess = None  # type: ignore[assignment]
        gc.collect()


class NSFW3DEngine:
    """Dedicated realistic/3D NSFW classifier (Falconsai ViT ONNX)."""

    def __init__(self, device: str = "auto", *, vram_limit_gb: float = 1.8, max_batch: int = 64) -> None:
        mdir = MODELS_DIR / "nsfw_3d"
        self.max_batch = max(1, max_batch)
        self.sess = build_ort_session(mdir / "model.onnx", device=device, vram_limit_gb=vram_limit_gb)
        self.in_name = self.sess.get_inputs()[0].name
        self.input_dtype: Any = np.float16 if "float16" in self.sess.get_inputs()[0].type else np.float32
        self.nsfw_idx = 1
        cfg_path = mdir / "config.json"
        if cfg_path.exists():
            try:
                c = json.loads(cfg_path.read_text(encoding="utf-8"))
                id2label = c.get("id2label", {})
                for k, v in id2label.items():
                    if "nsfw" in str(v).lower():
                        self.nsfw_idx = int(k)
            except Exception:
                pass

    def _run_tensor_chunk(self, sub_arr: np.ndarray) -> np.ndarray:
        inp = sub_arr if sub_arr.dtype == self.input_dtype else sub_arr.astype(self.input_dtype, copy=False)
        return self.sess.run(None, {self.in_name: inp})[0].astype(np.float32)

    def _run_chunk(self, sub: list[Image.Image]) -> np.ndarray:
        batch = np.stack([preprocess_siglip_rgb(im, 224) for im in sub], axis=0)
        return self._run_tensor_chunk(batch)

    def _decode_logits(self, logits: np.ndarray) -> list[tuple[str, float]]:
        ex = np.exp(logits - logits.max(axis=-1, keepdims=True))
        probs = ex / np.maximum(ex.sum(axis=-1, keepdims=True), 1e-8)

        out: list[tuple[str, float]] = []
        for p in probs:
            score = float(p[self.nsfw_idx]) if len(p) > self.nsfw_idx else float(p[-1])
            if score >= 0.88:
                rating = "explicit"
            elif score >= 0.65:
                rating = "questionable"
            elif score >= 0.42:
                rating = "sensitive"
            else:
                rating = "general"
            out.append((rating, round(score, 4)))
        return out

    def predict_tensor(self, batch_nchw: np.ndarray) -> list[tuple[str, float]]:
        logits = _run_oom_safe_array(
            batch_nchw,
            lambda: self.max_batch,
            lambda v: setattr(self, "max_batch", v),
            self._run_tensor_chunk,
        )
        return self._decode_logits(logits)

    def predict_batch(self, pil_images: list[Image.Image]) -> list[tuple[str, float]]:
        logits = _run_oom_safe(
            pil_images,
            lambda: self.max_batch,
            lambda v: setattr(self, "max_batch", v),
            self._run_chunk,
        )
        return self._decode_logits(logits)

    def close(self) -> None:
        if getattr(self, "sess", None) is not None:
            self.sess = None  # type: ignore[assignment]
        gc.collect()


# =====================================================================
# High-Level Pipeline Runners (Checkpointable, Thermal-Safe, Pausable)
# =====================================================================

def run_embed_pipeline(
    db: Database,
    vectors: VectorStore,
    cfg: AppConfig,
    *,
    stop_event: threading.Event | None = None,
    pause_event: threading.Event | None = None,
    on_progress: ProgressCallback | None = None,
) -> dict[str, Any]:
    """Extract SigLIP 2 global + DINOv2 global & 1+4 local tiles for all unembedded images."""
    if not is_model_ready("siglip2"):
        raise RuntimeError("请先在「模型管理」下载 SigLIP 2 Base (ONNX) 模型")

    has_dino = is_model_ready("dinov2")
    with db.read() as conn:
        pending = conn.execute(
            """
            SELECT id, path, width, height FROM images
            WHERE corrupted = 0 AND (stage_flags & ?) = 0
            ORDER BY id ASC
            """,
            (STAGE_EMBEDDED,),
        ).fetchall()

    total = len(pending)
    if total == 0:
        # Still refresh zero-shot tags if vectors exist
        if vectors.count > 0:
            run_siglip_zero_shot_tagging(db, vectors, cfg, on_progress=on_progress)
        return {"embedded": 0, "message": "所有图片均已完成特征提取"}

    if on_progress:
        on_progress({"stage": "embed", "message": "正在加载 SigLIP 2 + DINOv2 ONNX 模型...", "done": 0, "total": total})

    bs = max(16, int(cfg.batch_size_embed))
    siglip = SigLIP2Engine(
        device=resolve_engine_device(cfg, cfg.siglip_vision_use_gpu),
        text_device=resolve_engine_device(cfg, cfg.siglip_text_use_gpu),
        vram_limit_gb=3.5,
        max_batch=max(64, min(128, bs)),
    )
    dino = (
        DINOv2Engine(
            device=resolve_engine_device(cfg, cfg.dinov2_use_gpu),
            vram_limit_gb=2.5,
            max_batch=128,
        )
        if has_dino
        else None
    )
    dev_tag = session_device_label(siglip.vision_sess)
    if dino is not None:
        dino_dev = session_device_label(dino.sess)
        if dino_dev != dev_tag:
            dev_tag = f"SigLIP:{dev_tag}/DINO:{dino_dev}"

    done = 0
    batch_idx = 0
    t0 = time.time()

    try:
        for batch in _iter_prefetched_tensors(
            pending,
            bs,
            cfg.scan_workers,
            need_siglip=True,
            siglip_dtype=siglip.vision_dtype,
            need_dino5=(dino is not None),
            dino_dtype=(dino.input_dtype if dino is not None else np.float16),
            stop_event=stop_event,
            pause_event=pause_event,
            prefetch=2,
        ):
            if stop_event and stop_event.is_set():
                break
            while pause_event and pause_event.is_set():
                if stop_event and stop_event.is_set():
                    break
                time.sleep(0.25)

            corrupt_ids = batch["corrupt_ids"]
            if corrupt_ids:
                with db.write() as conn:
                    conn.executemany("UPDATE images SET corrupted=1 WHERE id=?", [(i,) for i in corrupt_ids])

            valid_rows = batch["rows"]
            if valid_rows and batch["siglip"] is not None:
                valid_ids = [int(r["id"]) for r in valid_rows]
                sig_vecs = siglip.encode_tensor(batch["siglip"])
                dino_vecs = None
                tile_vecs = None
                if dino is not None and batch["dino5"] is not None:
                    # Run global + 4 tiles together in one contiguous (5*N, 3, 224, 224) GPU pass!
                    flat_dino = batch["dino5"].reshape(-1, 3, 224, 224)
                    all_dino = dino.encode_tensor(flat_dino).reshape(len(valid_ids), 5, -1)
                    dino_vecs = all_dino[:, 0, :]
                    tile_vecs = all_dino[:, 1:, :]
                    vectors.ensure_dims(sig_vecs.shape[1], dino_vecs.shape[1])
                else:
                    vectors.ensure_dims(sig_vecs.shape[1], vectors.dino_dim)

                batch_idx += 1
                assigned = vectors.append_batch(
                    valid_ids,
                    sig_vecs,
                    dino_vecs,
                    tile_vecs,
                    flush_disk=(batch_idx % 16 == 0),
                )
                with db.write() as conn:
                    conn.executemany(
                        "UPDATE images SET embedding_idx=?, stage_flags=stage_flags | ? WHERE id=?",
                        [(eidx, STAGE_EMBEDDED, iid) for iid, eidx in zip(valid_ids, assigned)],
                    )

            done += batch["total_in_batch"]
            batch.clear()
            if batch_idx > 0 and batch_idx % 24 == 0:
                trim_process_memory(db, trim_working_set=(batch_idx % 96 == 0))
            if on_progress:
                spd = done / max(0.05, time.time() - t0)
                on_progress(
                    {
                        "stage": "embed",
                        "message": f"[{dev_tag}] 极速提取 SigLIP2{' + DINOv2(1+4切片)' if has_dino else ''} ({done}/{total})",
                        "done": done,
                        "total": total,
                        "speed": round(spd, 1),
                    }
                )
            if cfg.thermal_throttle_ms > 0:
                time.sleep(cfg.thermal_throttle_ms / 1000.0)
    finally:
        vectors.flush_and_save()
        siglip.close()
        if dino is not None:
            dino.close()
        del pending
        trim_process_memory(db, trim_working_set=True)

    # Immediately run sub-second zero-shot tagging & aesthetic scoring
    tag_stats = {}
    if not (stop_event and stop_event.is_set()) and vectors.count > 0:
        tag_stats = run_siglip_zero_shot_tagging(db, vectors, cfg, on_progress=on_progress)

    return {"embedded": done, "elapsed_sec": round(time.time() - t0, 2), "tagging": tag_stats}


def run_siglip_zero_shot_tagging(
    db: Database,
    vectors: VectorStore,
    cfg: AppConfig,
    *,
    custom_prompts: list[tuple[str, str, str, str]] | None = None,
    on_progress: ProgressCallback | None = None,
) -> dict[str, Any]:
    """
    Ultra-fast matrix-dot classification, multi-tag assignment, aesthetic scoring,
    and baseline NSFW estimation across the entire vector library (< 1s for 500k images).
    """
    if not is_model_ready("siglip2") or vectors.count == 0:
        return {"tagged": 0}

    if on_progress:
        on_progress({"stage": "zeroshot", "message": "正在用 SigLIP 2 矩阵点积给全库打分类/多维中文Tag/美学分...", "done": 0, "total": vectors.count})

    text_dev = resolve_engine_device(cfg, cfg.siglip_text_use_gpu)
    siglip = SigLIP2Engine(device=text_dev, text_device=text_dev, load_vision=False, load_text=True)
    try:
        cat_vecs = siglip.encode_texts([c[2] for c in CATEGORY_DEFS])
        tag_bank = custom_prompts if custom_prompts else SIGLIP_TAG_BANK
        tag_vecs = siglip.encode_texts([t[3] for t in tag_bank])
        aes_pos = siglip.encode_texts(AESTHETIC_POS_PROMPTS).mean(axis=0, keepdims=True)
        aes_neg = siglip.encode_texts(AESTHETIC_NEG_PROMPTS).mean(axis=0, keepdims=True)

        nsfw_keys = ["general", "sensitive", "questionable", "explicit"]
        nsfw_vecs = np.stack(
            [siglip.encode_texts(NSFW_PROMPT_ANCHORS[k]).mean(axis=0) for k in nsfw_keys],
            axis=0,
        )
    finally:
        siglip.close()

    # Ensure tags in SQLite
    tag_defs = [(f"cat:{c[0]}", c[1], "cat") for c in CATEGORY_DEFS] + [
        (t[0], t[1], t[2]) for t in tag_bank
    ]
    tag_defs.extend(
        [
            ("quality:high_aesthetic", "高美观度精选", "quality"),
            ("rating:general", "尺度:全年龄", "rating"),
            ("rating:sensitive", "尺度:微擦边", "rating"),
            ("rating:questionable", "尺度:高擦边(R15)", "rating"),
            ("rating:explicit", "尺度:明确NSFW(R18)", "rating"),
        ]
    )
    tag_map = db.ensure_tags(tag_defs)

    # Read current flags/categories & manual NSFW/Category locks so we never overwrite human corrections
    manual_nsfw_ids = db.get_manual_nsfw_ids()
    manual_cat_ids = db.get_manual_category_ids()
    ad_idx = next((idx for idx, c in enumerate(CATEGORY_DEFS) if c[0] == "ad_promo"), -1)
    with db.read() as conn:
        meta_map = {
            int(r["id"]): (
                r["primary_category"],
                int(r["is_animated"]),
                int(r["stage_flags"]),
                float(r["sharpness"]),
                int(r["width"]),
                int(r["height"]),
            )
            for r in conn.execute(
                "SELECT id, primary_category, is_animated, stage_flags, sharpness, width, height FROM images WHERE embedding_idx >= 0"
            ).fetchall()
        }

    total = vectors.count
    chunk_size = 16384
    tagged_count = 0

    for start in range(0, total, chunk_size):
        end = min(start + chunk_size, total)
        ids, cat_scores = vectors.score_siglip_matrix(cat_vecs, start, end)
        _, tag_scores = vectors.score_siglip_matrix(tag_vecs, start, end)
        _, pos_s = vectors.score_siglip_matrix(aes_pos, start, end)
        _, neg_s = vectors.score_siglip_matrix(aes_neg, start, end)
        _, nsfw_s = vectors.score_siglip_matrix(nsfw_vecs, start, end)

        img_updates: list[tuple[str, float, str, float, str, int]] = []
        tag_rows: list[tuple[int, int, float, str]] = []

        for i in range(len(ids)):
            img_id = int(ids[i])
            meta = meta_map.get(img_id)
            if meta is None:
                continue
            cur_cat, is_anim, flags, sharpness, w, h = meta

            # 1. Category (preserve human manual labels, tiny_junk & animated GIF meme)
            if img_id in manual_cat_ids:
                new_cat = cur_cat
            elif cur_cat == "junk_tiny":
                new_cat = "junk_tiny"
            elif is_anim:
                new_cat = "meme"
            else:
                row_cs = cat_scores[i]
                order_ci = np.argsort(row_cs)[::-1]
                best_ci = int(order_ci[0])
                # Require ad_promo to beat runner-up by a slight margin so normal food/gadget/street photos aren't mislabeled as ads
                if best_ci == ad_idx and len(order_ci) > 1:
                    second_ci = int(order_ci[1])
                    if float(row_cs[best_ci] - row_cs[second_ci]) < 0.008:
                        best_ci = second_ci
                new_cat = CATEGORY_DEFS[best_ci][0]
                tag_rows.append((img_id, tag_map[f"cat:{new_cat}"], float(row_cs[best_ci]), "siglip"))

            # 2. Top multi-tags (relative z-score / top-k above threshold)
            row_ts = tag_scores[i]
            top_ti = np.argsort(row_ts)[::-1][:6]
            mean_t = float(row_ts.mean())
            std_t = max(float(row_ts.std()), 0.015)
            for ti in top_ti:
                sc = float(row_ts[ti])
                if sc >= mean_t + 1.15 * std_t and sc > 0.04:
                    tname = tag_bank[int(ti)][0]
                    conf = min(0.99, max(0.35, (sc - mean_t) / (3.5 * std_t)))
                    tag_rows.append((img_id, tag_map[tname], round(conf, 3), "siglip"))

            # 3. Aesthetic Score (SigLIP pos-neg contrast + sharpness + resolution)
            diff = float(pos_s[i, 0] - neg_s[i, 0])
            # Typical SigLIP cosine diff lies in [-0.08, +0.08]
            sem_aes = min(100.0, max(0.0, 50.0 + diff * 550.0))
            res_factor = min(100.0, (min(w, h) / 1080.0) * 100.0)
            aes = round(min(100.0, max(0.0, 0.65 * sem_aes + 0.20 * sharpness + 0.15 * res_factor)), 2)
            if aes >= 74.0 and min(w, h) >= 600:
                tag_rows.append((img_id, tag_map["quality:high_aesthetic"], round(aes / 100.0, 3), "siglip"))

            # 4. Baseline NSFW estimation (ONLY if not already scored by dedicated WD14/NSFW3D or manually labeled)
            has_dedicated_nsfw = bool(flags & (STAGE_WD14 | STAGE_NSFW3D)) or (img_id in manual_nsfw_ids)
            if not has_dedicated_nsfw:
                ns_row = nsfw_s[i]
                ex = np.exp((ns_row - ns_row.max()) * 25.0)
                probs = ex / np.maximum(ex.sum(), 1e-8)
                best_ni = int(np.argmax(probs))
                nsfw_rating = nsfw_keys[best_ni]
                nsfw_score = round(float(probs[3] + 0.7 * probs[2] + 0.25 * probs[1]), 4)
                nsfw_medium = (
                    "2d_anime"
                    if new_cat == "anime_art"
                    else ("2.5d_cg" if new_cat == "cg_3d" else ("3d_photo" if new_cat == "photo" else "none"))
                )
                if nsfw_rating == "general":
                    nsfw_medium = "none"
                tag_rows.append((img_id, tag_map[f"rating:{nsfw_rating}"], round(float(probs[best_ni]), 3), "siglip"))
                img_updates.append((new_cat, aes, nsfw_rating, nsfw_score, nsfw_medium, img_id))
            else:
                img_updates.append((new_cat, aes, "", -1.0, "", img_id))
            tagged_count += 1

        with db.write() as conn:
            for new_cat, aes, nr, ns, nm, img_id in img_updates:
                if ns >= 0:
                    conn.execute(
                        """
                        UPDATE images
                        SET primary_category=?, aesthetic_score=?, nsfw_rating=?, nsfw_score=?, nsfw_medium=?
                        WHERE id=?
                        """,
                        (new_cat, aes, nr, ns, nm, img_id),
                    )
                else:
                    conn.execute(
                        "UPDATE images SET primary_category=?, aesthetic_score=? WHERE id=?",
                        (new_cat, aes, img_id),
                    )
        if tag_rows:
            db.upsert_image_tags(tag_rows)
        del ids, cat_scores, tag_scores, pos_s, neg_s, nsfw_s, img_updates, tag_rows

        if on_progress:
            on_progress({"stage": "zeroshot", "message": f"已完成零样本多标签与美学打分 ({end}/{total})", "done": end, "total": total})

    meta_map.clear()
    trim_process_memory(db, trim_working_set=True)
    return {"tagged": tagged_count}


def run_wd14_pipeline(
    db: Database,
    cfg: AppConfig,
    *,
    scope: str = "anime_and_art",  # anime_and_art | all_non_junk
    stop_event: threading.Event | None = None,
    pause_event: threading.Event | None = None,
    on_progress: ProgressCallback | None = None,
) -> dict[str, Any]:
    """Run WD14 SwinV2 v3 ONNX tagger for 10,000+ granular tags & native 4-level NSFW rating."""
    if not is_model_ready("wd14_v3"):
        raise RuntimeError("请先在「模型管理」下载 WD14 SwinV2 Tagger v3 (ONNX) 模型")

    where = "corrupted = 0 AND (stage_flags & ?) = 0"
    if scope == "anime_and_art":
        where += " AND primary_category IN ('anime_art', 'cg_3d', 'game', 'uncategorized')"
    else:
        where += " AND primary_category != 'junk_tiny'"

    with db.read() as conn:
        pending = conn.execute(
            f"SELECT id, path, primary_category, width, height FROM images WHERE {where} ORDER BY id ASC",
            (STAGE_WD14,),
        ).fetchall()

    total = len(pending)
    if total == 0:
        return {"processed": 0, "message": "目标范围内图片已完成 WD14 精细打标"}

    engine = WD14TaggerEngine(device=resolve_engine_device(cfg, cfg.wd14_use_gpu))
    dev_tag = session_device_label(engine.sess)
    bs = max(8, cfg.batch_size_tagger)
    done = 0
    wd_batch_idx = 0
    t0 = time.time()

    rating_defs = [
        ("rating:general", "尺度:全年龄", "rating"),
        ("rating:sensitive", "尺度:微擦边", "rating"),
        ("rating:questionable", "尺度:高擦边(R15)", "rating"),
        ("rating:explicit", "尺度:明确NSFW(R18)", "rating"),
        ("nsfw:2d_anime", "NSFW:二次元插画", "nsfw"),
        ("nsfw:2.5d_cg", "NSFW:3D/CG渲染", "nsfw"),
        ("nsfw:3d_photo", "NSFW:三次元实拍", "nsfw"),
    ]
    base_tmap = db.ensure_tags(rating_defs)
    manual_nsfw_ids = db.get_manual_nsfw_ids()

    try:
        for batch in _iter_prefetched_tensors(
            pending,
            bs,
            cfg.scan_workers,
            need_wd14=True,
            wd14_size=engine.img_size,
            wd14_dtype=engine.input_dtype,
            stop_event=stop_event,
            pause_event=pause_event,
            prefetch=2,
        ):
            if stop_event and stop_event.is_set():
                break
            while pause_event and pause_event.is_set():
                if stop_event and stop_event.is_set():
                    break
                time.sleep(0.25)

            valid = [(int(r["id"]), r["primary_category"]) for r in batch["rows"]]
            if valid and batch["wd14"] is not None:
                preds = engine.predict_tensor(batch["wd14"])
                new_tag_defs: dict[str, tuple[str, str, str]] = {}
                for p in preds:
                    for tname, zh, ns, _ in p["tags"]:
                        new_tag_defs[tname] = (tname, zh, ns)
                tmap = {**base_tmap, **db.ensure_tags(list(new_tag_defs.values()))}

                tag_rows: list[tuple[int, int, float, str]] = []
                with db.write() as conn:
                    for (iid, cat), p in zip(valid, preds):
                        rating = p["rating"]
                        nscore = p["nsfw_score"]
                        has_3d_tag = any(t[0] in ("wd14:3d", "wd14:realistic", "wd14:photorealistic") for t in p["tags"])
                        if rating == "general":
                            medium = "none"
                        elif cat == "photo":
                            medium = "3d_photo"
                        elif cat == "cg_3d" or has_3d_tag:
                            medium = "2.5d_cg"
                        else:
                            medium = "2d_anime"

                        if iid in manual_nsfw_ids:
                            conn.execute(
                                "UPDATE images SET stage_flags=stage_flags | ? WHERE id=?",
                                (STAGE_WD14, iid),
                            )
                        else:
                            conn.execute(
                                """
                                UPDATE images
                                SET nsfw_rating=?, nsfw_score=?, nsfw_medium=?, stage_flags=stage_flags | ?
                                WHERE id=?
                                """,
                                (rating, nscore, medium, STAGE_WD14, iid),
                            )
                            conn.execute(
                                "DELETE FROM image_tags WHERE image_id=? AND source='siglip' AND tag_id IN (SELECT id FROM tags WHERE namespace='rating')",
                                (iid,),
                            )
                            tag_rows.append((iid, tmap[f"rating:{rating}"], p["ratings_map"].get(rating, 0.9), "wd14"))
                            if medium != "none" and f"nsfw:{medium}" in tmap:
                                tag_rows.append((iid, tmap[f"nsfw:{medium}"], max(0.7, nscore), "wd14"))
                        for tname, _, _, sc in p["tags"]:
                            tid = tmap.get(tname)
                            if tid is not None:
                                tag_rows.append((iid, tid, round(sc, 3), "wd14"))

                if tag_rows:
                    db.upsert_image_tags(tag_rows)

            done += batch["total_in_batch"]
            batch.clear()
            wd_batch_idx += 1
            if wd_batch_idx % 24 == 0:
                trim_process_memory(db, trim_working_set=(wd_batch_idx % 96 == 0))
            if on_progress:
                spd = done / max(0.05, time.time() - t0)
                on_progress(
                    {
                        "stage": "wd14",
                        "message": f"[{dev_tag}] 正在运行 WD14 v3 万级打标 ({done}/{total})",
                        "done": done,
                        "total": total,
                        "speed": round(spd, 1),
                    }
                )
            if cfg.thermal_throttle_ms > 0:
                time.sleep(cfg.thermal_throttle_ms / 1000.0)
    finally:
        engine.close()
        del pending
        trim_process_memory(db, trim_working_set=True)

    return {"processed": done, "elapsed_sec": round(time.time() - t0, 2)}


def run_nsfw3d_pipeline(
    db: Database,
    cfg: AppConfig,
    *,
    scope: str = "photos_and_3d",
    stop_event: threading.Event | None = None,
    pause_event: threading.Event | None = None,
    on_progress: ProgressCallback | None = None,
) -> dict[str, Any]:
    """Run dedicated realistic/3D NSFW classifier on real photos & 3D renders."""
    if not is_model_ready("nsfw_3d"):
        raise RuntimeError("请先在「模型管理」下载 3D/实拍 NSFW 分级器 (ONNX) 模型")

    where = "corrupted = 0 AND (stage_flags & ?) = 0"
    if scope == "photos_and_3d":
        where += " AND primary_category IN ('photo', 'cg_3d', 'uncategorized')"
    else:
        where += " AND primary_category != 'junk_tiny'"

    with db.read() as conn:
        pending = conn.execute(
            f"SELECT id, path, primary_category, width, height FROM images WHERE {where} ORDER BY id ASC",
            (STAGE_NSFW3D,),
        ).fetchall()

    total = len(pending)
    if total == 0:
        return {"processed": 0, "message": "实拍/3D 图片均已完成分级"}

    engine = NSFW3DEngine(device=resolve_engine_device(cfg, cfg.nsfw3d_use_gpu))
    dev_tag = session_device_label(engine.sess)
    tmap = db.ensure_tags(
        [
            ("rating:general", "尺度:全年龄", "rating"),
            ("rating:sensitive", "尺度:微擦边", "rating"),
            ("rating:questionable", "尺度:高擦边(R15)", "rating"),
            ("rating:explicit", "尺度:明确NSFW(R18)", "rating"),
            ("nsfw:3d_photo", "NSFW:三次元实拍", "nsfw"),
            ("nsfw:2.5d_cg", "NSFW:3D/CG渲染", "nsfw"),
        ]
    )

    bs = max(16, cfg.batch_size_tagger)
    manual_nsfw_ids = db.get_manual_nsfw_ids()
    done = 0
    n3d_batch_idx = 0
    t0 = time.time()
    try:
        for batch in _iter_prefetched_tensors(
            pending,
            bs,
            cfg.scan_workers,
            need_siglip=True,
            siglip_dtype=engine.input_dtype,
            stop_event=stop_event,
            pause_event=pause_event,
            prefetch=2,
        ):
            if stop_event and stop_event.is_set():
                break
            while pause_event and pause_event.is_set():
                if stop_event and stop_event.is_set():
                    break
                time.sleep(0.25)

            valid = [(int(r["id"]), r["primary_category"]) for r in batch["rows"]]
            if valid and batch["siglip"] is not None:
                preds = engine.predict_tensor(batch["siglip"])
                tag_rows: list[tuple[int, int, float, str]] = []
                with db.write() as conn:
                    for (iid, cat), (rating, score) in zip(valid, preds):
                        if iid in manual_nsfw_ids:
                            conn.execute("UPDATE images SET stage_flags=stage_flags | ? WHERE id=?", (STAGE_NSFW3D, iid))
                            continue
                        medium = "none" if rating == "general" else ("2.5d_cg" if cat == "cg_3d" else "3d_photo")
                        conn.execute(
                            """
                            UPDATE images
                            SET nsfw_rating=?, nsfw_score=?, nsfw_medium=?, stage_flags=stage_flags | ?
                            WHERE id=?
                            """,
                            (rating, score, medium, STAGE_NSFW3D, iid),
                        )
                        tag_rows.append((iid, tmap[f"rating:{rating}"], max(0.5, score), "nsfw3d"))
                        if medium != "none" and f"nsfw:{medium}" in tmap:
                            tag_rows.append((iid, tmap[f"nsfw:{medium}"], max(0.6, score), "nsfw3d"))
                if tag_rows:
                    db.upsert_image_tags(tag_rows)
            done += batch["total_in_batch"]
            batch.clear()
            n3d_batch_idx += 1
            if n3d_batch_idx % 24 == 0:
                trim_process_memory(db, trim_working_set=(n3d_batch_idx % 96 == 0))
            if on_progress:
                spd = done / max(0.05, time.time() - t0)
                on_progress(
                    {
                        "stage": "nsfw3d",
                        "message": f"[{dev_tag}] 正在运行三次元 NSFW 分级 ({done}/{total})",
                        "done": done,
                        "total": total,
                        "speed": round(spd, 1),
                    }
                )
    finally:
        engine.close()
        del pending
        trim_process_memory(db, trim_working_set=True)

    return {"processed": done, "elapsed_sec": round(time.time() - t0, 2)}


def run_fused_ai_pipeline(
    db: Database,
    vectors: VectorStore,
    cfg: AppConfig,
    *,
    enable_embed: bool = True,
    enable_wd14: bool = True,
    enable_nsfw3d: bool = True,
    enable_cluster: bool = True,
    enable_ocr: bool = False,
    skip_junk_tiny: bool = True,
    stop_event: threading.Event | None = None,
    pause_event: threading.Event | None = None,
    on_progress: ProgressCallback | None = None,
) -> dict[str, Any]:
    """
    One-Pass Fused GPU Pipeline tuned for 8GB NVIDIA GPU + 48GB RAM + SSD:
      - Decodes each image ONCE via multi-core CPU async prefetch queue
      - Feeds the decoded batch directly through all ready enabled ONNX models in VRAM (~3.8-5GB total)
        (SigLIP 2 + DINOv2 1+4 tiles + WD14 v3 10k tags + 3D NSFW)
      - Respects each engine's independent GPU/CPU switch
      - Auto-triggers sub-second zero-shot Chinese tagging + aesthetic scoring + visual clustering + optional OCR!
    """
    use_siglip = enable_embed and is_model_ready("siglip2")
    use_dino = enable_embed and is_model_ready("dinov2")
    use_wd14 = enable_wd14 and is_model_ready("wd14_v3")
    use_nsfw3d = enable_nsfw3d and is_model_ready("nsfw_3d")
    use_ocr = enable_ocr and is_model_ready("rapidocr")

    if not any((use_siglip, use_wd14, use_nsfw3d, use_ocr)):
        raise RuntimeError("没有已下载的可用模型，请先在「模型管理中心」一键下载至少一个模型")

    req_mask = 0
    if use_siglip:
        req_mask |= STAGE_EMBEDDED
    if use_wd14:
        req_mask |= STAGE_WD14
    if use_nsfw3d:
        req_mask |= STAGE_NSFW3D

    if req_mask > 0:
        where = "corrupted = 0 AND (stage_flags & ?) != ?"
        if skip_junk_tiny:
            where += " AND primary_category != 'junk_tiny'"

        with db.read() as conn:
            pending = conn.execute(
                f"SELECT id, path, primary_category, stage_flags, width, height FROM images WHERE {where} ORDER BY id ASC",
                (req_mask, req_mask),
            ).fetchall()
    else:
        pending = []

    total = len(pending)
    t0 = time.time()
    active_names = [
        n
        for n, on in [
            ("SigLIP2", use_siglip),
            ("DINOv2(1+4)", use_dino),
            ("WD14万级标", use_wd14),
            ("3D分级", use_nsfw3d),
        ]
        if on
    ]
    mode_label = " + ".join(active_names)

    if total > 0:
        if on_progress:
            on_progress({"stage": "fused", "message": f"正在加载合批模型 ({mode_label})...", "done": 0, "total": total})

        siglip = (
            SigLIP2Engine(
                device=resolve_engine_device(cfg, cfg.siglip_vision_use_gpu),
                text_device=resolve_engine_device(cfg, cfg.siglip_text_use_gpu),
                load_vision=True,
                load_text=False,
                vram_limit_gb=2.0,
                max_batch=max(32, min(64, int(cfg.batch_size_embed))),
            )
            if use_siglip
            else None
        )
        dino = (
            DINOv2Engine(device=resolve_engine_device(cfg, cfg.dinov2_use_gpu), vram_limit_gb=1.5, max_batch=96)
            if use_dino
            else None
        )
        wd14 = (
            WD14TaggerEngine(device=resolve_engine_device(cfg, cfg.wd14_use_gpu), vram_limit_gb=2.5, max_batch=12)
            if use_wd14
            else None
        )
        nsfw3d = (
            NSFW3DEngine(device=resolve_engine_device(cfg, cfg.nsfw3d_use_gpu), vram_limit_gb=1.2, max_batch=48)
            if use_nsfw3d
            else None
        )

        rating_defs = [
            ("rating:general", "尺度:全年龄", "rating"),
            ("rating:sensitive", "尺度:微擦边", "rating"),
            ("rating:questionable", "尺度:高擦边(R15)", "rating"),
            ("rating:explicit", "尺度:明确NSFW(R18)", "rating"),
            ("nsfw:2d_anime", "NSFW:二次元插画", "nsfw"),
            ("nsfw:2.5d_cg", "NSFW:3D/CG渲染", "nsfw"),
            ("nsfw:3d_photo", "NSFW:三次元实拍", "nsfw"),
        ]
        base_tmap = db.ensure_tags(rating_defs)
        manual_nsfw_ids = db.get_manual_nsfw_ids()

        # Keep fused batch size fast yet safe for 8GB VRAM when multiple models are co-resident
        model_cnt = sum(bool(m) for m in (siglip, dino, wd14, nsfw3d))
        bs = max(16, min(cfg.batch_size_embed, 64 if model_cnt >= 3 else 128))
        need_224_norm = (siglip is not None) or (nsfw3d is not None)
        norm_224_dtype = (
            siglip.vision_dtype
            if siglip is not None
            else (nsfw3d.input_dtype if nsfw3d is not None else np.float16)
        )
        done = 0
        batch_idx = 0

        try:
            for batch in _iter_prefetched_tensors(
                pending,
                bs,
                cfg.scan_workers,
                need_siglip=need_224_norm,
                siglip_dtype=norm_224_dtype,
                need_dino5=(dino is not None),
                dino_dtype=(dino.input_dtype if dino is not None else np.float16),
                need_wd14=(wd14 is not None),
                wd14_size=(wd14.img_size if wd14 is not None else 448),
                wd14_dtype=(wd14.input_dtype if wd14 is not None else np.float32),
                stop_event=stop_event,
                pause_event=pause_event,
                prefetch=2,
            ):
                if stop_event and stop_event.is_set():
                    break
                while pause_event and pause_event.is_set():
                    if stop_event and stop_event.is_set():
                        break
                    time.sleep(0.25)

                corrupt_ids = batch["corrupt_ids"]
                if corrupt_ids:
                    with db.write() as conn:
                        conn.executemany("UPDATE images SET corrupted=1 WHERE id=?", [(i,) for i in corrupt_ids])

                valid_rows = [
                    (pos, int(r["id"]), r["primary_category"], int(r["stage_flags"]))
                    for pos, r in enumerate(batch["rows"])
                ]

                # 1. Embed sub-batch (SigLIP 2 + DINOv2 1+4 tiles in a single contiguous GPU pass)
                if siglip is not None and batch["siglip"] is not None:
                    need_emb = [(pos, iid) for pos, iid, _, flags in valid_rows if (flags & STAGE_EMBEDDED) == 0]
                    if need_emb:
                        e_pos = [x[0] for x in need_emb]
                        e_ids = [x[1] for x in need_emb]
                        all_match = len(e_pos) == len(valid_rows)
                        sig_in = batch["siglip"] if all_match else batch["siglip"][e_pos]
                        sig_vecs = siglip.encode_tensor(sig_in)
                        dino_vecs = None
                        tile_vecs = None
                        if dino is not None and batch["dino5"] is not None:
                            d5_sub = batch["dino5"] if all_match else batch["dino5"][e_pos]
                            all_dino = dino.encode_tensor(d5_sub.reshape(-1, 3, 224, 224)).reshape(len(e_ids), 5, -1)
                            dino_vecs = all_dino[:, 0, :]
                            tile_vecs = all_dino[:, 1:, :]
                            vectors.ensure_dims(sig_vecs.shape[1], dino_vecs.shape[1])
                        else:
                            vectors.ensure_dims(sig_vecs.shape[1], vectors.dino_dim)
                        batch_idx += 1
                        assigned = vectors.append_batch(
                            e_ids,
                            sig_vecs,
                            dino_vecs,
                            tile_vecs,
                            flush_disk=(batch_idx % 16 == 0),
                        )
                        with db.write() as conn:
                            conn.executemany(
                                "UPDATE images SET embedding_idx=?, stage_flags=stage_flags | ? WHERE id=?",
                                [(eidx, STAGE_EMBEDDED, iid) for iid, eidx in zip(e_ids, assigned)],
                            )

                # 2. WD14 v3 sub-batch
                wd14_results_map: dict[int, dict[str, Any]] = {}
                if wd14 is not None and batch["wd14"] is not None:
                    need_wd = [(pos, iid, cat) for pos, iid, cat, flags in valid_rows if (flags & STAGE_WD14) == 0]
                    if need_wd:
                        w_pos = [x[0] for x in need_wd]
                        wd_in = batch["wd14"] if len(w_pos) == len(valid_rows) else batch["wd14"][w_pos]
                        preds = wd14.predict_tensor(wd_in)
                        new_defs: dict[str, tuple[str, str, str]] = {}
                        for p in preds:
                            for tname, zh, ns, _ in p["tags"]:
                                new_defs[tname] = (tname, zh, ns)
                        tmap = {**base_tmap, **db.ensure_tags(list(new_defs.values()))}
                        tag_rows: list[tuple[int, int, float, str]] = []
                        with db.write() as conn:
                            for (_, iid, cat), p in zip(need_wd, preds):
                                wd14_results_map[iid] = p
                                rating = p["rating"]
                                nscore = p["nsfw_score"]
                                has_3d = any(t[0] in ("wd14:3d", "wd14:realistic", "wd14:photorealistic") for t in p["tags"])
                                medium = "none" if rating == "general" else ("3d_photo" if cat == "photo" else ("2.5d_cg" if (cat == "cg_3d" or has_3d) else "2d_anime"))
                                if iid in manual_nsfw_ids:
                                    conn.execute("UPDATE images SET stage_flags=stage_flags | ? WHERE id=?", (STAGE_WD14, iid))
                                else:
                                    conn.execute(
                                        "UPDATE images SET nsfw_rating=?, nsfw_score=?, nsfw_medium=?, stage_flags=stage_flags | ? WHERE id=?",
                                        (rating, nscore, medium, STAGE_WD14, iid),
                                    )
                                    tag_rows.append((iid, tmap[f"rating:{rating}"], p["ratings_map"].get(rating, 0.9), "wd14"))
                                    if medium != "none" and f"nsfw:{medium}" in tmap:
                                        tag_rows.append((iid, tmap[f"nsfw:{medium}"], max(0.7, nscore), "wd14"))
                                for tname, _, _, sc in p["tags"]:
                                    tid = tmap.get(tname)
                                    if tid is not None:
                                        tag_rows.append((iid, tid, round(sc, 3), "wd14"))
                        if tag_rows:
                            db.upsert_image_tags(tag_rows)

                # 3. 3D/Photo NSFW sub-batch (reuses the exact same 224x224 normalized tensor as SigLIP2!)
                if nsfw3d is not None and batch["siglip"] is not None:
                    need_n3d = [(pos, iid, cat) for pos, iid, cat, flags in valid_rows if (flags & STAGE_NSFW3D) == 0]
                    if need_n3d:
                        n_pos = [x[0] for x in need_n3d]
                        n3d_in = batch["siglip"] if len(n_pos) == len(valid_rows) else batch["siglip"][n_pos]
                        preds3d = nsfw3d.predict_tensor(n3d_in)
                        tag_rows3d: list[tuple[int, int, float, str]] = []
                        rating_rank = {"general": 0, "sensitive": 1, "questionable": 2, "explicit": 3}
                        with db.write() as conn:
                            for (_, iid, cat), (r3d, s3d) in zip(need_n3d, preds3d):
                                if iid in manual_nsfw_ids:
                                    conn.execute("UPDATE images SET stage_flags=stage_flags | ? WHERE id=?", (STAGE_NSFW3D, iid))
                                    continue
                                wd_p = wd14_results_map.get(iid)
                                # Only allow 3D/photo classifier to override on real photos / 3D / uncategorized
                                # (prevents Falconsai ViT false positives on anime, memes, screenshots & game UIs!)
                                allow_3d = wd_p is None or cat in ("photo", "cg_3d", "uncategorized")
                                if allow_3d and (wd_p is None or cat == "photo" or rating_rank.get(r3d, 0) > rating_rank.get(wd_p["rating"], 0)):
                                    med = "none" if r3d == "general" else ("2.5d_cg" if cat == "cg_3d" else "3d_photo")
                                    conn.execute(
                                        "UPDATE images SET nsfw_rating=?, nsfw_score=MAX(nsfw_score, ?), nsfw_medium=CASE WHEN nsfw_medium='none' THEN ? ELSE nsfw_medium END, stage_flags=stage_flags | ? WHERE id=?",
                                        (r3d, s3d, med, STAGE_NSFW3D, iid),
                                    )
                                    tag_rows3d.append((iid, base_tmap[f"rating:{r3d}"], max(0.5, s3d), "nsfw3d"))
                                    if med != "none" and f"nsfw:{med}" in base_tmap:
                                        tag_rows3d.append((iid, base_tmap[f"nsfw:{med}"], max(0.6, s3d), "nsfw3d"))
                                else:
                                    conn.execute("UPDATE images SET stage_flags=stage_flags | ? WHERE id=?", (STAGE_NSFW3D, iid))
                        if tag_rows3d:
                            db.upsert_image_tags(tag_rows3d)

                done += batch["total_in_batch"]
                batch.clear()
                wd14_results_map.clear()
                if done > 0 and (done // max(1, bs)) % 24 == 0:
                    trim_process_memory(db, trim_working_set=((done // max(1, bs)) % 96 == 0))
                if on_progress:
                    spd = done / max(0.05, time.time() - t0)
                    on_progress(
                        {
                            "stage": "fused",
                            "message": f"⚡ 一键合批并发 ({mode_label}) · {done:,}/{total:,}",
                            "done": done,
                            "total": total,
                            "speed": round(spd, 1),
                        }
                    )
                if cfg.thermal_throttle_ms > 0:
                    time.sleep(cfg.thermal_throttle_ms / 1000.0)
        finally:
            if siglip is not None:
                vectors.flush_and_save()
            for eng in (siglip, dino, wd14, nsfw3d):
                if eng is not None:
                    eng.close()
            pending.clear()
            trim_process_memory(db, trim_working_set=True)

    # Post-pass: instant sub-second zero-shot Chinese tags/categories/aesthetics + clustering + optional OCR
    zs_stats = {}
    cl_stats = {}
    ocr_stats = {}
    if not (stop_event and stop_event.is_set()):
        if use_siglip and vectors.count > 0:
            zs_stats = run_siglip_zero_shot_tagging(db, vectors, cfg, on_progress=on_progress)
        if enable_cluster and vectors.count >= 4:
            cl_stats = run_clustering_pipeline(
                db,
                vectors,
                k_mode=cfg.cluster_k_mode,
                n_clusters=cfg.cluster_n_clusters or None,
                target_cluster_size=cfg.cluster_target_size,
                dino_weight=cfg.cluster_dino_weight,
                size_weight=cfg.cluster_size_weight,
                time_weight=cfg.cluster_time_weight,
                merge_threshold=cfg.cluster_merge_threshold,
                merge_linkage=cfg.cluster_merge_linkage,
                min_member_sim=cfg.cluster_min_member_sim,
                within_category=cfg.cluster_within_category,
                skip_junk_tiny=cfg.cluster_skip_junk_tiny or skip_junk_tiny,
                only_unreviewed=cfg.cluster_only_unreviewed,
                kmeans_n_init=cfg.cluster_kmeans_n_init,
                on_progress=on_progress,
            )
        if use_ocr and not (stop_event and stop_event.is_set()):
            ocr_stats = run_ocr_pipeline(
                db,
                cfg,
                scope="screenshots_and_docs",
                use_gpu=cfg.ocr_use_gpu,
                stop_event=stop_event,
                pause_event=pause_event,
                on_progress=on_progress,
            )

    return {
        "processed": total,
        "models": active_names + (["RapidOCR"] if use_ocr else []),
        "zeroshot": zs_stats,
        "cluster": cl_stats,
        "ocr": ocr_stats,
        "elapsed_sec": round(time.time() - t0, 2),
    }


def _l2_norm_rows(x: np.ndarray) -> np.ndarray:
    norms = np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)
    return x / norms


def _compute_target_k(total: int, k_mode: str, n_clusters: int | None, target_cluster_size: int) -> int:
    if k_mode == "fixed" and n_clusters and n_clusters > 0:
        raw_k = int(n_clusters)
    elif k_mode == "target_size" and target_cluster_size >= 2:
        raw_k = max(2, int(round(total / max(2, int(target_cluster_size)))))
    elif n_clusters and n_clusters > 0:
        raw_k = int(n_clusters)
    else:
        raw_k = max(4, min(2000, int(np.sqrt(total) * 1.4)))
    return max(1, min(5000, raw_k, total))


def _cluster_feature_matrix(
    mat: np.ndarray,
    *,
    k_target: int,
    merge_threshold: float,
    merge_linkage: str,
    min_member_sim: float,
    kmeans_n_init: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    """
    Two-stage visual clustering:
      1. Fast MiniBatchKMeans partitions embeddings into `k` fine sub-clusters.
      2. AgglomerativeClustering over true normalized sub-cluster centroids merges over-split
         similar sub-clusters whose cosine similarity >= `merge_threshold`.
      3. Optional `min_member_sim` drops low-similarity outliers to cluster_id = -1.
    """
    n, dim = mat.shape
    if n < 2 or k_target <= 1:
        return np.zeros(n, dtype=np.int32), {
            "initial_k": 1 if n > 0 else 0,
            "merged_k": 1 if n > 0 else 0,
            "outliers": 0,
            "nn_sim_p50": 0.0,
            "nn_sim_p90": 0.0,
            "nn_sim_max": 0.0,
        }

    k = max(2, min(5000, k_target, n))
    kmeans = MiniBatchKMeans(
        n_clusters=k,
        batch_size=min(n, max(4096, k * 4)),
        random_state=42,
        n_init=max(1, min(10, kmeans_n_init)),
    )
    sub_labels = kmeans.fit_predict(mat).astype(np.int32)

    # Compute true normalized sub-cluster centroids
    counts = np.bincount(sub_labels, minlength=k)
    non_empty = np.where(counts > 0)[0]
    k_eff = len(non_empty)

    sub_centroids = np.zeros((k, dim), dtype=np.float32)
    for s in range(0, n, 65536):
        e = min(s + 65536, n)
        np.add.at(sub_centroids, sub_labels[s:e], mat[s:e])
    c_mat = _l2_norm_rows(sub_centroids[non_empty])

    nn_p50 = nn_p90 = nn_max = 0.0
    final_sub_map = np.arange(k_eff, dtype=np.int32)

    if k_eff >= 2:
        sim_mat = np.clip(c_mat @ c_mat.T, -1.0, 1.0)
        sim_diag = sim_mat.copy()
        np.fill_diagonal(sim_diag, -1.0)
        nn_sims = sim_diag.max(axis=1)
        nn_p50 = round(float(np.percentile(nn_sims, 50)), 3)
        nn_p90 = round(float(np.percentile(nn_sims, 90)), 3)
        nn_max = round(float(nn_sims.max()), 3)

        if 0.0 < merge_threshold < 1.0:
            dist_mat = np.clip(1.0 - sim_mat, 0.0, 2.0)
            dist_mat = 0.5 * (dist_mat + dist_mat.T)
            np.fill_diagonal(dist_mat, 0.0)
            linkage = merge_linkage if merge_linkage in ("average", "complete", "single") else "average"
            agg = AgglomerativeClustering(
                n_clusters=None,
                distance_threshold=max(1e-4, 1.0 - float(merge_threshold)),
                metric="precomputed",
                linkage=linkage,
            )
            final_sub_map = agg.fit_predict(dist_mat).astype(np.int32)

    # Remap sub_labels -> merged labels
    orig_to_merged = np.full(k, -1, dtype=np.int32)
    orig_to_merged[non_empty] = final_sub_map
    merged_labels = orig_to_merged[sub_labels]

    # Compact cluster IDs sorted by descending cluster size so Cluster #0 is the largest
    m_count = int(merged_labels.max()) + 1
    m_sizes = np.bincount(merged_labels, minlength=m_count)
    order = np.argsort(-m_sizes)
    active_order = [int(c) for c in order if m_sizes[c] > 0]
    compact_map = np.full(m_count, -1, dtype=np.int32)
    for new_id, old_id in enumerate(active_order):
        compact_map[old_id] = new_id
    final_labels = compact_map[merged_labels]
    n_final = len(active_order)

    # Optional outlier pruning: drop members whose cosine sim to final cluster centroid < min_member_sim
    outliers = 0
    if 0.0 < min_member_sim < 1.0 and n_final > 0:
        f_centroids = np.zeros((n_final, dim), dtype=np.float32)
        for s in range(0, n, 65536):
            e = min(s + 65536, n)
            np.add.at(f_centroids, final_labels[s:e], mat[s:e])
        f_centroids = _l2_norm_rows(f_centroids)
        for s in range(0, n, 65536):
            e = min(s + 65536, n)
            lbl_chunk = final_labels[s:e]
            sims = np.sum(mat[s:e] * f_centroids[lbl_chunk], axis=1)
            keep_mask = sims >= float(min_member_sim)
            outliers += int(np.sum(~keep_mask))
            final_labels[s:e] = np.where(keep_mask, lbl_chunk, -1)

    return final_labels, {
        "initial_k": int(k_eff),
        "merged_k": int(n_final),
        "outliers": int(outliers),
        "nn_sim_p50": nn_p50,
        "nn_sim_p90": nn_p90,
        "nn_sim_max": nn_max,
    }


def run_clustering_pipeline(
    db: Database,
    vectors: VectorStore,
    *,
    k_mode: str = "auto",
    n_clusters: int | None = None,
    target_cluster_size: int = 80,
    dino_weight: float = 0.45,
    size_weight: float = 0.0,
    time_weight: float = 0.0,
    merge_threshold: float = 0.78,
    merge_linkage: str = "average",
    min_member_sim: float = 0.0,
    within_category: bool = False,
    skip_junk_tiny: bool = False,
    only_unreviewed: bool = False,
    kmeans_n_init: int = 3,
    target_image_ids: list[int] | None = None,
    preserve_other_clusters: bool = False,
    on_progress: ProgressCallback | None = None,
) -> dict[str, Any]:
    """
    Configurable two-stage visual clustering:
      - Fused SigLIP 2 (semantic) + DINOv2 (visual appearance) embeddings
      - MiniBatchKMeans fine partitioning + Agglomerative centroid cosine merging (fixes over-splitting!)
      - Optional category isolation, outlier pruning, and unreviewed-only scope
      - Optional subset append-only clustering (`target_image_ids` + `preserve_other_clusters=True`):
        allocates fresh cluster IDs starting from `MAX(cluster_id) + 1` without touching other clusters!
    """
    t0 = time.time()
    is_subset = target_image_ids is not None
    if vectors.count < 2:
        return {"clustered": 0, "n_clusters": 0, "message": "图库中已提取 AI 向量的图片不足 2 张，请先提取视觉特征"}

    db_rows: list[Any] = []
    if is_subset:
        unique_ids = sorted({int(i) for i in (target_image_ids or []) if int(i) > 0})
        if len(unique_ids) < 2:
            return {"clustered": 0, "n_clusters": 0, "message": "选中/筛选的图片不足 2 张，无法分组"}
        with db.read() as conn:
            for s in range(0, len(unique_ids), 900):
                ch = unique_ids[s : s + 900]
                ph = ",".join("?" * len(ch))
                db_rows.extend(
                    conn.execute(
                        f"""
                        SELECT id, primary_category, width, height, file_size, mtime
                        FROM images
                        WHERE id IN ({ph}) AND corrupted = 0 AND embedding_idx >= 0
                        """,
                        ch,
                    ).fetchall()
                )
    else:
        where = ["corrupted = 0", "embedding_idx >= 0"]
        if skip_junk_tiny:
            where.append("primary_category != 'junk_tiny'")
        if only_unreviewed:
            where.append("user_status = 'unreviewed'")
        where_sql = " AND ".join(where)
        with db.read() as conn:
            db_rows = conn.execute(
                f"SELECT id, primary_category, width, height, file_size, mtime FROM images WHERE {where_sql}"
            ).fetchall()

    if len(db_rows) < 2:
        if not preserve_other_clusters and not is_subset:
            with db.write() as conn:
                conn.execute("UPDATE images SET cluster_id = -1 WHERE cluster_id >= 0")
        return {
            "clustered": 0,
            "n_clusters": 0,
            "message": "当前范围内已提取 AI 向量的图片不足 2 张（请先在「扫描 · AI · 模型」页提取视觉特征）",
        }

    id_to_idx = vectors.id_to_index_map()
    pairs: list[tuple[int, int, str, int, int, int, float]] = []
    for r in db_rows:
        iid = int(r["id"])
        eidx = id_to_idx.get(iid)
        if eidx is not None:
            pairs.append(
                (
                    eidx,
                    iid,
                    str(r["primary_category"] or "uncategorized"),
                    int(r["width"] or 0),
                    int(r["height"] or 0),
                    int(r["file_size"] or 0),
                    float(r["mtime"] or 0.0),
                )
            )
    pairs.sort(key=lambda x: x[0])
    del db_rows
    id_to_idx.clear()

    total = len(pairs)
    if total < 2:
        return {"clustered": 0, "n_clusters": 0}

    sel_indices = np.fromiter((p[0] for p in pairs), dtype=np.int64, count=total)
    cats = [p[2] for p in pairs]

    # Backward compat: if caller explicitly passed n_clusters while leaving k_mode="auto", treat as fixed
    eff_k_mode = k_mode
    if eff_k_mode == "auto" and n_clusters is not None and n_clusters > 0:
        eff_k_mode = "fixed"
    k_target = _compute_target_k(total, eff_k_mode, n_clusters, target_cluster_size)

    if on_progress:
        on_progress(
            {
                "stage": "cluster",
                "message": f"正在准备 {total:,} 张图片融合向量并聚类（初始 k={k_target}，合并阈值={merge_threshold:.2f}）...",
                "done": 0,
                "total": total,
            }
        )

    ids, mat, used_dino = vectors.get_clustering_features(dino_weight=dino_weight, indices=sel_indices)
    sw = max(0.0, min(0.6, float(size_weight)))
    tw = max(0.0, min(0.6, float(time_weight)))
    if sw + tw > 0.75:
        scale_aux = 0.75 / (sw + tw)
        sw *= scale_aux
        tw *= scale_aux
    vis_w = max(0.25, 1.0 - sw - tw)
    if sw > 1e-4 or tw > 1e-4:
        # Scale visual matrix in-place to avoid holding an extra multi-hundred-MB float32 copy
        mat *= np.float32(np.sqrt(vis_w))
        blocks = [mat]
        if sw > 1e-4:
            g_raw = build_geometry_features(
                [p[3] for p in pairs],
                [p[4] for p in pairs],
                [p[5] for p in pairs],
            )
            blocks.append(l2_normalize_geometry(g_raw) * np.float32(np.sqrt(sw)))
            del g_raw
        if tw > 1e-4:
            t_norm = build_clustering_time_features([p[6] for p in pairs])
            blocks.append(t_norm * np.float32(np.sqrt(tw)))
            del t_norm
        mat = np.concatenate(blocks, axis=1)
        blocks.clear()
        del blocks
    pairs.clear()
    del sel_indices

    if within_category:
        cat_groups: dict[str, list[int]] = {}
        for pos, c in enumerate(cats):
            cat_groups.setdefault(c, []).append(pos)

        final_labels = np.full(total, -1, dtype=np.int32)
        next_cid = 0
        total_initial_k = 0
        total_outliers = 0
        p50_list: list[float] = []
        p90_list: list[float] = []
        max_sim = 0.0
        done_cnt = 0

        for cat_name, pos_list in sorted(cat_groups.items(), key=lambda kv: -len(kv[1])):
            cn = len(pos_list)
            done_cnt += cn
            if cn < 2:
                continue
            pos_arr = np.asarray(pos_list, dtype=np.int64)
            sub_k = max(1, min(cn, int(round(k_target * (cn / total)))))
            sub_labels, sub_stats = _cluster_feature_matrix(
                mat[pos_arr],
                k_target=sub_k,
                merge_threshold=merge_threshold,
                merge_linkage=merge_linkage,
                min_member_sim=min_member_sim,
                kmeans_n_init=kmeans_n_init,
            )
            valid_mask = sub_labels >= 0
            if np.any(valid_mask):
                final_labels[pos_arr[valid_mask]] = sub_labels[valid_mask] + next_cid
                next_cid += int(sub_labels[valid_mask].max()) + 1
            total_initial_k += sub_stats["initial_k"]
            total_outliers += sub_stats["outliers"]
            if sub_stats["nn_sim_max"] > 0:
                p50_list.append(sub_stats["nn_sim_p50"])
                p90_list.append(sub_stats["nn_sim_p90"])
                max_sim = max(max_sim, sub_stats["nn_sim_max"])
            if on_progress:
                on_progress(
                    {
                        "stage": "cluster",
                        "message": f"按大类聚类中 ({cat_name}: {cn:,} 张)...",
                        "done": done_cnt,
                        "total": total,
                    }
                )

        stats = {
            "initial_k": total_initial_k,
            "merged_k": next_cid,
            "outliers": total_outliers,
            "nn_sim_p50": round(float(np.mean(p50_list)), 3) if p50_list else 0.0,
            "nn_sim_p90": round(float(np.mean(p90_list)), 3) if p90_list else 0.0,
            "nn_sim_max": round(float(max_sim), 3),
        }
    else:
        final_labels, stats = _cluster_feature_matrix(
            mat,
            k_target=k_target,
            merge_threshold=merge_threshold,
            merge_linkage=merge_linkage,
            min_member_sim=min_member_sim,
            kmeans_n_init=kmeans_n_init,
        )

    # Persist to SQLite:
    # - Full-library mode clears stale cluster IDs first.
    # - Append-only subset mode (`preserve_other_clusters=True`) preserves ALL untouched clusters
    #   and allocates fresh cluster IDs starting from `MAX(cluster_id) + 1`!
    cluster_id_min: int | None = None
    cluster_id_max: int | None = None
    with db.write() as conn:
        if preserve_other_clusters and is_subset:
            row_max = conn.execute("SELECT COALESCE(MAX(cluster_id), -1) AS mx FROM images").fetchone()
            base_cid = int(row_max["mx"]) + 1 if row_max is not None and int(row_max["mx"]) >= 0 else 0
            valid_mask = final_labels >= 0
            if np.any(valid_mask):
                final_labels[valid_mask] += base_cid
                cluster_id_min = int(final_labels[valid_mask].min())
                cluster_id_max = int(final_labels[valid_mask].max())
        else:
            conn.execute("UPDATE images SET cluster_id = -1 WHERE cluster_id >= 0")
            valid_mask = final_labels >= 0
            if np.any(valid_mask):
                cluster_id_min = int(final_labels[valid_mask].min())
                cluster_id_max = int(final_labels[valid_mask].max())

        conn.executemany(
            "UPDATE images SET cluster_id=?, stage_flags=stage_flags | ? WHERE id=?",
            [(int(lbl), STAGE_CLUSTERED, int(iid)) for iid, lbl in zip(ids, final_labels)],
        )

    elapsed = round(time.time() - t0, 2)
    valid_clustered = int(np.sum(final_labels >= 0))
    distinct_new_cids = sorted({int(x) for x in final_labels if int(x) >= 0})
    del mat, final_labels, ids, cats
    trim_process_memory(db, trim_working_set=True)
    feat_desc = (
        f"SigLIP {round((1.0 - dino_weight) * 100)}% + DINOv2 {round(dino_weight * 100)}%"
        if used_dino
        else "仅 SigLIP 2"
    )
    if sw > 1e-4:
        feat_desc += f" + 尺寸/比例 {round(sw * 100)}%"
    if tw > 1e-4:
        feat_desc += f" + 修改时间 {round(tw * 100)}%"
    merge_desc = (
        f"初始 {stats['initial_k']} 簇 → 合并后 {len(distinct_new_cids)} 簇 (阈值 {merge_threshold:.2f})"
        if 0.0 < merge_threshold < 1.0
        else f"共生成 {len(distinct_new_cids)} 簇 (未合并)"
    )
    sim_hint = (
        f" · 相邻簇相似度 中位 {stats['nn_sim_p50']:.2f} / Top10% {stats['nn_sim_p90']:.2f} / 最高 {stats['nn_sim_max']:.2f}"
        if stats["nn_sim_max"] > 0
        else ""
    )
    outlier_hint = f" · 过滤离群 {stats['outliers']} 张" if stats["outliers"] > 0 else ""
    prefix_lbl = "筛选子集分组完成（其余旧簇完整保留）" if (preserve_other_clusters and is_subset) else "聚类完成"
    summary_msg = f"{prefix_lbl} ({elapsed}s · {feat_desc})：{merge_desc}{outlier_hint}{sim_hint}"

    if on_progress:
        on_progress({"stage": "cluster", "message": summary_msg, "done": total, "total": total})

    return {
        "clustered": valid_clustered,
        "total_considered": int(total),
        "initial_k": stats["initial_k"],
        "n_clusters": len(distinct_new_cids),
        "cluster_id_min": cluster_id_min,
        "cluster_id_max": cluster_id_max,
        "preserve_other_clusters": bool(preserve_other_clusters and is_subset),
        "outliers": stats["outliers"],
        "used_dino": used_dino,
        "dino_weight": round(float(dino_weight), 3),
        "size_weight": round(float(sw), 3),
        "time_weight": round(float(tw), 3),
        "merge_threshold": round(float(merge_threshold), 3),
        "merge_linkage": merge_linkage,
        "nn_sim_p50": stats["nn_sim_p50"],
        "nn_sim_p90": stats["nn_sim_p90"],
        "nn_sim_max": stats["nn_sim_max"],
        "elapsed_sec": elapsed,
        "message": summary_msg,
    }


def compute_cluster_member_similarities(
    db: Database,
    vectors: VectorStore,
    cluster_id: int,
    *,
    dino_weight: float = 0.45,
) -> dict[int, float]:
    """Compute cosine similarity of each member of `cluster_id` to its cluster centroid (for outlier detection)."""
    if vectors.count == 0 or cluster_id < 0:
        return {}
    with db.read() as conn:
        rows = conn.execute(
            "SELECT id FROM images WHERE corrupted=0 AND cluster_id=? AND embedding_idx >= 0",
            (int(cluster_id),),
        ).fetchall()
    if not rows:
        return {}
    id2idx = vectors.id_to_index_map()
    pairs = sorted((id2idx[int(r["id"])], int(r["id"])) for r in rows if int(r["id"]) in id2idx)
    if not pairs:
        return {}

    idx_arr = np.fromiter((p[0] for p in pairs), dtype=np.int64, count=len(pairs))
    id_arr = np.fromiter((p[1] for p in pairs), dtype=np.int64, count=len(pairs))
    _, feats, _ = vectors.get_clustering_features(dino_weight=dino_weight, indices=idx_arr)
    if feats.shape[0] == 0:
        return {}
    centroid = _l2_norm_rows(feats.mean(axis=0, keepdims=True))[0]
    sims = (feats @ centroid).astype(np.float32)
    return {int(iid): round(float(sc), 4) for iid, sc in zip(id_arr, sims)}


def find_similar_clusters(
    db: Database,
    vectors: VectorStore,
    cluster_id: int,
    *,
    limit: int = 12,
    dino_weight: float = 0.45,
    hide_nsfw: bool = False,
    min_size: int = 2,
) -> dict[str, Any]:
    """Find top visually similar clusters to `cluster_id` using fused SigLIP2+DINOv2 centroid cosine similarity."""
    if vectors.count == 0:
        return {"cluster_id": cluster_id, "neighbors": []}

    where = ["corrupted = 0", "cluster_id >= 0", "embedding_idx >= 0"]
    if hide_nsfw:
        where.append("nsfw_rating IN ('general', 'sensitive')")
    where_sql = " AND ".join(where)

    with db.read() as conn:
        rows = conn.execute(f"SELECT id, cluster_id FROM images WHERE {where_sql}").fetchall()

    if not rows:
        return {"cluster_id": cluster_id, "neighbors": []}

    id_to_idx = vectors.id_to_index_map()
    cid_to_pos: dict[int, int] = {}
    unique_cids: list[int] = []
    emb_indices: list[int] = []
    cid_positions: list[int] = []

    for r in rows:
        eidx = id_to_idx.get(int(r["id"]))
        if eidx is None:
            continue
        cid = int(r["cluster_id"])
        cpos = cid_to_pos.get(cid)
        if cpos is None:
            cpos = len(unique_cids)
            cid_to_pos[cid] = cpos
            unique_cids.append(cid)
        emb_indices.append(eidx)
        cid_positions.append(cpos)

    if cluster_id not in cid_to_pos or len(unique_cids) < 2:
        return {"cluster_id": cluster_id, "neighbors": []}

    idx_arr = np.asarray(emb_indices, dtype=np.int64)
    cpos_arr = np.asarray(cid_positions, dtype=np.int32)
    order = np.argsort(idx_arr)
    idx_arr = idx_arr[order]
    cpos_arr = cpos_arr[order]

    # Accumulate cluster centroids in chunks to keep memory minimal
    n_c = len(unique_cids)
    centroids: np.ndarray | None = None
    counts = np.bincount(cpos_arr, minlength=n_c)

    chunk_size = 65536
    used_dino = False
    for s in range(0, len(idx_arr), chunk_size):
        e = min(s + chunk_size, len(idx_arr))
        _, feat_chunk, chunk_dino = vectors.get_clustering_features(
            dino_weight=dino_weight, indices=idx_arr[s:e]
        )
        used_dino = used_dino or chunk_dino
        if centroids is None:
            centroids = np.zeros((n_c, feat_chunk.shape[1]), dtype=np.float32)
        np.add.at(centroids, cpos_arr[s:e], feat_chunk)

    if centroids is None:
        return {"cluster_id": cluster_id, "neighbors": []}

    centroids = _l2_norm_rows(centroids)
    target_pos = cid_to_pos[cluster_id]
    sims = centroids @ centroids[target_pos]
    sims[target_pos] = -2.0

    # Filter out tiny clusters below min_size
    if min_size > 1:
        sims[counts < min_size] = -2.0

    valid_candidates = np.where(sims > -1.5)[0]
    if len(valid_candidates) == 0:
        return {"cluster_id": cluster_id, "neighbors": []}

    top_k = min(limit, len(valid_candidates))
    top_local = valid_candidates[np.argsort(-sims[valid_candidates])[:top_k]]
    top_cids = [unique_cids[int(p)] for p in top_local]
    sim_by_cid = {unique_cids[int(p)]: round(float(sims[int(p)]), 4) for p in top_local}

    # Hydrate neighbor metadata + preview thumbnails from SQLite
    ph = ",".join("?" * len(top_cids))
    with db.read() as conn:
        meta_rows = conn.execute(
            f"""
            SELECT
                cluster_id,
                COUNT(*) AS count,
                COALESCE(SUM(file_size), 0) AS total_bytes,
                AVG(info_score) AS avg_info,
                AVG(aesthetic_score) AS avg_aesthetic,
                AVG(waste_score) AS avg_waste,
                SUM(CASE WHEN user_status='keep' THEN 1 ELSE 0 END) AS keep_count,
                SUM(CASE WHEN user_status='trash' THEN 1 ELSE 0 END) AS trash_count,
                SUM(CASE WHEN user_status='unreviewed' THEN 1 ELSE 0 END) AS unreviewed_count
            FROM images
            WHERE {where_sql} AND cluster_id IN ({ph})
            GROUP BY cluster_id
            """,
            top_cids,
        ).fetchall()
        meta_map = {int(r["cluster_id"]): dict(r) for r in meta_rows}

        dom_cat_map: dict[int, tuple[str, int]] = {}
        cat_rows = conn.execute(
            f"""
            SELECT cluster_id, primary_category, COUNT(*) AS cnt
            FROM images
            WHERE {where_sql} AND cluster_id IN ({ph})
            GROUP BY cluster_id, primary_category
            ORDER BY cluster_id ASC, cnt DESC, primary_category ASC
            """,
            top_cids,
        ).fetchall()
        for cr in cat_rows:
            cid_i = int(cr["cluster_id"])
            if cid_i not in dom_cat_map:
                dom_cat_map[cid_i] = (str(cr["primary_category"] or "uncategorized"), int(cr["cnt"]))

        neighbors: list[dict[str, Any]] = []
        for cid in top_cids:
            d = meta_map.get(cid)
            if not d:
                continue
            dc, dcnt = dom_cat_map.get(cid, ("uncategorized", 0))
            d["sample_category"] = dc
            d["sample_category_ratio"] = round(dcnt / max(1, int(d["count"])), 2)
            thumbs = conn.execute(
                f"""
                SELECT id FROM images
                WHERE {where_sql} AND cluster_id = ?
                ORDER BY aesthetic_score DESC, id DESC LIMIT 6
                """,
                (cid,),
            ).fetchall()
            d["preview_ids"] = [int(t["id"]) for t in thumbs]
            d["avg_info"] = round(float(d["avg_info"] or 0), 1)
            d["avg_aesthetic"] = round(float(d["avg_aesthetic"] or 0), 1)
            d["avg_waste"] = round(float(d["avg_waste"] or 0), 1)
            d["similarity"] = sim_by_cid[cid]
            neighbors.append(d)

    return {
        "cluster_id": cluster_id,
        "used_dino": used_dino,
        "neighbors": neighbors,
    }


def _detect_rapidocr_device(ocr_engine: Any, fallback_label: str) -> str:
    """Inspect underlying ONNX Runtime sessions of a RapidOCR instance to verify active GPU/CPU provider."""
    for attr in ("text_det", "text_rec", "text_cls"):
        sub = getattr(ocr_engine, attr, None)
        if sub is None:
            continue
        for holder in (sub, getattr(sub, "infer", None), getattr(sub, "session", None)):
            if holder is None:
                continue
            sess = getattr(holder, "session", holder)
            get_provs = getattr(sess, "get_providers", None)
            if callable(get_provs):
                try:
                    provs = get_provs()
                    if "CUDAExecutionProvider" in provs:
                        return "CUDA"
                    if "DmlExecutionProvider" in provs:
                        return "DirectML"
                    if "CPUExecutionProvider" in provs:
                        return "CPU"
                except Exception:
                    pass
    return fallback_label


def _build_rapidocr_engine(cfg: AppConfig, use_gpu: bool | None = None) -> tuple[Any, str]:
    """Instantiate RapidOCR (supporting both rapidocr_onnxruntime v1 and rapidocr v2/v3) with GPU/CPU toggle."""
    want_flag = cfg.ocr_use_gpu if use_gpu is None else bool(use_gpu)
    want_dev = resolve_engine_device(cfg, want_flag)
    avail = ort.get_available_providers()
    use_cuda = (want_dev in ("auto", "cuda")) and ("CUDAExecutionProvider" in avail)
    use_dml = (not use_cuda) and (want_dev in ("auto", "dml")) and ("DmlExecutionProvider" in avail)

    # Try rapidocr_onnxruntime (v1.x) first
    try:
        from rapidocr_onnxruntime import RapidOCR as RapidOCRv1

        if use_cuda:
            try:
                eng = RapidOCRv1(det_use_cuda=True, cls_use_cuda=True, rec_use_cuda=True)
                return eng, _detect_rapidocr_device(eng, "CUDA")
            except Exception:
                pass
        elif use_dml:
            try:
                eng = RapidOCRv1(det_use_dml=True, cls_use_dml=True, rec_use_dml=True)
                return eng, _detect_rapidocr_device(eng, "DirectML")
            except Exception:
                pass
        eng = RapidOCRv1()
        return eng, _detect_rapidocr_device(eng, "CPU")
    except ImportError:
        pass

    # Fallback: rapidocr (v2.x / v3.x)
    try:
        from rapidocr import RapidOCR as RapidOCRv2

        if use_cuda:
            try:
                eng = RapidOCRv2(
                    params={
                        "EngineConfig.onnxruntime.use_cuda": True,
                        "EngineConfig.onnxruntime.cuda_ep_cfg.device_id": 0,
                        "EngineConfig.onnxruntime.cuda_ep_cfg.cudnn_conv_algo_search": "DEFAULT",
                    }
                )
                return eng, _detect_rapidocr_device(eng, "CUDA")
            except Exception:
                pass
        elif use_dml:
            try:
                eng = RapidOCRv2(params={"EngineConfig.onnxruntime.use_dml": True})
                return eng, _detect_rapidocr_device(eng, "DirectML")
            except Exception:
                pass
        eng = RapidOCRv2()
        return eng, _detect_rapidocr_device(eng, "CPU")
    except Exception as exc:
        raise RuntimeError(
            "未安装 RapidOCR，请在远端环境执行: pip install rapidocr-onnxruntime --no-deps"
        ) from exc


def _extract_rapidocr_text(raw_out: Any) -> str:
    """Extract plain text from both rapidocr_onnxruntime (tuple) and rapidocr v2/v3 (RapidOCROutput)."""
    if raw_out is None:
        return ""
    # rapidocr v2/v3 returns RapidOCROutput with .txts
    txts = getattr(raw_out, "txts", None)
    if txts is not None:
        return " ".join(str(t) for t in txts if t)
    # rapidocr_onnxruntime v1 returns (result_list, elapse)
    res = raw_out[0] if isinstance(raw_out, tuple) and len(raw_out) > 0 else raw_out
    if isinstance(res, list):
        return " ".join(str(line[1]) for line in res if isinstance(line, (list, tuple)) and len(line) > 1 and line[1])
    return ""


def _close_rapidocr_engine(ocr_engine: Any) -> None:
    """Explicitly drop RapidOCR's internal det/cls/rec ONNX Runtime sessions so RAM/VRAM is freed immediately."""
    if ocr_engine is None:
        return
    for attr in ("text_det", "text_rec", "text_cls"):
        sub = getattr(ocr_engine, attr, None)
        if sub is None:
            continue
        for holder in (sub, getattr(sub, "infer", None), getattr(sub, "session", None)):
            if holder is not None and hasattr(holder, "session"):
                try:
                    setattr(holder, "session", None)
                except Exception:
                    pass
        try:
            setattr(ocr_engine, attr, None)
        except Exception:
            pass


def run_ocr_pipeline(
    db: Database,
    cfg: AppConfig,
    *,
    scope: str = "screenshots_and_docs",
    use_gpu: bool | None = None,
    stop_event: threading.Event | None = None,
    pause_event: threading.Event | None = None,
    on_progress: ProgressCallback | None = None,
) -> dict[str, Any]:
    """Optional RapidOCR runner (supports CUDA/DirectML GPU or CPU toggle) -> updates SQLite FTS5."""
    where = "corrupted = 0 AND (stage_flags & ?) = 0"
    if scope == "screenshots_and_docs":
        where += " AND primary_category IN ('screenshot_chat', 'screenshot_doc', 'ad_promo', 'meme', 'uncategorized')"
    else:
        where += " AND primary_category != 'junk_tiny'"

    with db.read() as conn:
        pending = conn.execute(f"SELECT id, path FROM images WHERE {where} ORDER BY id ASC", (STAGE_OCR,)).fetchall()

    total = len(pending)
    if total == 0:
        return {"processed": 0, "device": "CPU"}

    ocr_engine, active_dev = _build_rapidocr_engine(cfg, use_gpu=use_gpu)

    tmap = db.ensure_tags(
        [
            ("ocr:text_heavy", "含大量文字", "ocr"),
            ("ocr:money_order", "含金额/订单", "ocr"),
            ("ocr:code", "含代码文本", "ocr"),
        ]
    )
    money_re = re.compile(r"(￥|¥|元|订单|支付|转账|实付|金额|发票|收款)")
    code_re = re.compile(r"(def |class |import |function |const |SELECT |Traceback|Exception|http://|https://)")

    done = 0
    fts_ids: list[int] = []
    tag_rows: list[tuple[int, int, float, str]] = []
    t0 = time.time()

    if on_progress:
        on_progress({"stage": "ocr", "message": f"[{active_dev}] 正在启动截图文字识别 ({total} 张)...", "done": 0, "total": total})

    try:
        # Cap OCR batch=8, prefetch=1, max_side=2560 so 4K/long screenshots don't blow up RAM or det tensors
        for decoded in _iter_prefetched_batches(
            pending,
            8,
            max(2, min(4, cfg.scan_workers)),
            max_side=2560,
            stop_event=stop_event,
            pause_event=pause_event,
            prefetch=1,
        ):
            if stop_event and stop_event.is_set():
                for _, rem_im in decoded:
                    if rem_im is not None:
                        try:
                            rem_im.close()
                        except Exception:
                            pass
                break
            for idx_in_b, (r, im) in enumerate(decoded):
                if stop_event and stop_event.is_set():
                    for _, rem_im in decoded[idx_in_b:]:
                        if rem_im is not None:
                            try:
                                rem_im.close()
                            except Exception:
                                pass
                    break
                while pause_event and pause_event.is_set():
                    if stop_event and stop_event.is_set():
                        break
                    time.sleep(0.25)

                iid = int(r["id"])
                text = ""
                if im is not None:
                    arr = None
                    try:
                        arr = cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)
                        text = _extract_rapidocr_text(ocr_engine(arr))
                    except Exception:
                        text = ""
                    finally:
                        del arr
                        try:
                            im.close()
                        except Exception:
                            pass

                with db.write() as conn:
                    conn.execute(
                        "UPDATE images SET ocr_text=?, stage_flags=stage_flags | ? WHERE id=?",
                        (text[:4000], STAGE_OCR, iid),
                    )
                fts_ids.append(iid)

                if len(text) >= 60:
                    tag_rows.append((iid, tmap["ocr:text_heavy"], 0.95, "ocr"))
                if money_re.search(text):
                    tag_rows.append((iid, tmap["ocr:money_order"], 0.95, "ocr"))
                if code_re.search(text):
                    tag_rows.append((iid, tmap["ocr:code"], 0.92, "ocr"))

                done += 1
                if done % 25 == 0 or done == total:
                    db.sync_fts_batch(fts_ids)
                    fts_ids.clear()
                    if tag_rows:
                        db.upsert_image_tags(tag_rows)
                        tag_rows.clear()
                    if done % 50 == 0:
                        trim_process_memory(db, trim_working_set=(done % 200 == 0))
                    if on_progress:
                        spd = done / max(0.05, time.time() - t0)
                        on_progress(
                            {
                                "stage": "ocr",
                                "message": f"[{active_dev}] 正在提取截图文字 ({done}/{total})",
                                "done": done,
                                "total": total,
                                "speed": round(spd, 1),
                            }
                        )
            decoded.clear()
    finally:
        if fts_ids:
            db.sync_fts_batch(fts_ids)
        if tag_rows:
            db.upsert_image_tags(tag_rows)
        _close_rapidocr_engine(ocr_engine)
        del ocr_engine
        del pending
        trim_process_memory(db, trim_working_set=True)

    return {"processed": done, "device": active_dev, "elapsed_sec": round(time.time() - t0, 2)}
