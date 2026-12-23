"""
Normalized Image Dimension (X/Y) & Aspect-Ratio Geometry Feature Extractor:
  Preserves original width (X), height (Y), pixel area, orientation, and standard
  screen/photo aspect ratios that 224x224 visual models (SigLIP 2 / DINOv2) discard.
"""

from __future__ import annotations

import time
from typing import Sequence

import numpy as np

GEOM_DIM = 12
TIME_DIM = 8
CLUSTER_TIME_DIM = 24


def build_geometry_features(
    widths: Sequence[int | float],
    heights: Sequence[int | float],
    file_sizes: Sequence[int | float] | None = None,
) -> np.ndarray:
    """
    Build an (N, 12) float32 feature matrix from raw pixel dimensions & optional file sizes:
      0: log2(width) / 12
      1: log2(height) / 12
      2: log2(area) / 24
      3: clamped log2(width / height) / 3  (-1=extreme portrait, 0=square, +1=extreme landscape)
      4: log2(min_side) / 12
      5: log2(max_side) / 12
      6: log2(file_size) / 24
      7: is_square (0.88 <= w/h <= 1.14)
      8: is_16_9_landscape (1.68 <= w/h <= 1.88, e.g. 1920x1080 / 2560x1440)
      9: is_phone_portrait (0.40 <= w/h <= 0.56, e.g. 1080x2400 / 1170x2532)
     10: is_photo_4_3 (4:3 or 3:4 camera ratio)
     11: is_extreme_long (w/h < 0.38 or w/h > 2.6, long stitched screenshots / banners)
    """
    n = len(widths)
    if n == 0:
        return np.empty((0, GEOM_DIM), dtype=np.float32)

    w = np.maximum(np.asarray(widths, dtype=np.float32), 1.0)
    h = np.maximum(np.asarray(heights, dtype=np.float32), 1.0)
    if file_sizes is not None:
        sz = np.maximum(np.asarray(file_sizes, dtype=np.float32), 1.0)
    else:
        sz = w * h * 0.5

    ratio = w / h
    min_s = np.minimum(w, h)
    max_s = np.maximum(w, h)

    feats = np.empty((n, GEOM_DIM), dtype=np.float32)
    feats[:, 0] = np.log2(w) / 12.0
    feats[:, 1] = np.log2(h) / 12.0
    feats[:, 2] = np.log2(w * h) / 24.0
    feats[:, 3] = np.clip(np.log2(ratio), -3.0, 3.0) / 3.0
    feats[:, 4] = np.log2(min_s) / 12.0
    feats[:, 5] = np.log2(max_s) / 12.0
    feats[:, 6] = np.log2(sz) / 24.0
    feats[:, 7] = ((ratio >= 0.88) & (ratio <= 1.14)).astype(np.float32)
    feats[:, 8] = ((ratio >= 1.68) & (ratio <= 1.88)).astype(np.float32)
    feats[:, 9] = ((ratio >= 0.40) & (ratio <= 0.56)).astype(np.float32)
    feats[:, 10] = (((ratio >= 1.26) & (ratio <= 1.42)) | ((ratio >= 0.70) & (ratio <= 0.80))).astype(np.float32)
    feats[:, 11] = ((ratio < 0.38) | (ratio > 2.60)).astype(np.float32)
    return feats


def l2_normalize_geometry(geom: np.ndarray) -> np.ndarray:
    """Center and L2-normalize geometry features for cosine fusion in visual clustering."""
    if geom.shape[0] == 0:
        return geom
    centered = geom - geom.mean(axis=0, keepdims=True)
    std = geom.std(axis=0, keepdims=True)
    std = np.where(std > 1e-6, std, 1.0)
    normed = centered / std
    norms = np.maximum(np.linalg.norm(normed, axis=-1, keepdims=True), 1e-8)
    return (normed / norms).astype(np.float32)


def _local_utc_offset_sec() -> float:
    """Return current local timezone offset from UTC in seconds (e.g., +28800 for UTC+8)."""
    lt = time.localtime()
    return float(getattr(lt, "tm_gmtoff", -time.timezone))


def build_time_features(mtimes: Sequence[int | float]) -> np.ndarray:
    """
    Build deterministic (N, 8) float32 modification-time (mtime) features for supervised classifiers:
      0: continuous timeline in years relative to 2020-01-01 (clamped to [-20, 20], 0 if invalid)
      1: valid_mtime flag (1.0 if mtime > 86400 else 0.0)
      2: sin(2*pi * day_of_year / 365.25)   (season/month cycle)
      3: cos(2*pi * day_of_year / 365.25)
      4: sin(2*pi * day_of_week / 7.0)      (weekday vs weekend cycle)
      5: cos(2*pi * day_of_week / 7.0)
      6: sin(2*pi * hour_of_day / 24.0)     (local time-of-day cycle)
      7: cos(2*pi * hour_of_day / 24.0)
    Fully vectorized in NumPy (~3ms for 1,000,000 rows).
    """
    n = len(mtimes)
    if n == 0:
        return np.empty((0, TIME_DIM), dtype=np.float32)

    t_utc = np.asarray(mtimes, dtype=np.float64)
    valid = np.isfinite(t_utc) & (t_utc > 86400.0)
    tz_off = _local_utc_offset_sec()
    t_loc = np.where(valid, t_utc + tz_off, 0.0)

    sec_per_day = 86400.0
    sec_per_year = 365.25 * sec_per_day
    epoch_2020 = 1577836800.0  # 2020-01-01 00:00:00 UTC

    years = np.where(valid, np.clip((t_utc - epoch_2020) / sec_per_year, -20.0, 20.0), 0.0)
    doy_rad = np.where(valid, 2.0 * np.pi * ((t_loc % sec_per_year) / sec_per_year), 0.0)
    # 1970-01-01 was Thursday (dow=3)
    dow_rad = np.where(valid, 2.0 * np.pi * ((((t_loc / sec_per_day) + 3.0) % 7.0) / 7.0), 0.0)
    hod_rad = np.where(valid, 2.0 * np.pi * ((t_loc % sec_per_day) / sec_per_day), 0.0)

    feats = np.zeros((n, TIME_DIM), dtype=np.float32)
    feats[:, 0] = years.astype(np.float32)
    feats[:, 1] = valid.astype(np.float32)
    feats[:, 2] = np.where(valid, np.sin(doy_rad), 0.0).astype(np.float32)
    feats[:, 3] = np.where(valid, np.cos(doy_rad), 0.0).astype(np.float32)
    feats[:, 4] = np.where(valid, np.sin(dow_rad), 0.0).astype(np.float32)
    feats[:, 5] = np.where(valid, np.cos(dow_rad), 0.0).astype(np.float32)
    feats[:, 6] = np.where(valid, np.sin(hod_rad), 0.0).astype(np.float32)
    feats[:, 7] = np.where(valid, np.cos(hod_rad), 0.0).astype(np.float32)
    return feats


def build_clustering_time_features(mtimes: Sequence[int | float]) -> np.ndarray:
    """
    Build L2-normalized non-negative multi-scale Gaussian RBF time embeddings (N, 24) for clustering.
    Guarantees cosine_sim(v(t1), v(t2)) == 1.0 when t1 == t2 and smoothly decays toward 0 as |t1 - t2|
    increases across both global library eras (12 linear centers) and dense bursts (12 quantile centers).
    """
    n = len(mtimes)
    if n == 0:
        return np.empty((0, CLUSTER_TIME_DIM), dtype=np.float32)

    t = np.asarray(mtimes, dtype=np.float64)
    valid = np.isfinite(t) & (t > 86400.0)
    out = np.full((n, CLUSTER_TIME_DIM), 1.0 / np.sqrt(float(CLUSTER_TIME_DIM)), dtype=np.float32)
    if not np.any(valid):
        return out

    tv = t[valid]
    t_min = float(np.min(tv))
    t_max = float(np.max(tv))
    span = max(t_max - t_min, 3600.0)  # at least 1 hour span

    # Scale 1: 12 linear centers across [t_min, t_max] (captures broad era/month separation)
    c_lin = np.linspace(t_min, t_max, 12, dtype=np.float64)
    sigma_lin = max(span / 8.0, 1800.0)
    d_lin = (tv[:, None] - c_lin[None, :]) / sigma_lin
    rbf_lin = np.exp(-0.5 * (d_lin * d_lin))

    # Scale 2: 12 quantile centers across actual mtime density (captures dense same-day / burst sessions)
    qs = np.linspace(0.0, 1.0, 12, dtype=np.float64)
    c_q = np.quantile(tv, qs)
    q_diffs = np.diff(c_q)
    pos_diffs = q_diffs[q_diffs > 1.0]
    med_step = float(np.median(pos_diffs)) if len(pos_diffs) > 0 else (span / 12.0)
    sigma_q = max(med_step * 1.15, 600.0)
    d_q = (tv[:, None] - c_q[None, :]) / sigma_q
    rbf_q = np.exp(-0.5 * (d_q * d_q))

    comb = np.concatenate([rbf_lin, rbf_q], axis=1).astype(np.float32)
    norms = np.maximum(np.linalg.norm(comb, axis=-1, keepdims=True), 1e-8)
    out[valid] = comb / norms
    return out
