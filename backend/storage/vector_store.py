"""Memory-mapped float16 vector store for SigLIP 2 global + DINOv2 global & 1+4 local tiles."""

from __future__ import annotations

import gc
import json
import threading
from pathlib import Path
from typing import Any

import numpy as np


def _l2_normalize(x: np.ndarray) -> np.ndarray:
    x32 = x.astype(np.float32, copy=False)
    norms = np.linalg.norm(x32, axis=-1, keepdims=True)
    norms = np.maximum(norms, 1e-8)
    return x32 / norms


class VectorStore:
    """
    Stores normalized float16 embeddings in portable memory-mapped binary files:
      - siglip.fp16.bin  : shape (capacity, siglip_dim)
      - dino.fp16.bin    : shape (capacity, dino_dim)
      - tiles.fp16.bin   : shape (capacity, 4, dino_dim)  -- 4 overlapping quadrant tiles
      - ids.int64.bin    : shape (capacity,) -> maps embedding_idx -> images.id

    On 48GB RAM, 1,000,000 images use ~1.5GB (SigLIP) + ~1.5GB (DINO) + ~3GB (tiles, dim=384)
    and execute cosine search / tag matrix multiplication in milliseconds.
    """

    def __init__(
        self,
        vec_dir: Path,
        siglip_dim: int = 768,
        dino_dim: int = 384,
        num_tiles: int = 4,
    ) -> None:
        self.vec_dir = Path(vec_dir)
        self.vec_dir.mkdir(parents=True, exist_ok=True)
        self.meta_path = self.vec_dir / "meta.json"
        self._lock = threading.RLock()

        self.siglip_dim = siglip_dim
        self.dino_dim = dino_dim
        self.num_tiles = num_tiles
        self.count = 0
        self.capacity = 0

        self._siglip: np.memmap | None = None
        self._dino: np.memmap | None = None
        self._tiles: np.memmap | None = None
        self._ids: np.memmap | None = None

        self._load_or_init()

    def _paths(self) -> tuple[Path, Path, Path, Path]:
        return (
            self.vec_dir / "siglip.fp16.bin",
            self.vec_dir / "dino.fp16.bin",
            self.vec_dir / "tiles.fp16.bin",
            self.vec_dir / "ids.int64.bin",
        )

    def _save_meta(self) -> None:
        self.meta_path.write_text(
            json.dumps(
                {
                    "siglip_dim": self.siglip_dim,
                    "dino_dim": self.dino_dim,
                    "num_tiles": self.num_tiles,
                    "count": self.count,
                    "capacity": self.capacity,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    def _load_or_init(self) -> None:
        if self.meta_path.exists():
            meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
            self.siglip_dim = int(meta["siglip_dim"])
            self.dino_dim = int(meta["dino_dim"])
            self.num_tiles = int(meta.get("num_tiles", 4))
            self.count = int(meta["count"])
            self.capacity = int(meta["capacity"])
            if self.capacity > 0:
                self._open_memmaps("r+")
        else:
            self._allocate(4096)

    def _close_memmaps(self) -> None:
        arrs = [self._siglip, self._dino, self._tiles, self._ids]
        self._siglip = None
        self._dino = None
        self._tiles = None
        self._ids = None
        for arr in arrs:
            if arr is not None:
                try:
                    arr.flush()
                except Exception:
                    pass
                try:
                    mm = getattr(arr, "_mmap", None)
                    del arr
                    if mm is not None:
                        mm.close()
                except Exception:
                    pass
        arrs.clear()
        gc.collect()

    def _open_memmaps(self, mode: str) -> None:
        p_sig, p_dino, p_tile, p_ids = self._paths()
        self._siglip = np.memmap(p_sig, dtype=np.float16, mode=mode, shape=(self.capacity, self.siglip_dim))
        self._dino = np.memmap(p_dino, dtype=np.float16, mode=mode, shape=(self.capacity, self.dino_dim))
        self._tiles = np.memmap(
            p_tile, dtype=np.float16, mode=mode, shape=(self.capacity, self.num_tiles, self.dino_dim)
        )
        self._ids = np.memmap(p_ids, dtype=np.int64, mode=mode, shape=(self.capacity,))

    def _allocate(self, new_capacity: int) -> None:
        p_sig, p_dino, p_tile, p_ids = self._paths()
        old_count = self.count
        old_sig = old_dino = old_tiles = old_ids = None
        if old_count > 0 and self._siglip is not None:
            old_sig = np.array(self._siglip[:old_count], copy=True)
            old_dino = np.array(self._dino[:old_count], copy=True)
            old_tiles = np.array(self._tiles[:old_count], copy=True)
            old_ids = np.array(self._ids[:old_count], copy=True)

        self._close_memmaps()
        self.capacity = new_capacity

        self._siglip = np.memmap(p_sig, dtype=np.float16, mode="w+", shape=(self.capacity, self.siglip_dim))
        self._dino = np.memmap(p_dino, dtype=np.float16, mode="w+", shape=(self.capacity, self.dino_dim))
        self._tiles = np.memmap(
            p_tile, dtype=np.float16, mode="w+", shape=(self.capacity, self.num_tiles, self.dino_dim)
        )
        self._ids = np.memmap(p_ids, dtype=np.int64, mode="w+", shape=(self.capacity,))

        if old_count > 0 and old_sig is not None:
            self._siglip[:old_count] = old_sig
            self._dino[:old_count] = old_dino
            self._tiles[:old_count] = old_tiles
            self._ids[:old_count] = old_ids
            del old_sig, old_dino, old_tiles, old_ids
            self.flush()
            gc.collect()

        self._save_meta()

    def ensure_dims(self, siglip_dim: int, dino_dim: int) -> None:
        with self._lock:
            if self.count == 0 and (siglip_dim != self.siglip_dim or dino_dim != self.dino_dim):
                self.siglip_dim = siglip_dim
                self.dino_dim = dino_dim
                self._allocate(max(4096, self.capacity))

    def append_batch(
        self,
        image_ids: list[int],
        siglip_vecs: np.ndarray,
        dino_vecs: np.ndarray | None = None,
        tile_vecs: np.ndarray | None = None,
        *,
        flush_disk: bool = True,
    ) -> list[int]:
        """Append normalized embeddings and return assigned embedding_idx list."""
        n = len(image_ids)
        if n == 0:
            return []
        with self._lock:
            if self.count + n > self.capacity:
                grow = max(self.capacity * 2, self.count + n + 4096)
                if grow - self.capacity > 262144:
                    grow = self.count + n + 131072
                self._allocate(grow)

            start = self.count
            end = start + n
            assert self._siglip is not None and self._dino is not None and self._tiles is not None and self._ids is not None

            self._ids[start:end] = np.asarray(image_ids, dtype=np.int64)
            self._siglip[start:end] = _l2_normalize(siglip_vecs).astype(np.float16)

            if dino_vecs is not None:
                self._dino[start:end] = _l2_normalize(dino_vecs).astype(np.float16)
            else:
                self._dino[start:end] = 0

            if tile_vecs is not None:
                self._tiles[start:end] = _l2_normalize(tile_vecs).astype(np.float16)
            else:
                self._tiles[start:end] = 0

            self.count = end
            if flush_disk:
                self.flush()
            self._save_meta()
            return list(range(start, end))

    def flush(self) -> None:
        for arr in (self._siglip, self._dino, self._tiles, self._ids):
            if arr is not None:
                arr.flush()

    def flush_and_save(self) -> None:
        with self._lock:
            self.flush()
            self._save_meta()

    def id_to_index_map(self) -> dict[int, int]:
        with self._lock:
            if self.count == 0 or self._ids is None:
                return {}
            ids = np.asarray(self._ids[: self.count])
            return {int(img_id): idx for idx, img_id in enumerate(ids)}

    def search_siglip(
        self, query_vec: np.ndarray, top_k: int = 500, min_score: float = -1.0
    ) -> dict[int, float]:
        """Chunked BLAS cosine search over all SigLIP embeddings (milliseconds on 48GB RAM)."""
        with self._lock:
            if self.count == 0 or self._siglip is None or self._ids is None:
                return {}
            q = _l2_normalize(query_vec.reshape(1, -1))[0]  # (D,) float32
            chunk_size = 32768
            all_scores = np.empty(self.count, dtype=np.float32)
            for s in range(0, self.count, chunk_size):
                e = min(s + chunk_size, self.count)
                mat = self._siglip[s:e].astype(np.float32)
                all_scores[s:e] = mat @ q

            k = min(top_k, self.count)
            if k <= 0:
                return {}
            top_idx = np.argpartition(all_scores, -k)[-k:]
            top_idx = top_idx[np.argsort(all_scores[top_idx])[::-1]]

            ids = self._ids
            res: dict[int, float] = {}
            for idx in top_idx:
                sc = float(all_scores[idx])
                if sc >= min_score:
                    res[int(ids[idx])] = sc
            return res

    def score_siglip_matrix(
        self, prompt_matrix: np.ndarray, start_idx: int = 0, end_idx: int | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute (image_ids, scores[N, M]) against M normalized text vectors."""
        with self._lock:
            if self.count == 0 or self._siglip is None or self._ids is None:
                return np.empty(0, dtype=np.int64), np.empty((0, 0), dtype=np.float32)
            e = min(self.count, end_idx) if end_idx is not None else self.count
            p = _l2_normalize(prompt_matrix)  # (M, D)
            mat = self._siglip[start_idx:e].astype(np.float32)
            scores = mat @ p.T
            ids = np.array(self._ids[start_idx:e], copy=True)
            return ids, scores

    def search_sample_multimodal(
        self,
        query_siglip: np.ndarray | None,
        query_dino: np.ndarray | None,
        top_k: int = 2000,
        siglip_weight: float = 0.35,
        dino_global_weight: float = 0.25,
        dino_tile_weight: float = 0.40,
    ) -> list[dict[str, Any]]:
        """
        Precision MaxSim sample search across SigLIP global + DINOv2 global + 1+4 local tiles.
        Returns list of {image_id, score, best_tile, emb_idx} sorted descending.
        """
        with self._lock:
            if self.count == 0 or self._ids is None:
                return []

            n = self.count
            total_scores = np.zeros(n, dtype=np.float32)
            best_tiles = np.full(n, -1, dtype=np.int8)
            weight_sum = 0.0
            chunk_size = 32768

            if query_siglip is not None and len(query_siglip) > 0 and self._siglip is not None:
                qs = _l2_normalize(query_siglip)  # (Q, Ds)
                for s in range(0, n, chunk_size):
                    e = min(s + chunk_size, n)
                    mat = self._siglip[s:e].astype(np.float32)
                    sims = (mat @ qs.T).max(axis=1)
                    total_scores[s:e] += siglip_weight * sims
                weight_sum += siglip_weight

            if query_dino is not None and len(query_dino) > 0 and self._dino is not None and self._tiles is not None:
                qd = _l2_normalize(query_dino)  # (Q, Dd)
                has_dino = bool(np.any(self._dino[0] != 0))
                if has_dino:
                    for s in range(0, n, chunk_size):
                        e = min(s + chunk_size, n)
                        g_mat = self._dino[s:e].astype(np.float32)
                        g_sims = (g_mat @ qd.T).max(axis=1)
                        total_scores[s:e] += dino_global_weight * g_sims

                        # Local 4 tiles MaxSim: (B, 4, D) @ (D, Q) -> (B, 4, Q)
                        t_mat = self._tiles[s:e].astype(np.float32)
                        t_sims = np.einsum("btd,qd->btq", t_mat, qd).max(axis=2)  # (B, 4)
                        tile_best_idx = np.argmax(t_sims, axis=1)
                        tile_best_val = t_sims[np.arange(e - s), tile_best_idx]
                        total_scores[s:e] += dino_tile_weight * np.maximum(tile_best_val, g_sims)
                        best_tiles[s:e] = np.where(tile_best_val > g_sims, tile_best_idx, -1).astype(np.int8)
                    weight_sum += dino_global_weight + dino_tile_weight

            if weight_sum > 0:
                total_scores /= weight_sum

            k = min(top_k, n)
            top_idx = np.argpartition(total_scores, -k)[-k:]
            top_idx = top_idx[np.argsort(total_scores[top_idx])[::-1]]

            ids = self._ids
            return [
                {
                    "image_id": int(ids[idx]),
                    "emb_idx": int(idx),
                    "score": round(float(total_scores[idx]), 4),
                    "best_tile": int(best_tiles[idx]),
                }
                for idx in top_idx
            ]

    def get_combined_features(self, emb_indices: list[int] | np.ndarray) -> np.ndarray:
        """Return concatenated normalized [SigLIP, DINO_global, DINO_tile_mean] for active learning."""
        with self._lock:
            idx = np.asarray(emb_indices, dtype=np.int64)
            assert self._siglip is not None and self._dino is not None and self._tiles is not None
            s_feat = self._siglip[idx].astype(np.float32)
            d_feat = self._dino[idx].astype(np.float32)
            t_feat = self._tiles[idx].astype(np.float32).mean(axis=1)
            return np.concatenate([s_feat, d_feat, t_feat], axis=1)

    def has_dino(self) -> bool:
        """Check whether non-zero DINOv2 embeddings exist in the store."""
        with self._lock:
            if self.count == 0 or self._dino is None:
                return False
            sample_n = min(self.count, 64)
            step = max(1, self.count // sample_n)
            sample = self._dino[: self.count : step]
            return bool(np.any(sample != 0))

    def get_clustering_features(
        self,
        *,
        dino_weight: float = 0.45,
        indices: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, bool]:
        """
        Build L2-normalized float32 feature matrix for visual clustering:
        weighted fusion [sqrt(1-w)*SigLIP2, sqrt(w)*DINOv2] so dot product equals exact
        weighted cosine similarity (1-w)*cos_siglip + w*cos_dino.
        Returns (image_ids, features_f32, used_dino).
        """
        with self._lock:
            if self.count == 0 or self._siglip is None or self._ids is None:
                return (
                    np.empty(0, dtype=np.int64),
                    np.empty((0, self.siglip_dim), dtype=np.float32),
                    False,
                )

            w = float(min(1.0, max(0.0, dino_weight)))
            use_dino = w > 1e-4 and self.has_dino() and self._dino is not None

            if indices is None:
                n = self.count
                ids = np.array(self._ids[:n], copy=True)
            else:
                idx_arr = np.asarray(indices, dtype=np.int64)
                n = len(idx_arr)
                if n == 0:
                    return (
                        np.empty(0, dtype=np.int64),
                        np.empty((0, self.siglip_dim), dtype=np.float32),
                        False,
                    )
                ids = np.array(self._ids[idx_arr], copy=True)

            chunk_size = 32768
            if not use_dino:
                mat = np.empty((n, self.siglip_dim), dtype=np.float32)
                for s in range(0, n, chunk_size):
                    e = min(s + chunk_size, n)
                    raw = self._siglip[s:e] if indices is None else self._siglip[idx_arr[s:e]]
                    mat[s:e] = _l2_normalize(raw)
                return ids, mat, False

            assert self._dino is not None
            if w >= 1.0 - 1e-4:
                mat = np.empty((n, self.dino_dim), dtype=np.float32)
                for s in range(0, n, chunk_size):
                    e = min(s + chunk_size, n)
                    raw = self._dino[s:e] if indices is None else self._dino[idx_arr[s:e]]
                    mat[s:e] = _l2_normalize(raw)
                return ids, mat, True

            ws = float(np.sqrt(1.0 - w))
            wd = float(np.sqrt(w))
            dim = self.siglip_dim + self.dino_dim
            mat = np.empty((n, dim), dtype=np.float32)
            for s in range(0, n, chunk_size):
                e = min(s + chunk_size, n)
                if indices is None:
                    s_raw = self._siglip[s:e].astype(np.float32)
                    d_raw = self._dino[s:e].astype(np.float32)
                else:
                    sub = idx_arr[s:e]
                    s_raw = self._siglip[sub].astype(np.float32)
                    d_raw = self._dino[sub].astype(np.float32)
                s_norm = _l2_normalize(s_raw)
                d_norms = np.linalg.norm(d_raw, axis=-1, keepdims=True)
                has_d = d_norms > 1e-6
                d_norm = np.where(has_d, d_raw / np.maximum(d_norms, 1e-8), 0.0)
                mat[s:e, : self.siglip_dim] = s_norm * ws
                mat[s:e, self.siglip_dim :] = d_norm * wd
                # Re-normalize rows (critical if any row had missing DINOv2 vector)
                row_norms = np.maximum(np.linalg.norm(mat[s:e], axis=-1, keepdims=True), 1e-8)
                mat[s:e] /= row_norms
            return ids, mat, True

    def get_siglip_slice(self, start: int = 0, end: int | None = None) -> tuple[np.ndarray, np.ndarray]:
        with self._lock:
            if self.count == 0 or self._siglip is None or self._ids is None:
                return np.empty(0, dtype=np.int64), np.empty((0, self.siglip_dim), dtype=np.float32)
            e = min(self.count, end) if end is not None else self.count
            return (
                np.array(self._ids[start:e], copy=True),
                self._siglip[start:e].astype(np.float32),
            )

    def stats(self) -> dict[str, Any]:
        with self._lock:
            disk = sum(p.stat().st_size for p in self._paths() if p.exists())
            return {
                "count": self.count,
                "capacity": self.capacity,
                "siglip_dim": self.siglip_dim,
                "dino_dim": self.dino_dim,
                "disk_bytes": disk,
            }

    def close(self) -> None:
        with self._lock:
            self._close_memmaps()
