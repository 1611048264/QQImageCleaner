"""Windows-safe auto-growing LMDB thumbnail store (avoids NTFS pre-allocation & 1M small files)."""

from __future__ import annotations

import struct
import threading
from pathlib import Path

import lmdb


INITIAL_MAP_SIZE = 64 * 1024 * 1024  # 64 MB initial (never pre-allocates 50GB on Windows!)
GROW_STEP_MAX = 1024 * 1024 * 1024  # Grow by up to +1 GB per resize once large


def _encode_key(image_id: int) -> bytes:
    return struct.pack(">Q", image_id)


class ThumbStore:
    """Stores 256px WebP thumbnails in an auto-resizing LMDB database."""

    def __init__(self, lmdb_dir: Path) -> None:
        self.lmdb_dir = Path(lmdb_dir)
        self.lmdb_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._map_size = self._detect_initial_map_size()
        self._env = self._open_env(self._map_size)

    def _detect_initial_map_size(self) -> int:
        data_file = self.lmdb_dir / "data.mdb"
        if data_file.exists():
            current = data_file.stat().st_size
            return max(INITIAL_MAP_SIZE, current + 32 * 1024 * 1024)
        return INITIAL_MAP_SIZE

    def _open_env(self, map_size: int) -> lmdb.Environment:
        return lmdb.open(
            str(self.lmdb_dir),
            map_size=map_size,
            max_dbs=1,
            subdir=True,
            sync=False,
            metasync=False,
            writemap=False,
            readahead=False,
            max_readers=128,
        )

    def _grow(self) -> None:
        increment = min(self._map_size, GROW_STEP_MAX)
        self._map_size += max(increment, 64 * 1024 * 1024)
        self._env.set_mapsize(self._map_size)

    def put(self, image_id: int, webp_bytes: bytes) -> None:
        self.put_many([(image_id, webp_bytes)])

    def put_many(self, items: list[tuple[int, bytes]]) -> None:
        if not items:
            return
        with self._lock:
            while True:
                try:
                    with self._env.begin(write=True) as txn:
                        for image_id, data in items:
                            txn.put(_encode_key(image_id), data)
                    return
                except lmdb.MapFullError:
                    self._grow()

    def get(self, image_id: int) -> bytes | None:
        with self._lock:
            env = self._env
            if env is None:
                return None
            try:
                with env.begin(write=False) as txn:
                    val = txn.get(_encode_key(image_id))
                    return bytes(val) if val is not None else None
            except lmdb.Error:
                return None

    def delete_many(self, image_ids: list[int]) -> None:
        if not image_ids:
            return
        with self._lock:
            if self._env is None:
                return
            with self._env.begin(write=True) as txn:
                for image_id in image_ids:
                    txn.delete(_encode_key(image_id))

    def stats(self) -> dict[str, int]:
        with self._lock:
            if self._env is None:
                return {"entries": 0, "disk_bytes": 0, "map_size": 0}
            st = self._env.stat()
            data_file = self.lmdb_dir / "data.mdb"
            disk_bytes = data_file.stat().st_size if data_file.exists() else 0
            return {
                "entries": int(st.get("entries", 0)),
                "disk_bytes": int(disk_bytes),
                "map_size": int(self._map_size),
            }

    def close(self) -> None:
        with self._lock:
            env = self._env
            self._env = None  # type: ignore[assignment]
            if env is not None:
                try:
                    env.sync()
                except Exception:
                    pass
                try:
                    env.close()
                except Exception:
                    pass
