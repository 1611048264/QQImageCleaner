"""Million-scale SQLite metadata, tag graph, FTS5 OCR index, and sample project storage."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
import weakref
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

# Stage completion bitmask flags on images.stage_flags
STAGE_SCANNED = 1 << 0
STAGE_EMBEDDED = 1 << 1
STAGE_WD14 = 1 << 2
STAGE_NSFW3D = 1 << 3
STAGE_RAM = 1 << 4
STAGE_OCR = 1 << 5
STAGE_CLUSTERED = 1 << 6

_FORMAT_GROUP_SQL = """(CASE
    WHEN lower(i.real_ext) IN ('.jpg', '.jpeg', 'jpg', 'jpeg') THEN 'jpg'
    WHEN lower(i.real_ext) IN ('.png', 'png') THEN 'png'
    WHEN lower(i.real_ext) IN ('.webp', 'webp') THEN 'webp'
    WHEN lower(i.real_ext) IN ('.gif', 'gif') THEN 'gif'
    WHEN lower(i.real_ext) IN ('.bmp', 'bmp') THEN 'bmp'
    WHEN lower(i.real_ext) IN ('.tif', '.tiff', 'tif', 'tiff') THEN 'tiff'
    WHEN lower(i.real_ext) IN ('.avif', 'avif') THEN 'avif'
    WHEN lower(i.real_ext) IN ('.heic', '.heif', 'heic', 'heif') THEN 'heic'
    ELSE 'other'
END)"""

_EXT_MISMATCH_SQL = """(i.real_ext != '' AND (
    (lower(i.real_ext) IN ('.jpg', '.jpeg') AND lower(i.filename) NOT LIKE '%.jpg' AND lower(i.filename) NOT LIKE '%.jpeg')
    OR (lower(i.real_ext) = '.png' AND lower(i.filename) NOT LIKE '%.png')
    OR (lower(i.real_ext) = '.webp' AND lower(i.filename) NOT LIKE '%.webp')
    OR (lower(i.real_ext) = '.gif' AND lower(i.filename) NOT LIKE '%.gif')
    OR (lower(i.real_ext) = '.bmp' AND lower(i.filename) NOT LIKE '%.bmp')
    OR (lower(i.real_ext) IN ('.tif', '.tiff') AND lower(i.filename) NOT LIKE '%.tif' AND lower(i.filename) NOT LIKE '%.tiff')
    OR (lower(i.real_ext) = '.avif' AND lower(i.filename) NOT LIKE '%.avif')
    OR (lower(i.real_ext) IN ('.heic', '.heif') AND lower(i.filename) NOT LIKE '%.heic' AND lower(i.filename) NOT LIKE '%.heif')
))"""


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS scan_roots (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    path TEXT UNIQUE NOT NULL,
    root_type TEXT NOT NULL DEFAULT 'auto',
    total_files INTEGER NOT NULL DEFAULT 0,
    last_scan_at REAL NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS images (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    path TEXT UNIQUE NOT NULL,
    filename TEXT NOT NULL DEFAULT '',
    rel_month TEXT NOT NULL DEFAULT '',
    source_type TEXT NOT NULL DEFAULT 'other',
    file_size INTEGER NOT NULL DEFAULT 0,
    mtime REAL NOT NULL DEFAULT 0,
    real_ext TEXT NOT NULL DEFAULT '',
    width INTEGER NOT NULL DEFAULT 0,
    height INTEGER NOT NULL DEFAULT 0,
    aspect_ratio REAL NOT NULL DEFAULT 1.0,
    is_animated INTEGER NOT NULL DEFAULT 0,
    frame_count INTEGER NOT NULL DEFAULT 1,
    has_exif INTEGER NOT NULL DEFAULT 0,
    has_ai_meta INTEGER NOT NULL DEFAULT 0,
    blake3_hash TEXT NOT NULL DEFAULT '',
    phash INTEGER,
    dup_group_id INTEGER NOT NULL DEFAULT 0,
    dup_count INTEGER NOT NULL DEFAULT 1,
    is_primary_in_dup INTEGER NOT NULL DEFAULT 1,
    corrupted INTEGER NOT NULL DEFAULT 0,

    -- Information density, bloat & aesthetic metrics
    entropy REAL NOT NULL DEFAULT 0.0,
    sharpness REAL NOT NULL DEFAULT 0.0,
    edge_density REAL NOT NULL DEFAULT 0.0,
    bloat_ratio REAL NOT NULL DEFAULT 1.0,
    info_score REAL NOT NULL DEFAULT 50.0,
    waste_score REAL NOT NULL DEFAULT 0.0,
    aesthetic_score REAL NOT NULL DEFAULT 50.0,

    -- Classification & 4-level NSFW rating
    primary_category TEXT NOT NULL DEFAULT 'uncategorized',
    nsfw_rating TEXT NOT NULL DEFAULT 'general',
    nsfw_score REAL NOT NULL DEFAULT 0.0,
    nsfw_medium TEXT NOT NULL DEFAULT 'none',

    -- Clustering, OCR, Vectors, Compression & Review
    cluster_id INTEGER NOT NULL DEFAULT -1,
    user_status TEXT NOT NULL DEFAULT 'unreviewed',
    ocr_text TEXT NOT NULL DEFAULT '',
    embedding_idx INTEGER NOT NULL DEFAULT -1,
    stage_flags INTEGER NOT NULL DEFAULT 0,
    compressed INTEGER NOT NULL DEFAULT 0,
    orig_file_size INTEGER NOT NULL DEFAULT 0,
    compressed_at REAL NOT NULL DEFAULT 0,
    compress_note TEXT NOT NULL DEFAULT '',
    created_at REAL NOT NULL DEFAULT 0
);

CREATE VIRTUAL TABLE IF NOT EXISTS images_fts USING fts5(
    filename,
    ocr_text,
    tokenize='unicode61'
);

CREATE TABLE IF NOT EXISTS tags (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT UNIQUE NOT NULL,
    zh_name TEXT NOT NULL DEFAULT '',
    namespace TEXT NOT NULL DEFAULT 'general'
);

CREATE TABLE IF NOT EXISTS image_tags (
    image_id INTEGER NOT NULL,
    tag_id INTEGER NOT NULL,
    score REAL NOT NULL DEFAULT 1.0,
    source TEXT NOT NULL DEFAULT 'rule',
    PRIMARY KEY (image_id, tag_id)
);

CREATE TABLE IF NOT EXISTS sample_projects (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT UNIQUE NOT NULL,
    description TEXT NOT NULL DEFAULT '',
    target_tag TEXT NOT NULL DEFAULT '',
    classifier_meta TEXT NOT NULL DEFAULT '{}',
    created_at REAL NOT NULL DEFAULT 0,
    updated_at REAL NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS sample_items (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    project_id INTEGER NOT NULL,
    file_path TEXT NOT NULL,
    crop_box TEXT NOT NULL DEFAULT '[0,0,1,1]',
    use_fg_mask INTEGER NOT NULL DEFAULT 0,
    created_at REAL NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS sample_labels (
    project_id INTEGER NOT NULL,
    image_id INTEGER NOT NULL,
    label INTEGER NOT NULL,
    updated_at REAL NOT NULL DEFAULT 0,
    PRIMARY KEY (project_id, image_id)
);

CREATE TABLE IF NOT EXISTS export_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    mode TEXT NOT NULL,
    target_dir TEXT NOT NULL,
    item_count INTEGER NOT NULL DEFAULT 0,
    total_bytes INTEGER NOT NULL DEFAULT 0,
    manifest_path TEXT NOT NULL DEFAULT '',
    created_at REAL NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS nsfw_manual_labels (
    image_id INTEGER PRIMARY KEY,
    rating TEXT NOT NULL,
    medium TEXT NOT NULL DEFAULT 'auto',
    updated_at REAL NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS category_manual_labels (
    image_id INTEGER PRIMARY KEY,
    category TEXT NOT NULL,
    updated_at REAL NOT NULL DEFAULT 0
);

-- High-selectivity indexes for million-scale filtering
CREATE INDEX IF NOT EXISTS idx_images_status ON images(user_status);
CREATE INDEX IF NOT EXISTS idx_images_category ON images(primary_category);
CREATE INDEX IF NOT EXISTS idx_images_nsfw ON images(nsfw_rating, nsfw_medium);
CREATE INDEX IF NOT EXISTS idx_images_waste ON images(waste_score DESC);
CREATE INDEX IF NOT EXISTS idx_images_info ON images(info_score DESC);
CREATE INDEX IF NOT EXISTS idx_images_aesthetic ON images(aesthetic_score DESC);
CREATE INDEX IF NOT EXISTS idx_images_size ON images(file_size DESC);
CREATE INDEX IF NOT EXISTS idx_images_mtime ON images(mtime DESC);
CREATE INDEX IF NOT EXISTS idx_images_dims ON images(width, height);
CREATE INDEX IF NOT EXISTS idx_images_cluster ON images(cluster_id);
CREATE INDEX IF NOT EXISTS idx_images_blake3 ON images(blake3_hash);
CREATE INDEX IF NOT EXISTS idx_images_dup ON images(dup_group_id, is_primary_in_dup);
CREATE INDEX IF NOT EXISTS idx_images_month ON images(rel_month);
CREATE INDEX IF NOT EXISTS idx_images_emb ON images(embedding_idx);
CREATE INDEX IF NOT EXISTS idx_images_stage ON images(stage_flags);
CREATE INDEX IF NOT EXISTS idx_tags_ns ON tags(namespace);
CREATE INDEX IF NOT EXISTS idx_image_tags_tag ON image_tags(tag_id, score DESC);
CREATE INDEX IF NOT EXISTS idx_image_tags_img ON image_tags(image_id);
"""


class Database:
    """Thread-safe SQLite WAL database tuned for SSD + 48GB RAM."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._local = threading.local()
        self._write_lock = threading.RLock()
        # Track (weak_thread_ref, conn) by thread ident so dead worker threads' SQLite connections
        # (and their page caches) are reaped automatically instead of leaking RAM forever!
        self._thread_conns: dict[int, tuple[weakref.ReferenceType[threading.Thread], sqlite3.Connection]] = {}
        self._tag_cache: dict[str, int] = {}
        self._init_db()

    def _reap_dead_locked(self) -> int:
        dead_keys: list[int] = []
        for tid, (tref, _conn) in self._thread_conns.items():
            t = tref()
            if t is None or not t.is_alive():
                dead_keys.append(tid)
        for tid in dead_keys:
            pair = self._thread_conns.pop(tid, None)
            if pair is not None:
                try:
                    pair[1].close()
                except Exception:
                    pass
        return len(dead_keys)

    def reap_dead_connections(self) -> int:
        with self._write_lock:
            return self._reap_dead_locked()

    def shrink_memory(self) -> int:
        """Close all dead-thread connections and instruct live SQLite connections to release cached pages."""
        with self._write_lock:
            closed = self._reap_dead_locked()
            cur_conn: sqlite3.Connection | None = getattr(self._local, "conn", None)
            if cur_conn is not None:
                try:
                    cur_conn.execute("PRAGMA shrink_memory;")
                except Exception:
                    pass
            return closed

    def _connect(self) -> sqlite3.Connection:
        conn: sqlite3.Connection | None = getattr(self._local, "conn", None)
        if conn is None:
            conn = sqlite3.connect(
                str(self.db_path),
                timeout=30.0,
                check_same_thread=False,
            )
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA synchronous=NORMAL;")
            conn.execute("PRAGMA temp_store=MEMORY;")
            conn.execute("PRAGMA cache_size=-16384;")  # 16 MB page cache per live thread (8x leaner than 128 MB!)
            conn.execute("PRAGMA mmap_size=67108864;")  # 64 MB shared mmap
            conn.execute("PRAGMA busy_timeout=30000;")
            self._local.conn = conn
            cur_thread = threading.current_thread()
            tid = threading.get_ident()
            with self._write_lock:
                self._reap_dead_locked()
                old = self._thread_conns.get(tid)
                if old is not None and old[1] is not conn:
                    try:
                        old[1].close()
                    except Exception:
                        pass
                self._thread_conns[tid] = (weakref.ref(cur_thread), conn)
        return conn

    def _init_db(self) -> None:
        with self._write_lock:
            conn = self._connect()
            conn.executescript(SCHEMA_SQL)
            # Lossless schema auto-migration for existing databases (compression tracking columns)
            existing_cols = {str(r["name"]) for r in conn.execute("PRAGMA table_info(images)").fetchall()}
            migrations = [
                ("compressed", "INTEGER NOT NULL DEFAULT 0"),
                ("orig_file_size", "INTEGER NOT NULL DEFAULT 0"),
                ("compressed_at", "REAL NOT NULL DEFAULT 0"),
                ("compress_note", "TEXT NOT NULL DEFAULT ''"),
                ("paired_video_path", "TEXT NOT NULL DEFAULT ''"),
                ("paired_video_size", "INTEGER NOT NULL DEFAULT 0"),
            ]
            for col_name, col_def in migrations:
                if col_name not in existing_cols:
                    conn.execute(f"ALTER TABLE images ADD COLUMN {col_name} {col_def}")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_images_compressed ON images(compressed)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_images_orig_size ON images(orig_file_size DESC)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_images_real_ext ON images(real_ext)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_images_paired_video_size ON images(paired_video_size DESC)")
            # Auto-heal static high-res camera MPO JPEGs / TIFFs previously mis-flagged as animated due to n_frames > 1
            conn.execute(
                """
                UPDATE images
                SET is_animated = 0, frame_count = 1
                WHERE is_animated = 1 AND lower(real_ext) IN ('.jpg', '.jpeg', '.tif', '.tiff', '.bmp')
                """
            )
            # Backfill `attr:ai_generated` tag for any previously scanned image with has_ai_meta = 1
            has_ai_cnt = conn.execute("SELECT 1 FROM images WHERE has_ai_meta = 1 LIMIT 1").fetchone()
            if has_ai_cnt:
                conn.execute(
                    "INSERT OR IGNORE INTO tags(name, zh_name, namespace) VALUES ('attr:ai_generated', '含AI绘图参数', 'attr')"
                )
                ai_trow = conn.execute("SELECT id FROM tags WHERE name='attr:ai_generated'").fetchone()
                if ai_trow:
                    conn.execute(
                        """
                        INSERT OR IGNORE INTO image_tags(image_id, tag_id, score, source)
                        SELECT id, ?, 1.0, 'rule' FROM images WHERE has_ai_meta = 1 AND corrupted = 0
                        """,
                        (int(ai_trow["id"]),),
                    )
            conn.commit()
            self._refresh_tag_cache(conn)

    def _refresh_tag_cache(self, conn: sqlite3.Connection) -> None:
        rows = conn.execute("SELECT id, name FROM tags").fetchall()
        self._tag_cache = {r["name"]: r["id"] for r in rows}

    @contextmanager
    def read(self) -> Iterator[sqlite3.Connection]:
        yield self._connect()

    @contextmanager
    def write(self) -> Iterator[sqlite3.Connection]:
        with self._write_lock:
            conn = self._connect()
            try:
                yield conn
                conn.commit()
            except Exception:
                conn.rollback()
                raise

    def close(self) -> None:
        with self._write_lock:
            for _tref, conn in list(self._thread_conns.values()):
                try:
                    conn.close()
                except Exception:
                    pass
            self._thread_conns.clear()
            self._local = threading.local()

    # ---- Tag Helpers ----

    def ensure_tags(self, tag_defs: list[tuple[str, str, str]]) -> dict[str, int]:
        """Ensure (name, zh_name, namespace) exist and return name->id map."""
        missing = [t for t in tag_defs if t[0] not in self._tag_cache]
        if missing:
            with self.write() as conn:
                conn.executemany(
                    "INSERT OR IGNORE INTO tags(name, zh_name, namespace) VALUES (?, ?, ?)",
                    missing,
                )
                # Update zh_name if previously empty
                for name, zh_name, _ in missing:
                    if zh_name:
                        conn.execute(
                            "UPDATE tags SET zh_name=? WHERE name=? AND zh_name=''",
                            (zh_name, name),
                        )
                self._refresh_tag_cache(conn)
        return {t[0]: self._tag_cache[t[0]] for t in tag_defs if t[0] in self._tag_cache}

    def upsert_image_tags(
        self,
        rows: list[tuple[int, int, float, str]],
        clear_sources: tuple[int, str] | None = None,
    ) -> None:
        """Batch insert/update (image_id, tag_id, score, source)."""
        if not rows and not clear_sources:
            return
        with self.write() as conn:
            if clear_sources:
                conn.execute(
                    "DELETE FROM image_tags WHERE image_id=? AND source=?",
                    clear_sources,
                )
            if rows:
                conn.executemany(
                    """
                    INSERT INTO image_tags(image_id, tag_id, score, source)
                    VALUES (?, ?, ?, ?)
                    ON CONFLICT(image_id, tag_id) DO UPDATE SET
                        score=MAX(excluded.score, image_tags.score),
                        source=excluded.source
                    """,
                    rows,
                )

    def sync_fts_batch(self, image_ids: list[int]) -> None:
        """Update FTS5 index entries for given image IDs."""
        if not image_ids:
            return
        with self.write() as conn:
            for chunk_start in range(0, len(image_ids), 500):
                chunk = image_ids[chunk_start : chunk_start + 500]
                placeholders = ",".join("?" * len(chunk))
                conn.execute(
                    f"DELETE FROM images_fts WHERE rowid IN ({placeholders})",
                    chunk,
                )
                conn.execute(
                    f"""
                    INSERT INTO images_fts(rowid, filename, ocr_text)
                    SELECT id, filename, ocr_text FROM images WHERE id IN ({placeholders})
                    """,
                    chunk,
                )

    # ---- Querying ----

    def query_images(
        self,
        *,
        page: int = 1,
        page_size: int = 80,
        user_status: str | None = None,
        categories: list[str] | None = None,
        nsfw_ratings: list[str] | None = None,
        nsfw_mediums: list[str] | None = None,
        include_tags: list[str] | None = None,
        include_tags_mode: str = "AND",
        exclude_tags: list[str] | None = None,
        min_size: int | None = None,
        max_size: int | None = None,
        min_info: float | None = None,
        max_info: float | None = None,
        min_waste: float | None = None,
        max_waste: float | None = None,
        min_aesthetic: float | None = None,
        max_aesthetic: float | None = None,
        min_dim: int | None = None,
        max_dim: int | None = None,
        min_width: int | None = None,
        max_width: int | None = None,
        min_height: int | None = None,
        max_height: int | None = None,
        min_aspect: float | None = None,
        max_aspect: float | None = None,
        orientation: str | None = None,
        mtime_from: float | None = None,
        mtime_to: float | None = None,
        min_dup_count: int | None = None,
        rel_month: str | None = None,
        cluster_id: int | None = None,
        dup_group_id: int | None = None,
        primary_only: bool = False,
        only_duplicates: bool = False,
        only_extra_duplicates: bool = False,
        only_corrupted: bool = False,
        is_animated: bool | None = None,
        formats: list[str] | None = None,
        ext_mismatch: bool = False,
        compress_mode: str | None = None,  # all | compressed | uncompressed
        video_pair_mode: str | None = None,  # all | paired | orphan_cover | none
        ocr_query: str | None = None,
        preset: str | None = None,
        candidate_scores: dict[int, float] | None = None,
        cluster_sim_scores: dict[int, float] | None = None,
        sort_by: str = "id",
        sort_dir: str = "desc",
        ids_only: bool = False,
    ) -> dict[str, Any]:
        where: list[str] = []
        params: list[Any] = []

        if only_corrupted:
            where.append("i.corrupted = 1")
        else:
            where.append("i.corrupted = 0")

        # Apply smart presets
        if preset == "tiny_junk":
            where.append("(i.primary_category = 'junk_tiny' OR i.file_size < 8192 OR MIN(i.width, i.height) < 128)")
        elif preset == "big_low_info":
            where.append("i.file_size >= 307200 AND i.info_score <= 48")
            if sort_by == "id":
                sort_by = "waste_score"
        elif preset == "memes":
            where.append("(i.primary_category = 'meme' OR i.is_animated = 1 OR i.dup_count >= 3)")
            if sort_by == "id":
                sort_by = "dup_count"
        elif preset == "high_value":
            where.append("i.info_score >= 60 AND i.aesthetic_score >= 62 AND MAX(i.width, i.height) >= 800")
            if sort_by == "id":
                sort_by = "aesthetic_score"
        elif preset == "nsfw_hd":
            where.append("i.nsfw_rating IN ('questionable', 'explicit') AND MAX(i.width, i.height) >= 720")
            if sort_by == "id":
                sort_by = "aesthetic_score"
        elif preset == "duplicates":
            where.append("i.dup_count > 1 AND i.is_primary_in_dup = 0")
            if sort_by == "id":
                sort_by = "file_size"
        elif preset == "nsfw_manual":
            where.append("EXISTS (SELECT 1 FROM nsfw_manual_labels m WHERE m.image_id = i.id)")
        elif preset == "nsfw_uncertain":
            where.append(
                "i.embedding_idx >= 0 AND i.nsfw_score BETWEEN 0.25 AND 0.78 "
                "AND NOT EXISTS (SELECT 1 FROM nsfw_manual_labels m WHERE m.image_id = i.id)"
            )
            if sort_by == "id":
                sort_by = "nsfw_score"

        if user_status and user_status != "all":
            where.append("i.user_status = ?")
            params.append(user_status)

        if categories:
            ph = ",".join("?" * len(categories))
            where.append(f"i.primary_category IN ({ph})")
            params.extend(categories)

        if nsfw_ratings:
            ph = ",".join("?" * len(nsfw_ratings))
            where.append(f"i.nsfw_rating IN ({ph})")
            params.extend(nsfw_ratings)

        if nsfw_mediums:
            ph = ",".join("?" * len(nsfw_mediums))
            where.append(f"i.nsfw_medium IN ({ph})")
            params.extend(nsfw_mediums)

        if min_size is not None:
            where.append("i.file_size >= ?")
            params.append(min_size)
        if max_size is not None:
            where.append("i.file_size <= ?")
            params.append(max_size)
        if min_info is not None:
            where.append("i.info_score >= ?")
            params.append(min_info)
        if max_info is not None:
            where.append("i.info_score <= ?")
            params.append(max_info)
        if min_waste is not None:
            where.append("i.waste_score >= ?")
            params.append(min_waste)
        if max_waste is not None:
            where.append("i.waste_score <= ?")
            params.append(max_waste)
        if min_aesthetic is not None:
            where.append("i.aesthetic_score >= ?")
            params.append(min_aesthetic)
        if max_aesthetic is not None:
            where.append("i.aesthetic_score <= ?")
            params.append(max_aesthetic)
        if min_dim is not None:
            where.append("MAX(i.width, i.height) >= ?")
            params.append(min_dim)
        if max_dim is not None:
            where.append("MAX(i.width, i.height) <= ?")
            params.append(max_dim)
        if min_width is not None:
            where.append("i.width >= ?")
            params.append(int(min_width))
        if max_width is not None:
            where.append("i.width <= ?")
            params.append(int(max_width))
        if min_height is not None:
            where.append("i.height >= ?")
            params.append(int(min_height))
        if max_height is not None:
            where.append("i.height <= ?")
            params.append(int(max_height))
        ar_expr = "(CASE WHEN i.height > 0 THEN (CAST(i.width AS REAL) / i.height) ELSE i.aspect_ratio END)"
        if min_aspect is not None:
            where.append(f"{ar_expr} >= ?")
            params.append(float(min_aspect))
        if max_aspect is not None:
            where.append(f"{ar_expr} <= ?")
            params.append(float(max_aspect))
        if orientation == "landscape":
            where.append(f"i.width > i.height AND {ar_expr} > 1.12")
        elif orientation == "portrait":
            where.append(f"i.height > i.width AND {ar_expr} < 0.89")
        elif orientation == "square":
            where.append(f"i.width > 0 AND i.height > 0 AND {ar_expr} >= 0.89 AND {ar_expr} <= 1.12")
        elif orientation == "long_vertical":
            where.append(f"i.width > 0 AND i.height > 0 AND {ar_expr} <= 0.56")
        elif orientation == "wide_banner":
            where.append(f"i.width > 0 AND i.height > 0 AND {ar_expr} >= 1.9")
        if mtime_from is not None or mtime_to is not None:
            where.append("i.mtime > 0")
        if mtime_from is not None:
            where.append("i.mtime >= ?")
            params.append(float(mtime_from))
        if mtime_to is not None:
            where.append("i.mtime <= ?")
            params.append(float(mtime_to))
        if min_dup_count is not None:
            where.append("i.dup_count >= ?")
            params.append(min_dup_count)
        if rel_month:
            where.append("i.rel_month = ?")
            params.append(rel_month)
        if cluster_id is not None:
            where.append("i.cluster_id = ?")
            params.append(cluster_id)
        if dup_group_id is not None:
            where.append("i.dup_group_id = ?")
            params.append(dup_group_id)
        if primary_only:
            where.append("i.is_primary_in_dup = 1")
        if only_duplicates:
            where.append("i.dup_count > 1")
        if only_extra_duplicates:
            where.append("i.dup_count > 1 AND i.is_primary_in_dup = 0")
        if is_animated is not None:
            where.append("i.is_animated = ?")
            params.append(1 if is_animated else 0)
        if formats:
            clean_fmts = [f.strip().lower().lstrip(".") for f in formats if f and f.strip()]
            norm_map = {"jpeg": "jpg", "tif": "tiff", "heif": "heic"}
            clean_fmts = list(dict.fromkeys(norm_map.get(f, f) for f in clean_fmts))
            if clean_fmts:
                ph = ",".join("?" * len(clean_fmts))
                where.append(f"{_FORMAT_GROUP_SQL} IN ({ph})")
                params.extend(clean_fmts)
        if ext_mismatch:
            where.append(_EXT_MISMATCH_SQL)
        if compress_mode == "compressed":
            where.append("i.compressed = 1")
        elif compress_mode == "uncompressed":
            where.append("i.compressed = 0")
        if video_pair_mode == "paired":
            where.append("i.paired_video_path != ''")
        elif video_pair_mode == "orphan_cover":
            where.append(
                "i.paired_video_path = '' AND EXISTS (SELECT 1 FROM image_tags it JOIN tags t ON t.id = it.tag_id WHERE it.image_id = i.id AND t.name = 'attr:video_cover_orphan')"
            )
        elif video_pair_mode == "none":
            where.append("i.paired_video_path = ''")

        # Tag boolean filtering
        if include_tags:
            if include_tags_mode.upper() == "OR":
                ph = ",".join("?" * len(include_tags))
                where.append(
                    f"""EXISTS (
                        SELECT 1 FROM image_tags it
                        JOIN tags t ON t.id = it.tag_id
                        WHERE it.image_id = i.id AND (t.name IN ({ph}) OR t.zh_name IN ({ph}))
                    )"""
                )
                params.extend(include_tags)
                params.extend(include_tags)
            else:
                for tname in include_tags:
                    where.append(
                        """EXISTS (
                            SELECT 1 FROM image_tags it
                            JOIN tags t ON t.id = it.tag_id
                            WHERE it.image_id = i.id AND (t.name = ? OR t.zh_name = ?)
                        )"""
                    )
                    params.extend([tname, tname])

        if exclude_tags:
            ph = ",".join("?" * len(exclude_tags))
            where.append(
                f"""NOT EXISTS (
                    SELECT 1 FROM image_tags it
                    JOIN tags t ON t.id = it.tag_id
                    WHERE it.image_id = i.id AND (t.name IN ({ph}) OR t.zh_name IN ({ph}))
                )"""
            )
            params.extend(exclude_tags)
            params.extend(exclude_tags)

        # FTS5 OCR / filename query
        if ocr_query and ocr_query.strip():
            q = ocr_query.strip().replace('"', '""')
            where.append(
                "i.id IN (SELECT rowid FROM images_fts WHERE images_fts MATCH ?)"
            )
            params.append(f'"{q}"')

        # Candidate IDs from semantic / sample vector search
        if candidate_scores is not None:
            if not candidate_scores:
                return {"total": 0, "total_bytes": 0, "page": page, "page_size": page_size, "items": []}
            cand_ids = list(candidate_scores.keys())[:5000]
            ph = ",".join("?" * len(cand_ids))
            where.append(f"i.id IN ({ph})")
            params.extend(cand_ids)

        where_sql = " AND ".join(where) if where else "1=1"

        orig_size_expr = "(CASE WHEN i.orig_file_size > 0 THEN i.orig_file_size ELSE i.file_size END)"
        saved_bytes_expr = "(CASE WHEN i.compressed = 1 AND i.orig_file_size > i.file_size THEN (i.orig_file_size - i.file_size) ELSE 0 END)"
        allowed_sorts = {
            "id": "i.id",
            "waste_score": "i.waste_score",
            "info_score": "i.info_score",
            "aesthetic_score": "i.aesthetic_score",
            "file_size": "i.file_size",
            "paired_video_size": "i.paired_video_size",
            "orig_file_size": orig_size_expr,
            "saved_bytes": saved_bytes_expr,
            "compressed_at": "i.compressed_at",
            "mtime": "i.mtime",
            "dup_count": "i.dup_count",
            "nsfw_score": "i.nsfw_score",
            "width": "i.width",
            "height": "i.height",
            "aspect_ratio": ar_expr,
            "real_ext": _FORMAT_GROUP_SQL,
        }
        order_col = allowed_sorts.get(sort_by, "i.id")
        direction = "ASC" if sort_dir.lower() == "asc" else "DESC"
        if sort_by == "dup_group":
            order_clause = (
                "i.dup_count DESC, i.dup_group_id ASC, i.is_primary_in_dup DESC, i.file_size DESC"
                if direction == "DESC"
                else "i.dup_group_id ASC, i.is_primary_in_dup DESC, i.file_size DESC"
            )
        elif sort_by == "real_ext":
            order_clause = f"{_FORMAT_GROUP_SQL} {direction}, i.file_size DESC, i.id DESC"
        else:
            order_clause = f"{order_col} {direction}, i.id DESC"

        with self.read() as conn:
            if ids_only:
                id_rows = conn.execute(f"SELECT i.id FROM images i WHERE {where_sql}", params).fetchall()
                return {
                    "total": len(id_rows),
                    "total_bytes": 0,
                    "page": 1,
                    "page_size": len(id_rows),
                    "items": [{"id": int(r["id"])} for r in id_rows],
                }
            stats = conn.execute(
                f"SELECT COUNT(*) AS cnt, COALESCE(SUM(i.file_size), 0) AS bytes FROM images i WHERE {where_sql}",
                params,
            ).fetchone()
            total = int(stats["cnt"])
            total_bytes = int(stats["bytes"])

            if candidate_scores is not None and sort_by == "score":
                # Fetch matching rows and sort by vector score in Python
                rows = conn.execute(
                    f"SELECT i.* FROM images i WHERE {where_sql}",
                    params,
                ).fetchall()
                items = [dict(r) for r in rows]
                for it in items:
                    it["search_score"] = round(float(candidate_scores.get(it["id"], 0.0)), 4)
                items.sort(key=lambda x: x["search_score"], reverse=(direction == "DESC"))
                start = max(0, (page - 1) * page_size)
                items = items[start : start + page_size]
            elif cluster_sim_scores is not None and sort_by == "cluster_sim":
                # Sort all matching images in the cluster by similarity to cluster centroid (ASC = outliers first!)
                rows = conn.execute(
                    f"SELECT i.* FROM images i WHERE {where_sql}",
                    params,
                ).fetchall()
                items = [dict(r) for r in rows]
                for it in items:
                    it["cluster_sim"] = round(float(cluster_sim_scores.get(it["id"], 1.0)), 4)
                items.sort(key=lambda x: (x["cluster_sim"], x["id"]), reverse=(direction == "DESC"))
                start = max(0, (page - 1) * page_size)
                items = items[start : start + page_size]
            else:
                offset = max(0, (page - 1) * page_size)
                rows = conn.execute(
                    f"SELECT i.* FROM images i WHERE {where_sql} ORDER BY {order_clause} LIMIT ? OFFSET ?",
                    [*params, page_size, offset],
                ).fetchall()
                items = [dict(r) for r in rows]
                if candidate_scores is not None:
                    for it in items:
                        it["search_score"] = round(float(candidate_scores.get(it["id"], 0.0)), 4)
                if cluster_sim_scores is not None:
                    for it in items:
                        if it["id"] in cluster_sim_scores:
                            it["cluster_sim"] = round(float(cluster_sim_scores[it["id"]]), 4)

            # Attach top tags for returned items (chunked to stay within SQLite variable limits)
            if items:
                ids = [it["id"] for it in items]
                tag_map: dict[int, list[dict[str, Any]]] = {}
                for i in range(0, len(ids), 500):
                    chunk = ids[i : i + 500]
                    ph = ",".join("?" * len(chunk))
                    tag_rows = conn.execute(
                        f"""
                        SELECT it.image_id, t.name, t.zh_name, t.namespace, it.score, it.source
                        FROM image_tags it
                        JOIN tags t ON t.id = it.tag_id
                        WHERE it.image_id IN ({ph})
                        ORDER BY it.score DESC
                        """,
                        chunk,
                    ).fetchall()
                    for tr in tag_rows:
                        lst = tag_map.setdefault(tr["image_id"], [])
                        if len(lst) < 12:
                            lst.append(
                                {
                                    "name": tr["name"],
                                    "zh_name": tr["zh_name"] or tr["name"],
                                    "namespace": tr["namespace"],
                                    "score": round(float(tr["score"]), 3),
                                    "source": tr["source"],
                                }
                            )
                for it in items:
                    it["tags"] = tag_map.get(it["id"], [])

        return {
            "total": total,
            "total_bytes": total_bytes,
            "page": page,
            "page_size": page_size,
            "items": items,
        }

    def get_image_detail(self, image_id: int) -> dict[str, Any] | None:
        with self.read() as conn:
            row = conn.execute("SELECT * FROM images WHERE id=?", (image_id,)).fetchone()
            if not row:
                return None
            item = dict(row)
            tags = conn.execute(
                """
                SELECT t.id, t.name, t.zh_name, t.namespace, it.score, it.source
                FROM image_tags it
                JOIN tags t ON t.id = it.tag_id
                WHERE it.image_id = ?
                ORDER BY t.namespace, it.score DESC
                """,
                (image_id,),
            ).fetchall()
            item["tags"] = [dict(t) for t in tags]

            duplicates: list[dict[str, Any]] = []
            if int(item.get("dup_group_id") or 0) > 0 and int(item.get("dup_count") or 1) > 1:
                dup_rows = conn.execute(
                    """
                    SELECT id, path, filename, rel_month, source_type, file_size,
                           width, height, real_ext, blake3_hash, is_primary_in_dup, user_status, mtime
                    FROM images
                    WHERE dup_group_id = ? AND corrupted = 0
                    ORDER BY is_primary_in_dup DESC, file_size DESC, id ASC
                    LIMIT 200
                    """,
                    (item["dup_group_id"],),
                ).fetchall()
                cur_hash = item.get("blake3_hash") or ""
                for dr in dup_rows:
                    d = dict(dr)
                    p_obj = Path(d["path"])
                    d["directory"] = str(p_obj.parent)
                    d["is_current"] = int(d["id"]) == image_id
                    d["match_type"] = "exact" if (cur_hash and d.get("blake3_hash") == cur_hash) else "visual"
                    d.pop("blake3_hash", None)
                    duplicates.append(d)
            item["duplicates"] = duplicates
            man_row = conn.execute(
                "SELECT rating, medium, updated_at FROM nsfw_manual_labels WHERE image_id=?",
                (image_id,),
            ).fetchone()
            item["nsfw_manual"] = man_row is not None
            cat_man_row = conn.execute(
                "SELECT category, updated_at FROM category_manual_labels WHERE image_id=?",
                (image_id,),
            ).fetchone()
            item["category_manual"] = cat_man_row is not None
            vp_str = str(item.get("paired_video_path") or "")
            if vp_str:
                vp_obj = Path(vp_str)
                item["paired_video_exists"] = vp_obj.is_file()
                item["paired_video_name"] = vp_obj.name
                item["paired_video_ext"] = vp_obj.suffix.lower()
            else:
                item["paired_video_exists"] = False
                item["paired_video_name"] = ""
                item["paired_video_ext"] = ""
            return item

    def get_manual_nsfw_ids(self) -> set[int]:
        with self.read() as conn:
            rows = conn.execute("SELECT image_id FROM nsfw_manual_labels").fetchall()
            return {int(r["image_id"]) for r in rows}

    def get_manual_nsfw_stats(self) -> dict[str, int]:
        counts = {"general": 0, "sensitive": 0, "questionable": 0, "explicit": 0, "total": 0}
        with self.read() as conn:
            rows = conn.execute(
                """
                SELECT m.rating, COUNT(*) AS cnt
                FROM nsfw_manual_labels m
                JOIN images i ON i.id = m.image_id
                WHERE i.corrupted = 0
                GROUP BY m.rating
                """
            ).fetchall()
            for r in rows:
                k = str(r["rating"])
                c = int(r["cnt"])
                if k in counts:
                    counts[k] = c
                counts["total"] += c
        return counts

    def set_manual_nsfw_rating(
        self,
        image_ids: list[int],
        rating: str,
        medium: str | None = None,
    ) -> int:
        """Manually label/correct NSFW rating for 1..N images and record them as training ground truth."""
        if not image_ids:
            return 0
        valid_ratings = ("general", "sensitive", "questionable", "explicit")
        if rating == "clear":
            deleted = 0
            with self.write() as conn:
                for i in range(0, len(image_ids), 500):
                    chunk = image_ids[i : i + 500]
                    ph = ",".join("?" * len(chunk))
                    cur = conn.execute(
                        f"DELETE FROM nsfw_manual_labels WHERE image_id IN ({ph})",
                        chunk,
                    )
                    deleted += cur.rowcount
            return deleted

        if rating not in valid_ratings:
            raise ValueError(f"无效的 NSFW 尺度级别: {rating}")

        score_map = {"general": 0.02, "sensitive": 0.35, "questionable": 0.72, "explicit": 0.98}
        tmap = self.ensure_tags(
            [
                ("rating:general", "尺度:全年龄", "rating"),
                ("rating:sensitive", "尺度:微擦边", "rating"),
                ("rating:questionable", "尺度:高擦边(R15)", "rating"),
                ("rating:explicit", "尺度:明确NSFW(R18)", "rating"),
                ("nsfw:2d_anime", "NSFW:二次元插画", "nsfw"),
                ("nsfw:2.5d_cg", "NSFW:3D/CG渲染", "nsfw"),
                ("nsfw:3d_photo", "NSFW:三次元实拍", "nsfw"),
            ]
        )
        now = time.time()
        score = score_map[rating]
        tag_rows: list[tuple[int, int, float, str]] = []
        updated = 0

        with self.write() as conn:
            for i in range(0, len(image_ids), 500):
                chunk = [int(x) for x in image_ids[i : i + 500]]
                ph = ",".join("?" * len(chunk))
                rows = conn.execute(
                    f"SELECT id, primary_category, nsfw_medium FROM images WHERE id IN ({ph})",
                    chunk,
                ).fetchall()
                conn.execute(
                    f"""
                    DELETE FROM image_tags
                    WHERE image_id IN ({ph})
                      AND tag_id IN (SELECT id FROM tags WHERE namespace IN ('rating', 'nsfw'))
                    """,
                    chunk,
                )
                for r in rows:
                    iid = int(r["id"])
                    cat = str(r["primary_category"] or "")
                    cur_med = str(r["nsfw_medium"] or "none")
                    if rating == "general":
                        eff_med = "none"
                    elif medium in ("2d_anime", "2.5d_cg", "3d_photo"):
                        eff_med = str(medium)
                    elif cur_med in ("2d_anime", "2.5d_cg", "3d_photo"):
                        eff_med = cur_med
                    elif cat == "anime_art":
                        eff_med = "2d_anime"
                    elif cat == "cg_3d":
                        eff_med = "2.5d_cg"
                    else:
                        eff_med = "3d_photo"

                    conn.execute(
                        "UPDATE images SET nsfw_rating=?, nsfw_score=?, nsfw_medium=? WHERE id=?",
                        (rating, score, eff_med, iid),
                    )
                    conn.execute(
                        """
                        INSERT INTO nsfw_manual_labels(image_id, rating, medium, updated_at)
                        VALUES (?, ?, ?, ?)
                        ON CONFLICT(image_id) DO UPDATE SET
                            rating=excluded.rating,
                            medium=excluded.medium,
                            updated_at=excluded.updated_at
                        """,
                        (iid, rating, medium or "auto", now),
                    )
                    tag_rows.append((iid, tmap[f"rating:{rating}"], 1.0, "manual"))
                    if eff_med != "none" and f"nsfw:{eff_med}" in tmap:
                        tag_rows.append((iid, tmap[f"nsfw:{eff_med}"], 1.0, "manual"))
                    updated += 1

        if tag_rows:
            self.upsert_image_tags(tag_rows)
        return updated

    def get_manual_category_ids(self) -> set[int]:
        with self.read() as conn:
            rows = conn.execute("SELECT image_id FROM category_manual_labels").fetchall()
            return {int(r["image_id"]) for r in rows}

    def get_manual_category_stats(self) -> dict[str, int]:
        counts: dict[str, int] = {
            "photo": 0,
            "anime_art": 0,
            "cg_3d": 0,
            "screenshot_chat": 0,
            "screenshot_doc": 0,
            "game": 0,
            "meme": 0,
            "ad_promo": 0,
            "junk_tiny": 0,
            "total": 0,
        }
        with self.read() as conn:
            rows = conn.execute(
                """
                SELECT m.category, COUNT(*) AS cnt
                FROM category_manual_labels m
                JOIN images i ON i.id = m.image_id
                WHERE i.corrupted = 0
                GROUP BY m.category
                """
            ).fetchall()
            for r in rows:
                k = str(r["category"] or "")
                c = int(r["cnt"])
                if k in counts:
                    counts[k] = c
                counts["total"] += c
        return counts

    def set_manual_category_labels(self, image_ids: list[int], category: str) -> int:
        """Manually override primary_category and persist to category_manual_labels (or 'clear' lock)."""
        if not image_ids:
            return 0
        cat_zh_map = {
            "photo": "实拍照片",
            "anime_art": "二次元/插画",
            "cg_3d": "3D/游戏CG",
            "screenshot_chat": "聊天/软件截图",
            "screenshot_doc": "干货/文档资料",
            "game": "游戏画面",
            "meme": "表情包/梗图",
            "ad_promo": "广告/二维码",
            "junk_tiny": "小图碎片",
        }
        if category == "clear":
            deleted = 0
            with self.write() as conn:
                for i in range(0, len(image_ids), 500):
                    chunk = [int(x) for x in image_ids[i : i + 500]]
                    ph = ",".join("?" * len(chunk))
                    cur = conn.execute(
                        f"DELETE FROM category_manual_labels WHERE image_id IN ({ph})",
                        chunk,
                    )
                    deleted += cur.rowcount
            return deleted

        if category not in cat_zh_map:
            raise ValueError(f"无效的图像大类: {category}")

        tmap = self.ensure_tags([(f"cat:{category}", cat_zh_map[category], "cat")])
        tid = tmap[f"cat:{category}"]
        now = time.time()
        tag_rows: list[tuple[int, int, float, str]] = []
        updated = 0

        with self.write() as conn:
            for i in range(0, len(image_ids), 500):
                chunk = [int(x) for x in image_ids[i : i + 500]]
                ph = ",".join("?" * len(chunk))
                existing = [
                    int(r["id"])
                    for r in conn.execute(f"SELECT id FROM images WHERE id IN ({ph})", chunk).fetchall()
                ]
                if not existing:
                    continue
                eph = ",".join("?" * len(existing))
                conn.execute(
                    f"UPDATE images SET primary_category=? WHERE id IN ({eph})",
                    [category, *existing],
                )
                conn.execute(
                    f"""
                    DELETE FROM image_tags
                    WHERE image_id IN ({eph})
                      AND tag_id IN (SELECT id FROM tags WHERE namespace = 'cat')
                    """,
                    existing,
                )
                conn.executemany(
                    """
                    INSERT INTO category_manual_labels(image_id, category, updated_at)
                    VALUES (?, ?, ?)
                    ON CONFLICT(image_id) DO UPDATE SET
                        category=excluded.category,
                        updated_at=excluded.updated_at
                    """,
                    [(iid, category, now) for iid in existing],
                )
                for iid in existing:
                    tag_rows.append((iid, tid, 1.0, "manual"))
                updated += len(existing)

        if tag_rows:
            self.upsert_image_tags(tag_rows)
        return updated

    def set_cluster_category(self, cluster_id: int, category: str) -> int:
        """Relabel all non-corrupted images in a cluster and lock them in category_manual_labels."""
        with self.read() as conn:
            rows = conn.execute(
                "SELECT id FROM images WHERE corrupted = 0 AND cluster_id = ?",
                (int(cluster_id),),
            ).fetchall()
        ids = [int(r["id"]) for r in rows]
        if not ids:
            return 0
        return self.set_manual_category_labels(ids, category)

    def remove_images_from_cluster(
        self, image_ids: list[int], *, create_new_cluster: bool = False
    ) -> dict[str, Any]:
        """Remove outlier/mis-clustered images from their current cluster (or split into a new cluster)."""
        clean_ids = sorted({int(x) for x in image_ids})
        if not clean_ids:
            return {"updated": 0, "new_cluster_id": -1}
        updated = 0
        with self.write() as conn:
            target_cid = -1
            if create_new_cluster:
                row = conn.execute("SELECT COALESCE(MAX(cluster_id), -1) AS mx FROM images").fetchone()
                target_cid = max(0, int(row["mx"]) + 1)
            for i in range(0, len(clean_ids), 500):
                chunk = clean_ids[i : i + 500]
                ph = ",".join("?" * len(chunk))
                cur = conn.execute(
                    f"UPDATE images SET cluster_id=? WHERE id IN ({ph})",
                    [target_cid, *chunk],
                )
                updated += cur.rowcount
        return {"updated": updated, "new_cluster_id": target_cid}

    def list_top_resolutions(self, limit: int = 30) -> list[dict[str, Any]]:
        """Return the most frequent exact (width x height) pixel dimensions in the library."""
        lim = max(5, min(100, int(limit)))
        with self.read() as conn:
            rows = conn.execute(
                """
                SELECT width, height, COUNT(*) AS count, COALESCE(SUM(file_size), 0) AS total_bytes
                FROM images
                WHERE corrupted = 0 AND width > 0 AND height > 0
                GROUP BY width, height
                ORDER BY count DESC, total_bytes DESC
                LIMIT ?
                """,
                (lim,),
            ).fetchall()
        out = []
        for r in rows:
            w, h = int(r["width"]), int(r["height"])
            out.append(
                {
                    "width": w,
                    "height": h,
                    "label": f"{w}×{h}",
                    "aspect_ratio": round(w / max(1, h), 2),
                    "count": int(r["count"]),
                    "total_bytes": int(r["total_bytes"]),
                }
            )
        return out

    def list_mtime_months(self, *, limit: int = 48) -> list[dict[str, Any]]:
        """Return image counts grouped by modification-time (mtime) YYYY-MM month in local timezone."""
        from datetime import datetime, timedelta

        lim = max(5, min(200, int(limit)))
        with self.read() as conn:
            rows = conn.execute(
                """
                SELECT
                    strftime('%Y-%m', mtime, 'unixepoch', 'localtime') AS ym,
                    COUNT(*) AS count,
                    COALESCE(SUM(file_size), 0) AS total_bytes,
                    MIN(mtime) AS min_mtime,
                    MAX(mtime) AS max_mtime
                FROM images
                WHERE corrupted = 0 AND mtime > 86400
                GROUP BY ym
                ORDER BY ym DESC
                LIMIT ?
                """,
                (lim,),
            ).fetchall()
        out = []
        for r in rows:
            ym = str(r["ym"] or "")
            if len(ym) != 7 or ym[4] != "-":
                continue
            try:
                y, m = int(ym[:4]), int(ym[5:7])
                dt_start = datetime(y, m, 1)
                dt_end = datetime(y + 1, 1, 1) if m == 12 else datetime(y, m + 1, 1)
                last_day = (dt_end - timedelta(days=1)).day
                out.append(
                    {
                        "month": ym,
                        "start_date": f"{y:04d}-{m:02d}-01",
                        "end_date": f"{y:04d}-{m:02d}-{last_day:02d}",
                        "start_ts": dt_start.timestamp(),
                        "end_ts": dt_end.timestamp() - 0.001,
                        "count": int(r["count"]),
                        "total_bytes": int(r["total_bytes"]),
                        "min_mtime": float(r["min_mtime"] or 0),
                        "max_mtime": float(r["max_mtime"] or 0),
                    }
                )
            except Exception:
                continue
        return out

    def query_matching_image_ids(
        self,
        *,
        user_status: str | None = None,
        categories: list[str] | None = None,
        nsfw_ratings: list[str] | None = None,
        nsfw_mediums: list[str] | None = None,
        include_tags: list[str] | None = None,
        include_tags_mode: str = "AND",
        exclude_tags: list[str] | None = None,
        min_size: int | None = None,
        max_size: int | None = None,
        min_info: float | None = None,
        max_info: float | None = None,
        min_aesthetic: float | None = None,
        min_dim: int | None = None,
        max_dim: int | None = None,
        min_width: int | None = None,
        max_width: int | None = None,
        min_height: int | None = None,
        max_height: int | None = None,
        min_aspect: float | None = None,
        max_aspect: float | None = None,
        orientation: str | None = None,
        mtime_from: float | None = None,
        mtime_to: float | None = None,
        min_dup_count: int | None = None,
        cluster_id: int | None = None,
        dup_group_id: int | None = None,
        primary_only: bool = False,
        only_duplicates: bool = False,
        only_extra_duplicates: bool = False,
        is_animated: bool | None = None,
        formats: list[str] | None = None,
        ext_mismatch: bool = False,
        preset: str | None = None,
        compress_mode: str | None = None,
        video_pair_mode: str | None = None,
        ocr_query: str | None = None,
    ) -> list[int]:
        """Return all alive image IDs matching Gallery filters (used for bulk dimension/filter classification)."""
        res = self.query_images(
            page=1,
            page_size=2_000_000,
            user_status=user_status,
            categories=categories,
            nsfw_ratings=nsfw_ratings,
            nsfw_mediums=nsfw_mediums,
            include_tags=include_tags,
            include_tags_mode=include_tags_mode,
            exclude_tags=exclude_tags,
            min_size=min_size,
            max_size=max_size,
            min_info=min_info,
            max_info=max_info,
            min_aesthetic=min_aesthetic,
            min_dim=min_dim,
            max_dim=max_dim,
            min_width=min_width,
            max_width=max_width,
            min_height=min_height,
            max_height=max_height,
            min_aspect=min_aspect,
            max_aspect=max_aspect,
            orientation=orientation,
            mtime_from=mtime_from,
            mtime_to=mtime_to,
            min_dup_count=min_dup_count,
            cluster_id=cluster_id,
            dup_group_id=dup_group_id,
            primary_only=primary_only,
            only_duplicates=only_duplicates,
            only_extra_duplicates=only_extra_duplicates,
            is_animated=is_animated,
            formats=formats,
            ext_mismatch=ext_mismatch,
            preset=preset,
            compress_mode=compress_mode,
            video_pair_mode=video_pair_mode,
            ocr_query=ocr_query,
            ids_only=True,
        )
        return [int(it["id"]) for it in res["items"]]

    def batch_update_status(self, image_ids: list[int], status: str) -> int:
        if not image_ids or status not in ("unreviewed", "keep", "trash", "ignore"):
            return 0
        with self.write() as conn:
            updated = 0
            for i in range(0, len(image_ids), 500):
                chunk = image_ids[i : i + 500]
                ph = ",".join("?" * len(chunk))
                cur = conn.execute(
                    f"UPDATE images SET user_status=? WHERE id IN ({ph})",
                    [status, *chunk],
                )
                updated += cur.rowcount
            return updated

    def batch_update_status_by_filter(
        self,
        *,
        status: str,
        cluster_id: int | None = None,
        dup_group_id: int | None = None,
        preset: str | None = None,
        keep_primary_in_dup: bool = True,
    ) -> int:
        if status not in ("unreviewed", "keep", "trash", "ignore"):
            return 0
        where = ["corrupted = 0"]
        params: list[Any] = []
        if cluster_id is not None:
            where.append("cluster_id = ?")
            params.append(cluster_id)
        if dup_group_id is not None:
            where.append("dup_group_id = ?")
            params.append(dup_group_id)
            if keep_primary_in_dup and status == "trash":
                where.append("is_primary_in_dup = 0")
        if preset == "tiny_junk":
            where.append("(primary_category = 'junk_tiny' OR file_size < 8192 OR MIN(width, height) < 128)")
        elif preset == "duplicates":
            where.append("dup_count > 1 AND is_primary_in_dup = 0")
        elif preset == "big_low_info":
            where.append("file_size >= 307200 AND info_score <= 48")
        elif preset == "memes":
            where.append("(primary_category = 'meme' OR is_animated = 1 OR dup_count >= 3)")
        elif preset == "high_value":
            where.append("info_score >= 60 AND aesthetic_score >= 62 AND MAX(width, height) >= 800")
        elif preset == "nsfw_hd":
            where.append("nsfw_rating IN ('questionable', 'explicit') AND MAX(width, height) >= 720")

        if len(where) == 1:
            return 0
        with self.write() as conn:
            cur = conn.execute(
                f"UPDATE images SET user_status=? WHERE {' AND '.join(where)}",
                [status, *params],
            )
            return cur.rowcount

    def get_dashboard_stats(self) -> dict[str, Any]:
        with self.read() as conn:
            summary = conn.execute(
                """
                SELECT
                    COUNT(*) AS total_count,
                    COALESCE(SUM(file_size), 0) AS total_bytes,
                    SUM(CASE WHEN corrupted=1 THEN 1 ELSE 0 END) AS corrupted_count,
                    SUM(CASE WHEN dup_count > 1 AND is_primary_in_dup = 0 AND corrupted=0 THEN 1 ELSE 0 END) AS dup_extra_count,
                    COALESCE(SUM(CASE WHEN dup_count > 1 AND is_primary_in_dup = 0 AND corrupted=0 THEN file_size ELSE 0 END), 0) AS dup_extra_bytes,
                    SUM(CASE WHEN (stage_flags & ?) != 0 THEN 1 ELSE 0 END) AS embedded_count,
                    SUM(CASE WHEN (stage_flags & ?) != 0 THEN 1 ELSE 0 END) AS wd14_count,
                    SUM(CASE WHEN (stage_flags & ?) != 0 THEN 1 ELSE 0 END) AS nsfw3d_count,
                    SUM(CASE WHEN (stage_flags & ?) != 0 THEN 1 ELSE 0 END) AS ocr_count,
                    SUM(CASE WHEN cluster_id >= 0 THEN 1 ELSE 0 END) AS clustered_count,
                    SUM(CASE WHEN paired_video_path != '' AND corrupted=0 THEN 1 ELSE 0 END) AS paired_video_count,
                    COALESCE(SUM(CASE WHEN paired_video_path != '' AND corrupted=0 THEN paired_video_size ELSE 0 END), 0) AS paired_video_bytes
                FROM images
                """,
                (STAGE_EMBEDDED, STAGE_WD14, STAGE_NSFW3D, STAGE_OCR),
            ).fetchone()

            by_status = [
                dict(r)
                for r in conn.execute(
                    """
                    SELECT user_status, COUNT(*) AS count, COALESCE(SUM(file_size), 0) AS bytes
                    FROM images WHERE corrupted = 0
                    GROUP BY user_status
                    """
                ).fetchall()
            ]
            by_category = [
                dict(r)
                for r in conn.execute(
                    """
                    SELECT primary_category, COUNT(*) AS count, COALESCE(SUM(file_size), 0) AS bytes
                    FROM images WHERE corrupted = 0
                    GROUP BY primary_category
                    ORDER BY bytes DESC
                    """
                ).fetchall()
            ]
            by_format = [
                dict(r)
                for r in conn.execute(
                    f"""
                    SELECT
                        {_FORMAT_GROUP_SQL} AS format,
                        COUNT(*) AS count,
                        COALESCE(SUM(i.file_size), 0) AS bytes,
                        SUM(CASE WHEN i.is_animated = 1 THEN 1 ELSE 0 END) AS animated_count,
                        SUM(CASE WHEN i.compressed = 1 THEN 1 ELSE 0 END) AS compressed_count
                    FROM images i WHERE i.corrupted = 0
                    GROUP BY format
                    ORDER BY bytes DESC
                    """
                ).fetchall()
            ]
            format_highlights = conn.execute(
                f"""
                SELECT
                    SUM(CASE WHEN {_FORMAT_GROUP_SQL} IN ('png', 'bmp', 'tiff') THEN 1 ELSE 0 END) AS lossless_count,
                    COALESCE(SUM(CASE WHEN {_FORMAT_GROUP_SQL} IN ('png', 'bmp', 'tiff') THEN i.file_size ELSE 0 END), 0) AS lossless_bytes,
                    SUM(CASE WHEN {_EXT_MISMATCH_SQL} THEN 1 ELSE 0 END) AS ext_mismatch_count,
                    COALESCE(SUM(CASE WHEN {_EXT_MISMATCH_SQL} THEN i.file_size ELSE 0 END), 0) AS ext_mismatch_bytes,
                    SUM(CASE WHEN i.is_animated = 1 THEN 1 ELSE 0 END) AS animated_count,
                    COALESCE(SUM(CASE WHEN i.is_animated = 1 THEN i.file_size ELSE 0 END), 0) AS animated_bytes,
                    SUM(CASE WHEN i.compressed = 1 THEN 1 ELSE 0 END) AS compressed_count,
                    COALESCE(SUM(CASE WHEN i.compressed = 1 AND i.orig_file_size > i.file_size THEN i.orig_file_size - i.file_size ELSE 0 END), 0) AS compressed_saved_bytes
                FROM images i WHERE i.corrupted = 0
                """
            ).fetchone()
            by_nsfw = [
                dict(r)
                for r in conn.execute(
                    """
                    SELECT nsfw_rating, nsfw_medium, COUNT(*) AS count, COALESCE(SUM(file_size), 0) AS bytes
                    FROM images WHERE corrupted = 0
                    GROUP BY nsfw_rating, nsfw_medium
                    ORDER BY count DESC
                    """
                ).fetchall()
            ]
            presets = conn.execute(
                """
                SELECT
                    SUM(CASE WHEN primary_category='junk_tiny' OR file_size < 8192 OR MIN(width, height) < 128 THEN 1 ELSE 0 END) AS tiny_junk_count,
                    COALESCE(SUM(CASE WHEN primary_category='junk_tiny' OR file_size < 8192 OR MIN(width, height) < 128 THEN file_size ELSE 0 END), 0) AS tiny_junk_bytes,
                    SUM(CASE WHEN file_size >= 307200 AND info_score <= 48 THEN 1 ELSE 0 END) AS big_low_info_count,
                    COALESCE(SUM(CASE WHEN file_size >= 307200 AND info_score <= 48 THEN file_size ELSE 0 END), 0) AS big_low_info_bytes,
                    SUM(CASE WHEN primary_category='meme' OR is_animated=1 OR dup_count >= 3 THEN 1 ELSE 0 END) AS memes_count,
                    COALESCE(SUM(CASE WHEN primary_category='meme' OR is_animated=1 OR dup_count >= 3 THEN file_size ELSE 0 END), 0) AS memes_bytes,
                    SUM(CASE WHEN info_score >= 60 AND aesthetic_score >= 62 AND MAX(width, height) >= 800 THEN 1 ELSE 0 END) AS high_value_count,
                    COALESCE(SUM(CASE WHEN info_score >= 60 AND aesthetic_score >= 62 AND MAX(width, height) >= 800 THEN file_size ELSE 0 END), 0) AS high_value_bytes,
                    SUM(CASE WHEN nsfw_rating IN ('questionable','explicit') AND MAX(width, height) >= 720 THEN 1 ELSE 0 END) AS nsfw_hd_count,
                    COALESCE(SUM(CASE WHEN nsfw_rating IN ('questionable','explicit') AND MAX(width, height) >= 720 THEN file_size ELSE 0 END), 0) AS nsfw_hd_bytes
                FROM images WHERE corrupted = 0
                """
            ).fetchone()

            months = [
                dict(r)
                for r in conn.execute(
                    """
                    SELECT rel_month, COUNT(*) AS count, COALESCE(SUM(file_size), 0) AS bytes
                    FROM images WHERE corrupted = 0 AND rel_month != ''
                    GROUP BY rel_month ORDER BY rel_month DESC LIMIT 60
                    """
                ).fetchall()
            ]

            scan_roots = [
                dict(r)
                for r in conn.execute(
                    "SELECT * FROM scan_roots ORDER BY last_scan_at DESC"
                ).fetchall()
            ]

        return {
            "summary": dict(summary) if summary else {},
            "by_status": by_status,
            "by_category": by_category,
            "by_format": by_format,
            "format_highlights": dict(format_highlights) if format_highlights else {},
            "by_nsfw": by_nsfw,
            "presets": dict(presets) if presets else {},
            "months": months,
            "scan_roots": scan_roots,
        }

    def list_tags(
        self,
        *,
        namespace: str | None = None,
        search: str | None = None,
        limit: int = 120,
    ) -> list[dict[str, Any]]:
        where = []
        params: list[Any] = []
        if namespace and namespace != "all":
            where.append("t.namespace = ?")
            params.append(namespace)
        if search and search.strip():
            q = f"%{search.strip()}%"
            where.append("(t.name LIKE ? OR t.zh_name LIKE ?)")
            params.extend([q, q])
        where_sql = f"WHERE {' AND '.join(where)}" if where else ""
        with self.read() as conn:
            rows = conn.execute(
                f"""
                SELECT t.id, t.name, t.zh_name, t.namespace, COUNT(it.image_id) AS count
                FROM tags t
                JOIN image_tags it ON it.tag_id = t.id
                {where_sql}
                GROUP BY t.id
                ORDER BY count DESC
                LIMIT ?
                """,
                [*params, limit],
            ).fetchall()
            return [dict(r) for r in rows]

    def list_clusters(
        self,
        *,
        page: int = 1,
        page_size: int = 36,
        min_size: int = 2,
        category: str | None = None,
        hide_nsfw: bool = False,
        min_cluster_id: int | None = None,
        max_cluster_id: int | None = None,
        sort_by: str = "count",
        sort_dir: str = "desc",
        preview_limit: int = 9,
    ) -> dict[str, Any]:
        where = ["corrupted = 0", "cluster_id >= 0"]
        params: list[Any] = []
        if min_cluster_id is not None:
            where.append("cluster_id >= ?")
            params.append(int(min_cluster_id))
        if max_cluster_id is not None:
            where.append("cluster_id <= ?")
            params.append(int(max_cluster_id))
        if category and category != "all":
            where.append("primary_category = ?")
            params.append(category)
        if hide_nsfw:
            where.append("nsfw_rating IN ('general', 'sensitive')")
        where_sql = " AND ".join(where)

        allowed_sorts = {
            "count": "count",
            "total_bytes": "total_bytes",
            "unreviewed_count": "unreviewed_count",
            "avg_waste": "avg_waste",
            "avg_aesthetic": "avg_aesthetic",
            "avg_info": "avg_info",
            "keep_count": "keep_count",
            "trash_count": "trash_count",
            "max_mtime": "max_mtime",
            "min_mtime": "min_mtime",
            "cluster_id": "cluster_id",
        }
        order_col = allowed_sorts.get(sort_by, "count")
        direction = "ASC" if sort_dir.lower() == "asc" else "DESC"
        if order_col == "cluster_id":
            order_clause = f"cluster_id {direction}"
        else:
            order_clause = f"{order_col} {direction}, count DESC, cluster_id ASC"

        with self.read() as conn:
            total = conn.execute(
                f"""
                SELECT COUNT(*) FROM (
                    SELECT cluster_id FROM images
                    WHERE {where_sql}
                    GROUP BY cluster_id HAVING COUNT(*) >= ?
                )
                """,
                [*params, min_size],
            ).fetchone()[0]

            offset = max(0, (page - 1) * page_size)
            groups = conn.execute(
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
                    SUM(CASE WHEN user_status='unreviewed' THEN 1 ELSE 0 END) AS unreviewed_count,
                    COALESCE(MAX(mtime), 0) AS max_mtime,
                    COALESCE(MIN(CASE WHEN mtime > 0 THEN mtime END), 0) AS min_mtime
                FROM images
                WHERE {where_sql}
                GROUP BY cluster_id
                HAVING COUNT(*) >= ?
                ORDER BY {order_clause}
                LIMIT ? OFFSET ?
                """,
                [*params, min_size, page_size, offset],
            ).fetchall()

            # Compute true majority (mode) primary_category + top category breakdown per cluster!
            dominant_cat: dict[int, tuple[str, int]] = {}
            cat_breakdown: dict[int, list[dict[str, Any]]] = {}
            cids = [int(g["cluster_id"]) for g in groups]
            if cids:
                cph = ",".join("?" * len(cids))
                cat_rows = conn.execute(
                    f"""
                    SELECT cluster_id, primary_category, COUNT(*) AS cnt
                    FROM images
                    WHERE {where_sql} AND cluster_id IN ({cph})
                    GROUP BY cluster_id, primary_category
                    ORDER BY cluster_id ASC, cnt DESC, primary_category ASC
                    """,
                    [*params, *cids],
                ).fetchall()
                for cr in cat_rows:
                    cid_i = int(cr["cluster_id"])
                    cat_name = str(cr["primary_category"] or "uncategorized")
                    cnt_i = int(cr["cnt"])
                    if cid_i not in dominant_cat:
                        dominant_cat[cid_i] = (cat_name, cnt_i)
                    lst = cat_breakdown.setdefault(cid_i, [])
                    if len(lst) < 4:
                        lst.append({"category": cat_name, "count": cnt_i})

            result = []
            for g in groups:
                d = dict(g)
                cid_i = int(g["cluster_id"])
                total_in_c = max(1, int(g["count"]))
                dom_cat, dom_cnt = dominant_cat.get(cid_i, ("uncategorized", 0))
                d["sample_category"] = dom_cat
                d["sample_category_ratio"] = round(dom_cnt / total_in_c, 2)
                d["mismatch_count"] = max(0, int(g["count"]) - dom_cnt)
                d["category_breakdown"] = [
                    {**b, "ratio": round(b["count"] / total_in_c, 2)}
                    for b in cat_breakdown.get(cid_i, [])
                ]
                thumbs = conn.execute(
                    f"""
                    SELECT id, nsfw_rating, user_status FROM images
                    WHERE {where_sql} AND cluster_id = ?
                    ORDER BY aesthetic_score DESC, id DESC LIMIT ?
                    """,
                    [*params, g["cluster_id"], preview_limit],
                ).fetchall()
                d["preview_ids"] = [t["id"] for t in thumbs]
                d["avg_info"] = round(float(d["avg_info"] or 0), 1)
                d["avg_aesthetic"] = round(float(d["avg_aesthetic"] or 0), 1)
                d["avg_waste"] = round(float(d["avg_waste"] or 0), 1)
                result.append(d)

        return {
            "total": total,
            "page": page,
            "page_size": page_size,
            "sort_by": order_col,
            "sort_dir": direction.lower(),
            "preview_limit": preview_limit,
            "items": result,
        }

    def list_duplicate_groups(
        self,
        *,
        page: int = 1,
        page_size: int = 36,
        hide_nsfw: bool = False,
        sort_by: str = "reclaimable_bytes",
        sort_dir: str = "desc",
        preview_limit: int = 8,
    ) -> dict[str, Any]:
        where = ["corrupted = 0", "dup_group_id > 0", "dup_count > 1"]
        if hide_nsfw:
            where.append("nsfw_rating IN ('general', 'sensitive')")
        where_sql = " AND ".join(where)

        allowed_sorts = {
            "reclaimable_bytes": "reclaimable_bytes",
            "count": "count",
            "total_bytes": "total_bytes",
            "unreviewed_count": "unreviewed_count",
            "max_mtime": "max_mtime",
            "dup_group_id": "dup_group_id",
        }
        order_col = allowed_sorts.get(sort_by, "reclaimable_bytes")
        direction = "ASC" if sort_dir.lower() == "asc" else "DESC"
        if order_col == "dup_group_id":
            order_clause = f"dup_group_id {direction}"
        else:
            order_clause = f"{order_col} {direction}, count DESC, dup_group_id ASC"

        with self.read() as conn:
            total = conn.execute(
                f"SELECT COUNT(DISTINCT dup_group_id) FROM images WHERE {where_sql}"
            ).fetchone()[0]
            offset = max(0, (page - 1) * page_size)
            groups = conn.execute(
                f"""
                SELECT
                    dup_group_id,
                    COUNT(*) AS count,
                    COALESCE(SUM(file_size), 0) AS total_bytes,
                    COALESCE(SUM(CASE WHEN is_primary_in_dup=0 THEN file_size ELSE 0 END), 0) AS reclaimable_bytes,
                    SUM(CASE WHEN user_status='unreviewed' THEN 1 ELSE 0 END) AS unreviewed_count,
                    COALESCE(MAX(mtime), 0) AS max_mtime,
                    COALESCE(MIN(CASE WHEN mtime > 0 THEN mtime END), 0) AS min_mtime
                FROM images
                WHERE {where_sql}
                GROUP BY dup_group_id
                HAVING COUNT(*) > 1
                ORDER BY {order_clause}
                LIMIT ? OFFSET ?
                """,
                (page_size, offset),
            ).fetchall()

            items = []
            for g in groups:
                d = dict(g)
                members = conn.execute(
                    """
                    SELECT id, filename, file_size, width, height, mtime, is_primary_in_dup, user_status, nsfw_rating
                    FROM images WHERE dup_group_id=? AND corrupted=0
                    ORDER BY is_primary_in_dup DESC, file_size DESC LIMIT ?
                    """,
                    (g["dup_group_id"], preview_limit),
                ).fetchall()
                d["members"] = [dict(m) for m in members]
                items.append(d)
        return {
            "total": total,
            "page": page,
            "page_size": page_size,
            "sort_by": order_col,
            "sort_dir": direction.lower(),
            "preview_limit": preview_limit,
            "items": items,
        }
