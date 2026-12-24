"""Process memory telemetry and safe RAM reclamation helpers (Windows + POSIX)."""

from __future__ import annotations

import ctypes
import gc
import os
from typing import Any, Callable


def get_process_memory_mb() -> dict[str, float]:
    """Return current Python process RSS (working set) and private commit in MB."""
    rss_mb = 0.0
    private_mb = 0.0
    if os.name == "nt":
        try:
            class _PROCESS_MEMORY_COUNTERS_EX(ctypes.Structure):
                _fields_ = [
                    ("cb", ctypes.c_ulong),
                    ("PageFaultCount", ctypes.c_ulong),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                    ("PrivateUsage", ctypes.c_size_t),
                ]

            kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
            psapi = ctypes.windll.psapi  # type: ignore[attr-defined]
            kernel32.GetCurrentProcess.restype = ctypes.c_void_p
            psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong]
            psapi.GetProcessMemoryInfo.restype = ctypes.c_int

            pmc = _PROCESS_MEMORY_COUNTERS_EX()
            pmc.cb = ctypes.sizeof(pmc)
            handle = kernel32.GetCurrentProcess()
            if psapi.GetProcessMemoryInfo(handle, ctypes.byref(pmc), pmc.cb):
                rss_mb = round(pmc.WorkingSetSize / (1024.0 * 1024.0), 1)
                private_mb = round(pmc.PrivateUsage / (1024.0 * 1024.0), 1)
        except Exception:
            pass
    else:
        try:
            with open("/proc/self/statm", "r", encoding="utf-8") as f:
                parts = f.read().split()
                if len(parts) >= 2:
                    rss_mb = round((int(parts[1]) * os.sysconf("SC_PAGE_SIZE")) / (1024.0 * 1024.0), 1)
                    private_mb = rss_mb
        except Exception:
            pass
    return {"rss_mb": rss_mb, "private_mb": private_mb}


def trim_os_working_set() -> None:
    """Ask OS allocator/memory manager to return freed heap pages promptly."""
    if os.name == "nt":
        try:
            # Flush C runtime heap free blocks if ucrtbase exposes _heapmin
            try:
                ctypes.CDLL("ucrtbase")._heapmin()
            except Exception:
                pass
            kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
            kernel32.GetCurrentProcess.restype = ctypes.c_void_p
            kernel32.SetProcessWorkingSetSize.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t]
            kernel32.SetProcessWorkingSetSize.restype = ctypes.c_int
            handle = kernel32.GetCurrentProcess()
            kernel32.SetProcessWorkingSetSize(handle, ctypes.c_size_t(-1), ctypes.c_size_t(-1))
        except Exception:
            pass
    else:
        try:
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except Exception:
            pass


def trim_process_memory(
    db: Any = None,
    *,
    clear_caches_cb: Callable[[], None] | None = None,
    trim_working_set: bool = True,
) -> dict[str, Any]:
    """Reap dead SQLite thread connections, shrink SQLite cache, run full GC, and trim OS heap."""
    before = get_process_memory_mb()
    closed_conns = 0

    if clear_caches_cb is not None:
        try:
            clear_caches_cb()
        except Exception:
            pass

    if db is not None:
        try:
            if hasattr(db, "shrink_memory"):
                closed_conns = int(db.shrink_memory() or 0)
        except Exception:
            pass

    gc.collect()
    gc.collect()

    if trim_working_set:
        trim_os_working_set()

    after = get_process_memory_mb()
    freed = round(max(0.0, before["rss_mb"] - after["rss_mb"]), 1)
    return {
        "before_rss_mb": before["rss_mb"],
        "after_rss_mb": after["rss_mb"],
        "after_private_mb": after["private_mb"],
        "freed_mb": freed,
        "closed_db_conns": closed_conns,
    }
