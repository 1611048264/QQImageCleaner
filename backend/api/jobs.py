"""Single-active background job manager with pause/resume/cancel & live progress."""

from __future__ import annotations

import threading
import time
import traceback
import uuid
from typing import Any, Callable


class JobManager:
    """Runs long-running scan/AI/download jobs in a worker thread without blocking FastAPI."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._pause_event = threading.Event()
        self._state: dict[str, Any] = {
            "job_id": None,
            "kind": "idle",
            "status": "idle",  # idle | running | paused | done | error | cancelled
            "progress": {"stage": "idle", "message": "空闲", "done": 0, "total": 0},
            "result": None,
            "error": None,
            "started_at": 0.0,
            "ended_at": 0.0,
        }

    def is_running(self) -> bool:
        with self._lock:
            return self._thread is not None and self._thread.is_alive()

    def status(self) -> dict[str, Any]:
        with self._lock:
            st = dict(self._state)
            st["progress"] = dict(self._state.get("progress") or {})
            return st

    def start(
        self,
        kind: str,
        fn: Callable[[threading.Event, threading.Event, Callable[[dict[str, Any]], None]], Any],
    ) -> dict[str, Any]:
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                raise RuntimeError(f"当前已有后台任务正在运行: {self._state['kind']}")

            self._stop_event = threading.Event()
            self._pause_event = threading.Event()
            job_id = uuid.uuid4().hex[:10]
            self._state = {
                "job_id": job_id,
                "kind": kind,
                "status": "running",
                "progress": {"stage": kind, "message": "正在启动任务...", "done": 0, "total": 0},
                "result": None,
                "error": None,
                "started_at": time.time(),
                "ended_at": 0.0,
            }

            def on_progress(p: dict[str, Any]) -> None:
                with self._lock:
                    self._state["progress"] = p

            def runner() -> None:
                try:
                    res = fn(self._stop_event, self._pause_event, on_progress)
                    with self._lock:
                        if self._stop_event.is_set():
                            self._state["status"] = "cancelled"
                            self._state["progress"]["message"] = "任务已手动停止（已完成部分已安全保存）"
                        else:
                            self._state["status"] = "done"
                            self._state["progress"]["message"] = "任务已完成"
                        self._state["result"] = res
                        self._state["ended_at"] = time.time()
                except InterruptedError:
                    with self._lock:
                        self._state["status"] = "cancelled"
                        self._state["progress"]["message"] = "任务已取消"
                        self._state["ended_at"] = time.time()
                except Exception as exc:
                    with self._lock:
                        self._state["status"] = "error"
                        self._state["error"] = str(exc)
                        self._state["traceback"] = traceback.format_exc()[-1200:]
                        self._state["progress"]["message"] = f"出错: {exc}"
                        self._state["ended_at"] = time.time()

            self._thread = threading.Thread(target=runner, name=f"job-{kind}-{job_id}", daemon=True)
            self._thread.start()
            return self.status()

    def pause(self) -> dict[str, Any]:
        with self._lock:
            if self.is_running():
                self._pause_event.set()
                self._state["status"] = "paused"
            return self.status()

    def resume(self) -> dict[str, Any]:
        with self._lock:
            if self.is_running():
                self._pause_event.clear()
                self._state["status"] = "running"
            return self.status()

    def cancel(self) -> dict[str, Any]:
        with self._lock:
            if self.is_running():
                self._pause_event.clear()
                self._stop_event.set()
            return self.status()
