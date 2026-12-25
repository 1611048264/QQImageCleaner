"""Multi-lane parallel background job manager: GPU lane + CPU lane + Download lane."""

from __future__ import annotations

import threading
import time
import traceback
import uuid
from typing import Any, Callable

LANES = ("gpu", "cpu", "download")


class _LaneRunner:
    def __init__(self, lane: str, on_finished: Callable[[], None] | None = None) -> None:
        self.lane = lane
        self._on_finished = on_finished
        self._lock = threading.RLock()
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._pause_event = threading.Event()
        self._state: dict[str, Any] = self._idle_state()

    def _idle_state(self) -> dict[str, Any]:
        return {
            "lane": self.lane,
            "job_id": None,
            "kind": "idle",
            "status": "idle",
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
                raise RuntimeError(f"[{self.lane.upper()} 通道] 已有任务正在运行: {self._state['kind']}")

            self._stop_event = threading.Event()
            self._pause_event = threading.Event()
            job_id = uuid.uuid4().hex[:10]
            self._state = {
                "lane": self.lane,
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
                    res_msg = str(res.get("message") or "").strip() if isinstance(res, dict) else ""
                    with self._lock:
                        prev_msg = str(self._state["progress"].get("message") or "").strip()
                        if self._stop_event.is_set():
                            self._state["status"] = "cancelled"
                            if res_msg:
                                self._state["progress"]["message"] = (
                                    res_msg if ("停止" in res_msg or "取消" in res_msg) else f"已手动停止 · {res_msg}"
                                )
                            elif prev_msg and prev_msg != "正在启动任务...":
                                self._state["progress"]["message"] = f"已手动停止 · {prev_msg}"
                            else:
                                self._state["progress"]["message"] = "任务已手动停止（已完成部分已安全保存）"
                        else:
                            self._state["status"] = "done"
                            if res_msg:
                                self._state["progress"]["message"] = res_msg
                            elif not prev_msg or prev_msg == "正在启动任务...":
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
                finally:
                    if self._on_finished is not None:
                        try:
                            self._on_finished()
                        except Exception:
                            pass

            self._thread = threading.Thread(target=runner, name=f"job-{self.lane}-{kind}-{job_id}", daemon=True)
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


class JobManager:
    """
    Runs independent hardware lanes concurrently:
      - `gpu`: CUDA AI pipelines (strictly 1 at a time to protect 8GB VRAM from OOM)
      - `cpu`: Disk scanning, dedup, and RapidOCR (can run in parallel with GPU!)
      - `download`: ONNX model downloads (can run in parallel with both GPU & CPU!)
    """

    def __init__(self, on_job_finished: Callable[[], None] | None = None) -> None:
        self._lanes: dict[str, _LaneRunner] = {name: _LaneRunner(name, on_finished=on_job_finished) for name in LANES}

    def is_running(self, lane: str | None = None) -> bool:
        if lane:
            return self._lanes[lane].is_running()
        return any(r.is_running() for r in self._lanes.values())

    def start(
        self,
        kind: str,
        fn: Callable[[threading.Event, threading.Event, Callable[[dict[str, Any]], None]], Any],
        lane: str = "gpu",
    ) -> dict[str, Any]:
        target = lane if lane in self._lanes else "gpu"
        self._lanes[target].start(kind, fn)
        return self.status()

    def status(self) -> dict[str, Any]:
        lanes_map = {name: runner.status() for name, runner in self._lanes.items()}
        # Pick primary active/most-recent lane for backwards-compatible top-level summary
        primary = lanes_map["gpu"]
        running = [st for st in lanes_map.values() if st["status"] in ("running", "paused")]
        if running:
            primary = max(running, key=lambda x: x.get("started_at", 0.0))
        else:
            non_idle = [st for st in lanes_map.values() if st["status"] != "idle"]
            if non_idle:
                primary = max(non_idle, key=lambda x: x.get("ended_at", 0.0) or x.get("started_at", 0.0))

        return {
            **primary,
            "any_running": bool(running),
            "active_count": len(running),
            "lanes": lanes_map,
        }

    def pause(self, lane: str | None = None) -> dict[str, Any]:
        if lane and lane in self._lanes:
            self._lanes[lane].pause()
        else:
            for r in self._lanes.values():
                r.pause()
        return self.status()

    def resume(self, lane: str | None = None) -> dict[str, Any]:
        if lane and lane in self._lanes:
            self._lanes[lane].resume()
        else:
            for r in self._lanes.values():
                r.resume()
        return self.status()

    def cancel(self, lane: str | None = None) -> dict[str, Any]:
        if lane and lane in self._lanes:
            self._lanes[lane].cancel()
        else:
            for r in self._lanes.values():
                r.cancel()
        return self.status()
