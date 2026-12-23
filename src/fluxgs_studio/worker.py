from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path

from . import pipeline
from .config import STAGE_WEIGHTS, Settings, settings as default_settings


def load_status(job: Path) -> dict:
    sf = job / "status.json"
    if sf.exists():
        return json.loads(sf.read_text())
    return {}


def save_status(job: Path, status: dict) -> None:
    job.mkdir(parents=True, exist_ok=True)
    target = job / "status.json"
    tmp = job / ".status.json.tmp"
    tmp.write_text(json.dumps(status, indent=2))
    os.replace(tmp, target)


class Worker:
    def __init__(
        self,
        settings: Settings | None = None,
        autostart: bool = True,
        poll_interval: float = 2.0,
    ):
        self.settings = settings if settings is not None else default_settings
        self.poll_interval = poll_interval
        self.lock = threading.Lock()
        self.current_id: str | None = None
        self._stop = threading.Event()
        self.thread: threading.Thread | None = None
        self._requeue_stale()
        if autostart:
            self.start()

    def start(self) -> None:
        if self.thread is not None and self.thread.is_alive():
            return
        self._stop.clear()
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def stop(self, timeout: float = 5.0) -> None:
        self._stop.set()
        if self.thread is not None:
            self.thread.join(timeout=timeout)
            self.thread = None

    def _requeue_stale(self) -> None:
        jobs_dir = self.settings.jobs_dir
        if not jobs_dir.exists():
            return
        for job_dir in jobs_dir.iterdir():
            if not job_dir.is_dir():
                continue
            st = load_status(job_dir)
            if st.get("status") == "processing":
                st["status"] = "queued"
                st["stage"] = None
                st["message"] = "Requeued after restart"
                save_status(job_dir, st)

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                job = self._next_queued()
                if job is None:
                    self._stop.wait(self.poll_interval)
                    continue
                self._process(job)
            except Exception:
                self._stop.wait(self.poll_interval)

    def _next_queued(self) -> Path | None:
        jobs_dir = self.settings.jobs_dir
        if not jobs_dir.exists():
            return None
        candidates: list[tuple[float, Path]] = []
        for job_dir in jobs_dir.iterdir():
            if not job_dir.is_dir():
                continue
            st = load_status(job_dir)
            if st.get("status") == "queued":
                candidates.append((float(st.get("created", 0)), job_dir))
        if not candidates:
            return None
        candidates.sort(key=lambda x: x[0])
        return candidates[0][1]

    def _process(self, job: Path) -> None:
        with self.lock:
            self.current_id = job.name
        st = load_status(job)
        st["status"] = "processing"
        st["started"] = time.time()
        st["error"] = None
        save_status(job, st)
        with open(job / "run.log", "w") as log:
            try:
                st = load_status(job)
                st["stage"] = "extract"
                st["message"] = "Extracting frames"
                save_status(job, st)
                pipeline.extract_frames(job, log, settings=self.settings)

                st = load_status(job)
                st["stage"] = "sfm"
                st["message"] = "Estimating camera poses (COLMAP)"
                save_status(job, st)
                pipeline.run_sfm(job, log, settings=self.settings)

                quality = st.get("quality", "draft")
                st = load_status(job)
                st["stage"] = "train"
                st["message"] = f"Training ({quality})"
                save_status(job, st)
                pipeline.run_train(job, quality, log, settings=self.settings)

                st = load_status(job)
                st["stage"] = "publish"
                st["message"] = "Encoding model"
                save_status(job, st)
                pipeline.publish(job, log, settings=self.settings)

                psnr = pipeline.last_psnr(job / "run.log")
                st["status"] = "ready"
                st["stage"] = None
                st["message"] = "Done"
                st["progress"] = 1.0
                st["finished"] = time.time()
                st["metrics"] = {"psnr": psnr} if psnr is not None else None
                st["viewer_url"] = f"/viewer/jobs/{job.name}/"
                save_status(job, st)
                pipeline.cleanup(job)
            except Exception as exc:
                st["status"] = "failed"
                st["stage"] = None
                st["error"] = str(exc)[:2000]
                st["finished"] = time.time()
                save_status(job, st)
            finally:
                with self.lock:
                    self.current_id = None


def overall_progress(st: dict, log_path: Path) -> float:
    if st.get("status") == "ready":
        return 1.0
    stage = st.get("stage")
    if not stage or stage not in STAGE_WEIGHTS:
        return 0.0
    lo, hi = STAGE_WEIGHTS[stage]
    if stage == "train":
        frac = pipeline.train_progress(log_path)
    elif stage == "sfm":
        frac = pipeline.sfm_progress(log_path, st)
    else:
        frac = 0.0
    return lo + frac * (hi - lo)
