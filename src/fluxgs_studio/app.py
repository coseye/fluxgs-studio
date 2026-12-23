from __future__ import annotations

import html
import os
import re
import shutil
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles

from . import pipeline
from .config import ALLOWED_EXT, QUALITY, Settings, load_settings
from .worker import Worker, load_status, overall_progress, save_status

JOB_ID_RE = re.compile(r"^[a-f0-9]{8}$")
_TEMPLATE_PATH = Path(__file__).parent / "templates" / "index.html"


def public_status(job_dir: Path) -> dict:
    st = load_status(job_dir)
    st["progress"] = overall_progress(st, job_dir / "run.log")
    return st


def _render_demo_card(cfg: Settings) -> str:
    if not cfg.demo_url:
        return ""
    url = html.escape(cfg.demo_url, quote=True)
    title = html.escape(cfg.demo_title or "Sample scene")
    meta = html.escape(cfg.demo_meta or "Pre-trained Flux-GS scene")
    return (
        '<div class="demo">\n'
        f'    <a class="card" href="{url}" style="text-decoration:none;color:inherit">\n'
        "      <div>\n"
        f'        <div class="title">{title}</div>\n'
        f'        <div class="meta">{meta}</div>\n'
        "      </div>\n"
        "      <span>&rarr;</span>\n"
        "    </a>\n"
        "  </div>"
    )


def create_app(settings: Settings | None = None, start_worker: bool = True) -> FastAPI:
    cfg = settings if settings is not None else load_settings()
    job_worker = Worker(settings=cfg, autostart=False)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if start_worker:
            job_worker.start()
        try:
            yield
        finally:
            if start_worker:
                job_worker.stop()

    application = FastAPI(title="FluxGS Studio", lifespan=lifespan)
    application.state.settings = cfg
    application.state.worker = job_worker

    @application.get("/healthz")
    def healthz():
        return {"status": "ok", "current_job": job_worker.current_id}

    @application.get("/", response_class=HTMLResponse)
    def index():
        page = _TEMPLATE_PATH.read_text()
        return page.replace("<!-- DEMO_CARD -->", _render_demo_card(cfg))

    @application.post("/api/jobs")
    async def create_job(file: UploadFile = File(...), quality: str = Form("draft")):
        suffix = Path(file.filename or "video.mp4").suffix.lower()
        if suffix not in ALLOWED_EXT:
            raise HTTPException(
                400, f"unsupported file type '{suffix}' (allowed: {sorted(ALLOWED_EXT)})"
            )
        if quality not in QUALITY:
            raise HTTPException(
                400, f"unknown quality '{quality}' (options: {sorted(QUALITY)})"
            )

        cfg.jobs_dir.mkdir(parents=True, exist_ok=True)
        for _ in range(10):
            jid = uuid.uuid4().hex[:8]
            job_dir = cfg.jobs_dir / jid
            if not job_dir.exists():
                break
        else:
            raise HTTPException(500, "could not allocate job id")
        job_dir.mkdir(parents=True)

        video = job_dir / "video.mp4"
        size = 0
        limit_bytes = cfg.max_upload_mb * 1024 * 1024
        with video.open("wb") as out:
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                size += len(chunk)
                if size > limit_bytes:
                    shutil.rmtree(job_dir, ignore_errors=True)
                    raise HTTPException(413, f"upload exceeds {cfg.max_upload_mb} MB limit")
                out.write(chunk)
        await file.close()

        try:
            duration = pipeline.probe_duration(video, settings=cfg)
        except Exception as exc:
            shutil.rmtree(job_dir, ignore_errors=True)
            raise HTTPException(400, f"not a readable video: {exc}")
        if duration > cfg.max_duration_s:
            shutil.rmtree(job_dir, ignore_errors=True)
            raise HTTPException(
                400, f"video too long ({duration:.0f}s > {cfg.max_duration_s}s limit)"
            )

        st = {
            "id": jid,
            "status": "queued",
            "stage": None,
            "message": "Queued",
            "progress": 0.0,
            "quality": quality,
            "created": time.time(),
            "started": None,
            "finished": None,
            "metrics": None,
            "error": None,
            "viewer_url": None,
        }
        save_status(job_dir, st)
        return {"id": jid, "status": "queued", "viewer_url": f"/viewer/jobs/{jid}/"}

    @application.get("/api/jobs")
    def list_jobs():
        jobs = []
        if cfg.jobs_dir.exists():
            entries = [p for p in cfg.jobs_dir.iterdir() if p.is_dir() and JOB_ID_RE.match(p.name)]
            for job_dir in sorted(
                entries,
                key=lambda p: (load_status(p).get("created") or p.stat().st_mtime),
                reverse=True,
            ):
                jobs.append(public_status(job_dir))
        return {"jobs": jobs}

    @application.get("/api/jobs/{job_id}")
    def get_job(job_id: str):
        if not JOB_ID_RE.match(job_id):
            raise HTTPException(400, "invalid job id")
        job_dir = cfg.jobs_dir / job_id
        if not job_dir.exists():
            raise HTTPException(404, "no such job")
        return public_status(job_dir)

    cfg.viewer_root.mkdir(parents=True, exist_ok=True)
    application.mount("/viewer", StaticFiles(directory=str(cfg.viewer_root), html=True), name="viewer")
    return application


app = create_app(start_worker=os.environ.get("FLUXGS_AUTOSTART_WORKER", "1") == "1")
