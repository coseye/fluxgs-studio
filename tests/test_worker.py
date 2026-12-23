from __future__ import annotations

from pathlib import Path

import pytest

from fluxgs_studio import pipeline
from fluxgs_studio.config import Settings
from fluxgs_studio.worker import Worker, load_status, overall_progress, save_status


def _settings(tmp_path: Path) -> Settings:
    return Settings(
        base_dir=tmp_path,
        jobs_dir=tmp_path / "jobs",
        viewer_root=tmp_path / "viewer",
        flux_gs_dir=tmp_path / "Flux-GS",
    )


def test_requeue_stale_resets_only_processing(tmp_path: Path):
    cfg = _settings(tmp_path)
    for jid, status in [
        ("aaaa1111", "processing"),
        ("bbbb2222", "ready"),
        ("cccc3333", "failed"),
        ("dddd4444", "queued"),
    ]:
        jdir = cfg.jobs_dir / jid
        save_status(jdir, {"id": jid, "status": status, "stage": "train", "message": status})

    Worker(settings=cfg, autostart=False)

    assert load_status(cfg.jobs_dir / "aaaa1111")["status"] == "queued"
    assert load_status(cfg.jobs_dir / "aaaa1111")["stage"] is None
    assert load_status(cfg.jobs_dir / "aaaa1111")["message"] == "Requeued after restart"
    assert load_status(cfg.jobs_dir / "bbbb2222")["status"] == "ready"
    assert load_status(cfg.jobs_dir / "cccc3333")["status"] == "failed"
    assert load_status(cfg.jobs_dir / "dddd4444")["status"] == "queued"


def test_next_queued_fifo_order(tmp_path: Path):
    cfg = _settings(tmp_path)
    save_status(cfg.jobs_dir / "aaaa1111", {"id": "aaaa1111", "status": "queued", "created": 300})
    save_status(cfg.jobs_dir / "bbbb2222", {"id": "bbbb2222", "status": "queued", "created": 100})
    save_status(cfg.jobs_dir / "cccc3333", {"id": "cccc3333", "status": "ready", "created": 50})

    w = Worker(settings=cfg, autostart=False)
    nxt = w._next_queued()
    assert nxt is not None and nxt.name == "bbbb2222"


def test_process_happy_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    cfg = _settings(tmp_path)
    job = cfg.jobs_dir / "1234abcd"
    save_status(job, {"id": "1234abcd", "status": "queued", "quality": "draft", "created": 1.0})

    calls: list[str] = []
    monkeypatch.setattr(pipeline, "extract_frames", lambda j, log, settings=None: calls.append("extract"))
    monkeypatch.setattr(pipeline, "run_sfm", lambda j, log, settings=None: calls.append("sfm"))

    def fake_train(j, quality, log, settings=None):
        calls.append(f"train:{quality}")
        log.write("[ITER 20000] Evaluating test: L1 0.0110 PSNR 33.02\n")
        log.flush()

    monkeypatch.setattr(pipeline, "run_train", fake_train)
    monkeypatch.setattr(pipeline, "publish", lambda j, log, settings=None: calls.append("publish"))
    monkeypatch.setattr(pipeline, "cleanup", lambda j: calls.append("cleanup"))

    w = Worker(settings=cfg, autostart=False)
    w._process(job)

    st = load_status(job)
    assert calls == ["extract", "sfm", "train:draft", "publish", "cleanup"]
    assert st["status"] == "ready"
    assert st["progress"] == 1.0
    assert st["metrics"] == {"psnr": pytest.approx(33.02)}
    assert st["viewer_url"] == "/viewer/jobs/1234abcd/"
    assert st["finished"] is not None
    assert w.current_id is None


def test_process_failure_truncates_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    cfg = _settings(tmp_path)
    job = cfg.jobs_dir / "9999eeee"
    save_status(job, {"id": "9999eeee", "status": "queued", "quality": "draft", "created": 1.0})

    def boom(j, log, settings=None):
        raise RuntimeError("X" * 3500)

    monkeypatch.setattr(pipeline, "extract_frames", boom)
    w = Worker(settings=cfg, autostart=False)
    w._process(job)

    st = load_status(job)
    assert st["status"] == "failed"
    assert st["stage"] is None
    assert len(st["error"]) == 2000
    assert st["finished"] is not None
    assert w.current_id is None


def test_overall_progress_interpolation(tmp_path: Path):
    log = tmp_path / "run.log"
    log.write_text("Training:  50%|#####     | 10000/20000\n")
    assert overall_progress({"status": "ready"}, log) == 1.0
    assert overall_progress({"status": "queued", "stage": None}, log) == 0.0
    assert overall_progress({"status": "processing", "stage": "extract"}, log) == pytest.approx(0.0)
    assert overall_progress({"status": "processing", "stage": "train"}, log) == pytest.approx(
        0.25 + 0.5 * (0.95 - 0.25)
    )
    assert overall_progress({"status": "processing", "stage": "publish"}, log) == pytest.approx(0.95)
