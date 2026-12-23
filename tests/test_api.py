from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from fluxgs_studio import pipeline
from fluxgs_studio.app import create_app
from fluxgs_studio.config import Settings
from fluxgs_studio.worker import save_status


def _make_client(tmp_path: Path, **overrides) -> tuple[TestClient, Settings]:
    cfg = Settings(
        base_dir=tmp_path,
        jobs_dir=tmp_path / "jobs",
        viewer_root=tmp_path / "viewer",
        flux_gs_dir=tmp_path / "Flux-GS",
        **overrides,
    )
    app = create_app(settings=cfg, start_worker=False)
    return TestClient(app), cfg


def test_index_has_no_private_demo_and_supports_optional_demo(tmp_path: Path):
    client, _ = _make_client(tmp_path)
    resp = client.get("/")
    assert resp.status_code == 200
    assert "FluxGS Studio" in resp.text
    assert 'class="demo"' not in resp.text
    assert "/viewer/render_" not in resp.text

    demo_client, _ = _make_client(
        tmp_path / "with_demo",
        demo_url="/viewer/demo/",
        demo_title="Sample Scene",
        demo_meta="PSNR 33.1 dB",
    )
    dresp = demo_client.get("/")
    assert dresp.status_code == 200
    assert "/viewer/demo/" in dresp.text
    assert "Sample Scene" in dresp.text


def test_healthz(tmp_path: Path):
    client, _ = _make_client(tmp_path)
    resp = client.get("/healthz")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok", "current_job": None}


def test_create_job_validation_and_success(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    client, cfg = _make_client(tmp_path, max_upload_mb=1)

    # Unsupported extension
    r = client.post("/api/jobs", files={"file": ("clip.txt", b"hello", "text/plain")})
    assert r.status_code == 400

    # Unknown quality
    r = client.post(
        "/api/jobs",
        files={"file": ("clip.mp4", b"data", "video/mp4")},
        data={"quality": "ultra"},
    )
    assert r.status_code == 400

    # Oversized upload (>1 MB) cleans up job directory
    big = b"0" * (1024 * 1024 + 16)
    r = client.post("/api/jobs", files={"file": ("big.mp4", big, "video/mp4")})
    assert r.status_code == 413
    assert list(cfg.jobs_dir.iterdir()) == []

    # Unreadable video cleans up job directory
    def fail_probe(video, settings=None):
        raise RuntimeError("corrupt header")

    monkeypatch.setattr(pipeline, "probe_duration", fail_probe)
    r = client.post("/api/jobs", files={"file": ("bad.mp4", b"bad", "video/mp4")})
    assert r.status_code == 400
    assert list(cfg.jobs_dir.iterdir()) == []

    # Too long video cleans up job directory
    monkeypatch.setattr(pipeline, "probe_duration", lambda video, settings=None: 240.0)
    r = client.post("/api/jobs", files={"file": ("long.mp4", b"ok", "video/mp4")})
    assert r.status_code == 400
    assert "too long" in r.json()["detail"]
    assert list(cfg.jobs_dir.iterdir()) == []

    # Happy path
    monkeypatch.setattr(pipeline, "probe_duration", lambda video, settings=None: 15.0)
    r = client.post(
        "/api/jobs",
        files={"file": ("scene.mp4", b"fake-mp4-bytes", "video/mp4")},
        data={"quality": "draft"},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "queued"
    assert body["viewer_url"] == f"/viewer/jobs/{body['id']}/"
    assert (cfg.jobs_dir / body["id"] / "status.json").exists()


def test_list_and_get_jobs_and_path_traversal_guard(tmp_path: Path):
    client, cfg = _make_client(tmp_path)
    save_status(cfg.jobs_dir / "aaaa1111", {"id": "aaaa1111", "status": "queued", "created": 10})
    save_status(cfg.jobs_dir / "bbbb2222", {"id": "bbbb2222", "status": "ready", "created": 20})

    lst = client.get("/api/jobs")
    assert lst.status_code == 200
    ids = [j["id"] for j in lst.json()["jobs"]]
    assert ids == ["bbbb2222", "aaaa1111"]

    found = client.get("/api/jobs/aaaa1111")
    assert found.status_code == 200
    assert found.json()["id"] == "aaaa1111"

    assert client.get("/api/jobs/deadbeef").status_code == 404
    assert client.get("/api/jobs/not-hex!").status_code == 400
    assert client.get("/api/jobs/..%2Fetc").status_code in {400, 404}


def test_viewer_static_mount(tmp_path: Path):
    client, cfg = _make_client(tmp_path)
    (cfg.viewer_root / "hello.txt").write_text("viewer-ok")
    resp = client.get("/viewer/hello.txt")
    assert resp.status_code == 200
    assert resp.text == "viewer-ok"
