from __future__ import annotations

import io
import subprocess
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from fluxgs_studio import pipeline
from fluxgs_studio.config import Settings


def _make_settings(tmp_path: Path) -> Settings:
    return Settings(
        base_dir=tmp_path,
        jobs_dir=tmp_path / "jobs",
        viewer_root=tmp_path / "viewer",
        flux_gs_dir=tmp_path / "Flux-GS",
        ffmpeg="ffmpeg",
        ffprobe="ffprobe",
        colmap="colmap",
        py_train="python-train",
        cuda_device="0",
    )


def test_pick_fps_ranges():
    # Short clip: capped at FPS_MAX (15)
    assert pipeline.pick_fps(5.0) == pytest.approx(15.0)
    # Medium clip: targets 150 frames
    assert pipeline.pick_fps(30.0) == pytest.approx(5.0)
    # Long clip (3 min): clamped at FPS_MIN (1) and <= 250 frames
    fps_180 = pipeline.pick_fps(180.0)
    assert fps_180 == pytest.approx(1.0)
    assert fps_180 * 180.0 <= 250
    # Intermediate clip that hits MAX_FRAMES cap stays bounded
    fps_10 = pipeline.pick_fps(10.0)
    assert fps_10 == pytest.approx(15.0)
    assert fps_10 * 10.0 <= 250


def test_pick_fps_rejects_non_positive():
    with pytest.raises(ValueError):
        pipeline.pick_fps(0.0)
    with pytest.raises(ValueError):
        pipeline.pick_fps(-3.2)


def test_probe_duration_valid_and_errors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    cfg = _make_settings(tmp_path)
    video = tmp_path / "clip.mp4"

    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *a, **k: subprocess.CompletedProcess(a[0], 0, stdout="12.34\n", stderr=""),
    )
    assert pipeline.probe_duration(video, settings=cfg) == pytest.approx(12.34)

    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *a, **k: subprocess.CompletedProcess(a[0], 1, stdout="", stderr="err"),
    )
    with pytest.raises(RuntimeError, match="ffprobe failed"):
        pipeline.probe_duration(video, settings=cfg)

    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *a, **k: subprocess.CompletedProcess(a[0], 0, stdout="N/A\n", stderr=""),
    )
    with pytest.raises(RuntimeError, match="unexpected ffprobe output"):
        pipeline.probe_duration(video, settings=cfg)


def test_extract_frames_checks_minimum_count(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    cfg = _make_settings(tmp_path)
    job = tmp_path / "jobs" / "abcd1234"
    job.mkdir(parents=True)
    (job / "video.mp4").write_bytes(b"fake")

    monkeypatch.setattr(pipeline, "probe_duration", lambda video, settings=None: 10.0)

    captured_cmds: list[list[str]] = []

    def fake_run_too_few(cmd, log, env=None, cwd=None, timeout=None):
        captured_cmds.append(cmd)
        frames = job / "frames"
        for i in range(4):
            (frames / f"frame_{i:04d}.jpg").write_bytes(b"jpg")

    monkeypatch.setattr(pipeline, "run", fake_run_too_few)
    with pytest.raises(RuntimeError, match="only 4 frames"):
        pipeline.extract_frames(job, io.StringIO(), settings=cfg)

    def fake_run_ok(cmd, log, env=None, cwd=None, timeout=None):
        captured_cmds.append(cmd)
        frames = job / "frames"
        for i in range(12):
            (frames / f"frame_{i:04d}.jpg").write_bytes(b"jpg")

    monkeypatch.setattr(pipeline, "run", fake_run_ok)
    out = pipeline.extract_frames(job, io.StringIO(), settings=cfg)
    assert out == job / "frames"
    assert "fps=15.0,scale=1280:-2" in captured_cmds[-1]


def test_run_sfm_flags_precreates_sparse_and_normalizes_dense(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    cfg = _make_settings(tmp_path)
    job = tmp_path / "jobs" / "abcd1234"
    (job / "frames").mkdir(parents=True)

    seen: list[tuple[list[str], bool]] = []

    def fake_popen(cmd, stdout=None, stderr=None, env=None, cwd=None):
        subcmd = cmd[1]
        if subcmd == "mapper":
            sparse_dir = Path(cmd[cmd.index("--output_path") + 1])
            seen.append((cmd, sparse_dir.is_dir()))
            (sparse_dir / "0").mkdir(parents=True, exist_ok=True)
            (sparse_dir / "0" / "cameras.bin").write_bytes(b"cam")
        elif subcmd == "image_undistorter":
            out_dir = Path(cmd[cmd.index("--output_path") + 1])
            (out_dir / "sparse").mkdir(parents=True, exist_ok=True)
            (out_dir / "sparse" / "cameras.bin").write_bytes(b"cam")
            (out_dir / "sparse" / "images.bin").write_bytes(b"img")
            seen.append((cmd, True))
        else:
            seen.append((cmd, True))
        proc = MagicMock()
        proc.returncode = 0
        proc.wait.return_value = 0
        return proc

    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    dense = pipeline.run_sfm(job, io.StringIO(), settings=cfg)
    assert dense == job / "dataset" / "dense"
    assert (dense / "sparse" / "0" / "cameras.bin").exists()
    assert (dense / "sparse" / "0" / "images.bin").exists()

    cmds = [c for c, _ in seen]
    assert "--FeatureExtraction.use_gpu" in cmds[0]
    assert "--SequentialMatching.overlap" in cmds[1]
    assert "10" in cmds[1]
    assert "--FeatureMatching.use_gpu" in cmds[1]
    # Mapper saw pre-created sparse/ directory
    assert seen[2][0][1] == "mapper" and seen[2][1] is True


def test_run_sfm_fails_without_sparse_zero(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    cfg = _make_settings(tmp_path)
    job = tmp_path / "jobs" / "abcd1234"
    (job / "frames").mkdir(parents=True)

    def fake_popen(cmd, stdout=None, stderr=None, env=None, cwd=None):
        proc = MagicMock()
        proc.returncode = 0
        proc.wait.return_value = 0
        return proc

    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    with pytest.raises(RuntimeError, match="produced no model"):
        pipeline.run_sfm(job, io.StringIO(), settings=cfg)


def test_run_train_draft_and_high_flags(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    cfg = _make_settings(tmp_path)
    job = tmp_path / "jobs" / "deadbeef"
    (job / "dataset" / "dense").mkdir(parents=True)
    recorded: list[tuple[list[str], dict[str, str], str]] = []

    def fake_popen(cmd, stdout=None, stderr=None, env=None, cwd=None):
        recorded.append((cmd, env, cwd))
        out_dir = Path(cmd[cmd.index("-m") + 1])
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "comp.json").write_text("{}")
        proc = MagicMock()
        proc.returncode = 0
        proc.wait.return_value = 0
        return proc

    monkeypatch.setattr(subprocess, "Popen", fake_popen)

    pipeline.run_train(job, "draft", io.StringIO(), settings=cfg)
    draft_cmd, draft_env, draft_cwd = recorded[-1]
    assert draft_cwd == str(cfg.flux_gs_dir)
    assert draft_env["OAR_JOB_ID"] == "deadbeef"
    assert "--iterations" in draft_cmd and "20000" in draft_cmd
    assert "--svq_itr" in draft_cmd and "19500" in draft_cmd
    assert "--densify_until_iter" in draft_cmd and "13000" in draft_cmd

    pipeline.run_train(job, "high", io.StringIO(), settings=cfg)
    high_cmd, _, _ = recorded[-1]
    assert "--iterations" in high_cmd and "30000" in high_cmd
    assert "--svq_itr" not in high_cmd


def test_run_train_errors_if_comp_json_missing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    cfg = _make_settings(tmp_path)
    job = tmp_path / "jobs" / "deadbeef"
    (job / "dataset" / "dense").mkdir(parents=True)

    def fake_popen(cmd, stdout=None, stderr=None, env=None, cwd=None):
        proc = MagicMock()
        proc.returncode = 0
        proc.wait.return_value = 0
        return proc

    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    with pytest.raises(RuntimeError, match="comp.json was not produced"):
        pipeline.run_train(job, "draft", io.StringIO(), settings=cfg)


def test_publish_and_cleanup(tmp_path: Path):
    cfg = _make_settings(tmp_path)
    job = tmp_path / "jobs" / "cafebabe"
    (job / "output").mkdir(parents=True)
    (job / "output" / "comp.json").write_text('{"ok": true}')
    (job / "video.mp4").write_bytes(b"video")
    (job / "frames").mkdir()
    (job / "frames" / "frame_0001.jpg").write_bytes(b"jpg")
    (job / "dataset" / "dense" / "images").mkdir(parents=True)
    (job / "dataset" / "db.db").write_bytes(b"sqlite")

    viewer = pipeline.publish(job, io.StringIO(), settings=cfg)
    assert viewer == cfg.viewer_root / "jobs" / "cafebabe"
    assert (viewer / "model.json").read_text() == '{"ok": true}'
    index_html = (viewer / "index.html").read_text()
    assert "../../render_shared/main.js" in index_html
    assert "../../render_shared/viewer.css" in index_html
    main_js = (viewer / "main.js").read_text()
    assert "window.FLUX_GS_CONFIG" in main_js
    assert '"model.json"' in main_js

    pipeline.cleanup(job)
    assert not (job / "dataset" / "db.db").exists()
    assert not (job / "dataset" / "dense").exists()
    assert not (job / "frames").exists()
    assert (job / "video.mp4").exists()
    assert (job / "output" / "comp.json").exists()


def test_log_parsers(tmp_path: Path):
    job = tmp_path / "jobs" / "0123abcd"
    (job / "frames").mkdir(parents=True)
    for i in range(10):
        (job / "frames" / f"frame_{i:04d}.jpg").write_bytes(b"x")
    log = job / "run.log"
    log.write_text(
        "Registering image #1\n"
        "Registering image #2\n"
        "Registering image #3\n"
        "Training progress:  42%|####      | 8400/20000 [02:30<03:10]\n"
        "[ITER 20000] Evaluating test: L1 0.0123 PSNR 33.0241\n"
    )
    assert pipeline.sfm_progress(log, {}) == pytest.approx(0.3)
    assert pipeline.train_progress(log) == pytest.approx(0.42)
    assert pipeline.last_psnr(log) == pytest.approx(33.0241)

    log.write_text("Step 5000/20000 [01:00<03:00]\n")
    assert pipeline.train_progress(log) == pytest.approx(0.25)
    assert pipeline.last_psnr(log) is None
