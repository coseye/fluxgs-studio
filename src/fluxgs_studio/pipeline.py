from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import IO

from .config import (
    FPS_MAX,
    FPS_MIN,
    MAX_FRAMES,
    QUALITY,
    TARGET_FRAMES,
    Settings,
    settings as default_settings,
)


def _resolve_settings(settings: Settings | None) -> Settings:
    return settings if settings is not None else default_settings


def run(
    cmd: list[str],
    log: IO[str],
    env: dict[str, str] | None = None,
    cwd: Path | None = None,
    timeout: float | None = None,
) -> None:
    log.write(f"$ {' '.join(cmd)}\n")
    log.flush()
    try:
        proc = subprocess.Popen(
            cmd,
            stdout=log,
            stderr=subprocess.STDOUT,
            env=env,
            cwd=str(cwd) if cwd else None,
        )
        proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()
        raise RuntimeError(f"command timed out after {timeout}s: {' '.join(cmd)}")
    if proc.returncode != 0:
        raise RuntimeError(f"command failed ({proc.returncode}): {' '.join(cmd)}")


def probe_duration(video: Path, settings: Settings | None = None) -> float:
    cfg = _resolve_settings(settings)
    out = subprocess.run(
        [
            cfg.ffprobe,
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(video),
        ],
        capture_output=True,
        text=True,
    )
    if out.returncode != 0 or not out.stdout.strip():
        raise RuntimeError("could not read video duration (ffprobe failed)")
    try:
        return float(out.stdout.strip())
    except ValueError as exc:
        raise RuntimeError(f"unexpected ffprobe output: {out.stdout.strip()}") from exc


def pick_fps(duration: float) -> float:
    if duration <= 0:
        raise ValueError(f"video duration must be positive, got {duration}")
    fps = min(FPS_MAX, TARGET_FRAMES / duration)
    fps = max(FPS_MIN, fps)
    if fps * duration > MAX_FRAMES:
        fps = MAX_FRAMES / duration
    return max(FPS_MIN, fps)


def extract_frames(job: Path, log: IO[str], settings: Settings | None = None) -> Path:
    cfg = _resolve_settings(settings)
    video = job / "video.mp4"
    frames = job / "frames"
    if frames.exists():
        shutil.rmtree(frames)
    frames.mkdir(parents=True)
    duration = probe_duration(video, settings=cfg)
    fps = pick_fps(duration)
    log.write(f"duration={duration:.1f}s fps={fps:.2f}\n")
    log.flush()
    run(
        [
            cfg.ffmpeg,
            "-y",
            "-loglevel",
            "error",
            "-i",
            str(video),
            "-vf",
            f"fps={fps},scale=1280:-2",
            "-qscale:v",
            "2",
            str(frames / "frame_%04d.jpg"),
        ],
        log,
    )
    n = len(list(frames.glob("*.jpg")))
    if n < 8:
        raise RuntimeError(f"only {n} frames extracted (video too short or unreadable)")
    return frames


def run_sfm(job: Path, log: IO[str], settings: Settings | None = None) -> Path:
    cfg = _resolve_settings(settings)
    dataset = job / "dataset"
    shutil.rmtree(dataset, ignore_errors=True)
    dataset.mkdir(parents=True)
    frames = job / "frames"
    db = dataset / "db.db"
    run(
        [
            cfg.colmap,
            "feature_extractor",
            "--database_path",
            str(db),
            "--image_path",
            str(frames),
            "--ImageReader.single_camera",
            "1",
            "--ImageReader.camera_model",
            "OPENCV",
            "--FeatureExtraction.use_gpu",
            "1",
            "--SiftExtraction.max_num_features",
            "16384",
        ],
        log,
        cwd=dataset,
    )
    run(
        [
            cfg.colmap,
            "sequential_matcher",
            "--database_path",
            str(db),
            "--SequentialMatching.overlap",
            "10",
            "--FeatureMatching.use_gpu",
            "1",
        ],
        log,
        cwd=dataset,
    )
    # COLMAP 3.13 mapper requires output_path to exist before invocation.
    sparse_dir = dataset / "sparse"
    sparse_dir.mkdir(exist_ok=True)
    run(
        [
            cfg.colmap,
            "mapper",
            "--database_path",
            str(db),
            "--image_path",
            str(frames),
            "--output_path",
            str(sparse_dir),
        ],
        log,
        cwd=dataset,
    )
    sparse0 = dataset / "sparse" / "0"
    if not sparse0.exists():
        raise RuntimeError("COLMAP mapper produced no model (could not estimate camera poses)")
    run(
        [
            cfg.colmap,
            "image_undistorter",
            "--image_path",
            str(frames),
            "--input_path",
            str(sparse0),
            "--output_path",
            str(dataset / "dense"),
            "--output_type",
            "COLMAP",
        ],
        log,
        cwd=dataset,
    )
    # COLMAP 3.13 image_undistorter writes to dense/sparse/ without the 0/ subdir
    # expected by Flux-GS's scene loader.
    dense_sparse = dataset / "dense" / "sparse"
    if not (dense_sparse / "0").exists():
        zero = dense_sparse / "0"
        zero.mkdir(parents=True, exist_ok=True)
        for item in list(dense_sparse.iterdir()):
            if item.name != "0":
                shutil.move(str(item), str(zero / item.name))
    return dataset / "dense"


def _tail(log_path: Path, n: int = 4000) -> str:
    try:
        with open(log_path, "rb") as f:
            f.seek(0, 2)
            size = f.tell()
            f.seek(max(0, size - n))
            return f.read().decode("utf-8", "replace")
    except FileNotFoundError:
        return ""


def sfm_progress(log_path: Path, st: dict) -> float:
    del st
    text = _tail(log_path, 20000)
    registered = len(re.findall(r"Registering image", text))
    frames_dir = log_path.parent / "frames"
    total = len(list(frames_dir.glob("*.jpg"))) if frames_dir.exists() else 0
    return min(0.99, registered / total) if total else 0.0


def train_progress(log_path: Path) -> float:
    text = _tail(log_path)
    m = re.findall(r"(\d+)%\|", text)
    if m:
        return min(1.0, int(m[-1]) / 100.0)
    m = re.findall(r"(\d+)/(\d+)\s*\[", text)
    if m:
        cur, total = int(m[-1][0]), int(m[-1][1])
        if total:
            return min(1.0, cur / total)
    return 0.0


def last_psnr(log_path: Path) -> float | None:
    text = _tail(log_path, 20000)
    m = re.findall(r"\[ITER \d+\] Evaluating test: L1 [\d.eE+-]+ PSNR ([\d.]+)", text)
    return float(m[-1]) if m else None


def run_train(job: Path, quality: str, log: IO[str], settings: Settings | None = None) -> Path:
    cfg = _resolve_settings(settings)
    params = QUALITY[quality]
    dataset = job / "dataset" / "dense"
    output = job / "output"
    shutil.rmtree(output, ignore_errors=True)
    env = dict(os.environ)
    env["OAR_JOB_ID"] = job.name
    env["CUDA_VISIBLE_DEVICES"] = cfg.cuda_device
    cmd = [
        cfg.py_train,
        "train.py",
        "-s",
        str(dataset),
        "-i",
        "images",
        "--eval",
        "--densification_interval",
        "500",
        "--optimizer_type",
        "default",
        "--test_iterations",
        str(params["test_iterations"]),
        "--iterations",
        str(params["iterations"]),
        "-m",
        str(output),
    ]
    if quality == "draft":
        cmd += [
            "--svq_itr",
            str(params["svq_itr"]),
            "--densify_until_iter",
            str(params["densify_until_iter"]),
        ]
    run(cmd, log, env=env, cwd=cfg.flux_gs_dir)
    comp = output / "comp.json"
    if not comp.exists():
        raise RuntimeError("training finished but comp.json was not produced")
    return output


def publish(job: Path, log: IO[str], settings: Settings | None = None) -> Path:
    del log
    cfg = _resolve_settings(settings)
    output = job / "output"
    viewer = cfg.viewer_root / "jobs" / job.name
    shutil.rmtree(viewer, ignore_errors=True)
    viewer.mkdir(parents=True)
    shutil.copy(output / "comp.json", viewer / "model.json")
    (viewer / "index.html").write_text(
        """<!DOCTYPE html>
<html lang="en" dir="ltr">
    <head>
        <title>FluxGS viewer - %s</title>
        <meta charset="utf-8" />
        <meta name="viewport" content="width=device-width, initial-scale=1, minimum-scale=1, maximum-scale=1, user-scalable=no" />
        <meta name="apple-mobile-web-app-capable" content="yes" />
        <meta name="apple-mobile-web-app-status-bar-style" content="black-translucent" />
        <link rel="stylesheet" href="../../render_shared/viewer.css" />
    </head>
    <body>
        <script src="main.js"></script>
        <script src="../../render_shared/main.js"></script>
    </body>
</html>
"""
        % job.name
    )
    (viewer / "main.js").write_text(
        'window.FLUX_GS_CONFIG = {\n'
        '    modelBaseUrl: window.location.href,\n'
        '    defaultModel: "model.json",\n'
        '};\n'
    )
    return viewer


def cleanup(job: Path) -> None:
    db = job / "dataset" / "db.db"
    if db.exists():
        db.unlink()
    shutil.rmtree(job / "dataset" / "dense", ignore_errors=True)
    shutil.rmtree(job / "frames", ignore_errors=True)
