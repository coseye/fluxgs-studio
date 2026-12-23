from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

MAX_UPLOAD_MB = 500
MAX_DURATION_S = 180
MAX_FRAMES = 250
TARGET_FRAMES = 150
FPS_MAX = 15.0
FPS_MIN = 1.0

STAGE_WEIGHTS: dict[str, tuple[float, float]] = {
    "extract": (0.00, 0.05),
    "sfm": (0.05, 0.25),
    "train": (0.25, 0.95),
    "publish": (0.95, 1.00),
}

QUALITY: dict[str, dict[str, int]] = {
    "draft": {
        "iterations": 20_000,
        "test_iterations": 20_000,
        "svq_itr": 19_500,
        "densify_until_iter": 13_000,
    },
    "high": {
        "iterations": 30_000,
        "test_iterations": 30_000,
    },
}

ALLOWED_EXT: frozenset[str] = frozenset({".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v"})


@dataclass
class Settings:
    base_dir: Path = field(default_factory=Path.cwd)
    jobs_dir: Path = field(default_factory=lambda: Path.cwd() / "jobs")
    viewer_root: Path = field(default_factory=lambda: Path.cwd() / "upstream" / "flux-gs-project")
    flux_gs_dir: Path = field(default_factory=lambda: Path.cwd() / "upstream" / "Flux-GS")
    ffmpeg: str = "ffmpeg"
    ffprobe: str = "ffprobe"
    colmap: str = "colmap"
    py_train: str = field(default_factory=lambda: sys.executable)
    cuda_device: str = "0"
    demo_url: str = ""
    demo_title: str = ""
    demo_meta: str = ""
    max_upload_mb: int = MAX_UPLOAD_MB
    max_duration_s: int = MAX_DURATION_S


def load_settings() -> Settings:
    base_dir = Path(os.environ.get("FLUXGS_BASE", Path.cwd()))
    jobs_dir = Path(os.environ.get("FLUXGS_JOBS_DIR", base_dir / "jobs"))
    viewer_root = Path(
        os.environ.get("FLUXGS_VIEWER_ROOT", base_dir / "upstream" / "flux-gs-project")
    )
    flux_gs_dir = Path(os.environ.get("FLUXGS_FLUX_GS_DIR", base_dir / "upstream" / "Flux-GS"))
    return Settings(
        base_dir=base_dir,
        jobs_dir=jobs_dir,
        viewer_root=viewer_root,
        flux_gs_dir=flux_gs_dir,
        ffmpeg=os.environ.get("FFMPEG", "ffmpeg"),
        ffprobe=os.environ.get("FFPROBE", "ffprobe"),
        colmap=os.environ.get("FLUXGS_COLMAP", "colmap"),
        py_train=os.environ.get("FLUXGS_PY_TRAIN", sys.executable),
        cuda_device=os.environ.get("FLUXGS_CUDA_DEVICE", "0"),
        demo_url=os.environ.get("FLUXGS_DEMO_URL", "").strip(),
        demo_title=os.environ.get("FLUXGS_DEMO_TITLE", "").strip(),
        demo_meta=os.environ.get("FLUXGS_DEMO_META", "").strip(),
        max_upload_mb=MAX_UPLOAD_MB,
        max_duration_s=MAX_DURATION_S,
    )


settings = load_settings()
