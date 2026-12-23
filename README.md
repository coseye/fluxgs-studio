# FluxGS Studio

Self-hosted web service that turns a short video into a compressed **3D Gaussian Splatting** scene served in an interactive browser **WebGL viewer**.

> **Sanitization & independence notice:** This repository contains only the clean service code, worker queue, orchestration pipeline, patch scripts, setup tooling, and unit tests. All client identifiers, subject videos, trained models, compiled binaries, and ephemeral cloud host details have been removed. Upstream components (`Flux-GS`, `flux-gs-project`, `COLMAP`, `mpeg-pcc-tmc13`) are cloned during GPU setup and retain their respective licenses.

## Architecture

```text
Browser
  ├─ GET  /                  Upload UI, quality selector, live job cards
  ├─ POST /api/jobs          Streaming video upload (<=500 MB, <=3 min)
  ├─ GET  /api/jobs[/{id}]   Progress, stage, PSNR, error status
  ├─ GET  /viewer/jobs/<id>/ Static WebGL viewer (flux-gs-project)
  └─ GET  /healthz           Service & active-job liveness probe
         │
         ▼
FastAPI + Serial GPU Worker (crash-safe stale-job requeue)
  1. extract   ffmpeg adaptive sampling (fps = clamp(150/dur, 1, 15), cap 250)
  2. sfm       COLMAP 3.13 GPU SIFT -> sequential_matcher (overlap 10)
               -> mapper (pre-created sparse/) -> image_undistorter -> sparse/0/
  3. train     Flux-GS (draft: 20k iters + SVQ@19.5k | high: 30k iters)
               -> MPEG GPCC (tmc3) compression -> comp.json
  4. publish   Copies model.json + index.html + main.js into viewer tree
  5. cleanup   Deletes db.db, dense/, frames/ (keeps video.mp4 & output/)
```

## REST API

| Method | Path | Description |
|---|---|---|
| `GET` | `/` | Web UI (upload dropzone, quality selector, job polling; optional demo card via env vars) |
| `POST` | `/api/jobs` | Multipart upload: `file` (`.mp4`, `.mov`, `.mkv`, `.webm`, `.avi`, `.m4v`), `quality` (`draft` \| `high`) |
| `GET` | `/api/jobs` | All jobs ordered newest-first |
| `GET` | `/api/jobs/{id}` | Job status (`queued` \| `processing` \| `ready` \| `failed`), stage, progress `0–1`, PSNR, error |
| `GET` | `/viewer/*` | Static WebGL viewer (`FLUXGS_VIEWER_ROOT`), published scenes at `/viewer/jobs/<id>/` |
| `GET` | `/healthz` | `{"status": "ok", "current_job": <id \| null>}` |

## Environment variables

All variables are optional; defaults resolve relative to the current working directory.

| Variable | Default | Purpose |
|---|---|---|
| `FLUXGS_BASE` | `$PWD` | Base service directory |
| `FLUXGS_JOBS_DIR` | `$FLUXGS_BASE/jobs` | Per-job runtime storage (`video.mp4`, `status.json`, `run.log`, `output/`) |
| `FLUXGS_VIEWER_ROOT` | `$FLUXGS_BASE/upstream/flux-gs-project` | Static WebGL viewer root where `jobs/<id>/` is published |
| `FLUXGS_FLUX_GS_DIR` | `$FLUXGS_BASE/upstream/Flux-GS` | Cloned `Flux-GS` directory (training cwd) |
| `FLUXGS_COLMAP` | `colmap` | Path to COLMAP 3.13 CUDA binary |
| `FLUXGS_PY_TRAIN` | `sys.executable` | Python interpreter for the `flux-gs` training environment |
| `FFMPEG` / `FFPROBE` | `ffmpeg` / `ffprobe` | Media extraction and duration probing binaries |
| `FLUXGS_CUDA_DEVICE` | `0` | Value exported as `CUDA_VISIBLE_DEVICES` for training |
| `FLUXGS_AUTOSTART_WORKER` | `1` | Set to `0` to run the API without starting the background worker thread |
| `FLUXGS_DEMO_URL` / `TITLE` / `META` | `""` | Optional pre-trained demo card shown on `/` when configured |

## Verified GPU benchmarks

Measured end-to-end on a 4K portrait test video (207 frames @ 29.6 fps, 105 frames extracted @ 15 fps, 104/105 registered by COLMAP) using a single **NVIDIA RTX 3090 (24 GB)**:

| Preset | Iterations | Test PSNR | Train PSNR | SSIM | LPIPS | Gaussians | Compressed `comp.json` | Wall Time |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `draft` | 20,000 (`--svq_itr 19500`, `--densify_until_iter 13000`) | **33.02 dB** | — | — | — | 61,324 | ~0.78 MB | ~11 min (COLMAP ~5m, train ~6m) |
| `high` | 30,000 | **33.10 dB** | 35.36 dB | 0.944 | 0.242 | 59,891 | 0.72 MB | ~19–20 min (COLMAP ~5.2m, train 13m49s) |

## Engineering fixes & gotchas

These bugs were hit and verified during real GPU runs and are captured directly in `src/` and `patches/`:

1. **Silent 50%-hang in nested WebGL job viewers (`patches/apply_viewer_patches.py`).** Upstream `render_shared/main.js` resolved `../tools/tmc3.js` against `window.location.href`. That works one level deep (`/viewer/demo/`), but at `/viewer/jobs/<id>/` it requested `/viewer/jobs/tools/tmc3.js` (404), swallowed the `importScripts` exception, and hung forever at *"Decomposing model 50%"*. Fixed by capturing `document.currentScript.src` synchronously at script top (before any `await`) and surfacing worker load errors to the page. Verified across depths 1–3 by `scripts/verify_worker_url.mjs`.
2. **GPCC (`tmc3`) decode crash, flag spacing bug, and relative path lookup (`patches/apply_flux_gs_patches.py`).** Upstream `utils/gpcc_utils.py` concatenated `--positionQuantisationEnabled=1` with `--intra_pred_max_node_size_log2=3` without a space, triggered a `"bypass buffer exceeded"` decode failure on `mpeg-pcc-tmc13` v23 with `--inferredDirectCodingMode=3` (switched to `0`), and invokes `../mpeg-pcc-tmc13/build/tmc3/tmc3` relative to the `Flux-GS` directory (why `setup_gpu_host.sh` builds `tmc3` inside `upstream/mpeg-pcc-tmc13/`).
3. **C++20 `<cstdint>` & CUDA 12.x `nvcc` compatibility.** Submodule `.cu`/`.h` files compiled under `-std=c++20` omit `#include <cstdint>`; `apply_flux_gs_patches.py` inserts it idempotently. `scripts/setup_gpu_host.sh` prefers system CUDA 12.x `nvcc` (verified with CUDA 12.8 against PyTorch `cu126`) and falls back to conda-forge `cuda-nvcc=12.6.85` with symlinked pip NVIDIA headers/libs when system CUDA is 13.x.
4. **COLMAP 3.13 CLI and layout changes (`pipeline.py`).** Uses `--FeatureExtraction.use_gpu` / `--FeatureMatching.use_gpu`, pre-creates `dataset/sparse/` before `colmap mapper` (otherwise `output_path is not a directory`), and moves `image_undistorter`'s `dense/sparse/*` output into `dense/sparse/0/` as expected by Flux-GS.
5. **Adaptive frame sampling.** Scales FPS via `clamp(150 / duration, 1, 15)` with a 250-frame hard cap so 3-minute uploads finish SfM in minutes instead of hours.
6. **Crash-safe serial worker (`worker.py`).** Uses atomic `status.json` writes (`os.replace`) and requeues any job left in `processing` on restart so process restarts never orphan the queue.

## Quick start

### Local CPU development & tests

Runs on any machine with Python 3.11+ (no GPU required; subprocess stages are mocked):

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[dev]"
.venv/bin/pytest -v tests
node scripts/verify_worker_url.mjs
```

### Full GPU host provisioning

Requires Linux, an NVIDIA GPU with **≥ 24 GB VRAM** (RTX 3090-class, compute capability ≥ 8.6), ~20 GB free disk, `mamba`/`conda`, `cmake`, `ffmpeg`, and internet access:

```bash
bash scripts/setup_gpu_host.sh
export FLUXGS_COLMAP="$(conda info --base)/envs/colmap/bin/colmap"
export FLUXGS_PY_TRAIN="$(conda info --base)/envs/flux-gs/bin/python"
uvicorn fluxgs_studio.app:app --host 127.0.0.1 --port 8000
```

See [deploy/fluxgs-studio.service](deploy/fluxgs-studio.service) and [deploy/Caddyfile.example](deploy/Caddyfile.example) for example systemd and reverse-proxy configs.

## Upstream attribution

- [xiaobiaodu/Flux-GS](https://github.com/xiaobiaodu/Flux-GS) — Apache-2.0 (ECCV 2026)
- [xiaobiaodu/flux-gs-project](https://github.com/xiaobiaodu/flux-gs-project) — WebGL compressed Gaussian splatting viewer
- [COLMAP](https://github.com/colmap/colmap) — BSD-3-Clause
- [MPEGGroup/mpeg-pcc-tmc13](https://github.com/MPEGGroup/mpeg-pcc-tmc13) (`release-v23.0-rc2`) — BSD-3-Clause-Clear

## Limitations

- Single-GPU serial queue (~11 min draft / ~20 min high per job on an RTX 3090).
- Videos with insufficient parallax or severe motion blur can fail COLMAP registration with no automatic fallback. (MASt3R-based initialization was evaluated and intentionally excluded due to non-commercial `CC BY-NC-SA` weight licensing.)
- Upload limits default to 500 MB / 3 min / 250 extracted frames.
- Live training requires ≥ 24 GB VRAM; local unit tests cover API validation, worker lifecycle, pipeline command/log handling, and patcher scripts without running CUDA kernels.

## License

MIT — see [LICENSE](LICENSE) for details and third-party upstream notices.
