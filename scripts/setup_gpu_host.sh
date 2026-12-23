#!/usr/bin/env bash
# Provision FluxGS Studio dependencies on a Linux NVIDIA GPU host (>= 24 GB VRAM).
# Clones upstream Flux-GS, flux-gs-project, and mpeg-pcc-tmc13 (release-v23.0-rc2)
# under ./upstream/, builds tmc3, applies the repository's patches, creates conda
# environments for Flux-GS training and COLMAP 3.13, warms LPIPS weights, and installs
# fluxgs-studio in editable mode.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
UPSTREAM="${FLUXGS_UPSTREAM_DIR:-$REPO_ROOT/upstream}"
ENV_FLUXGS="${FLUXGS_TRAIN_ENV:-flux-gs}"
ENV_COLMAP="${FLUXGS_COLMAP_ENV:-colmap}"
TORCH_CUDA_ARCH="${TORCH_CUDA_ARCH_LIST:-8.6}"
MAMBA="$(command -v mamba || command -v conda)"

mkdir -p "$UPSTREAM"

echo "==> [1/6] Cloning upstream repositories into $UPSTREAM"
if [ ! -d "$UPSTREAM/Flux-GS/.git" ]; then
  git clone https://github.com/xiaobiaodu/Flux-GS.git "$UPSTREAM/Flux-GS"
fi
if [ ! -d "$UPSTREAM/flux-gs-project/.git" ]; then
  git clone https://github.com/xiaobiaodu/flux-gs-project.git "$UPSTREAM/flux-gs-project"
fi
if [ ! -d "$UPSTREAM/mpeg-pcc-tmc13/.git" ]; then
  git clone --branch release-v23.0-rc2 --depth 1 \
    https://github.com/MPEGGroup/mpeg-pcc-tmc13.git "$UPSTREAM/mpeg-pcc-tmc13"
fi

echo "==> [2/6] Building mpeg-pcc-tmc13 (tmc3) at upstream/mpeg-pcc-tmc13/build/tmc3/tmc3"
# Flux-GS resolves ../mpeg-pcc-tmc13/build/tmc3/tmc3 relative to upstream/Flux-GS/.
mkdir -p "$UPSTREAM/mpeg-pcc-tmc13/build"
cmake -S "$UPSTREAM/mpeg-pcc-tmc13" -B "$UPSTREAM/mpeg-pcc-tmc13/build" -DCMAKE_BUILD_TYPE=Release
cmake --build "$UPSTREAM/mpeg-pcc-tmc13/build" --target tmc3 -j"$(nproc)"
"$UPSTREAM/mpeg-pcc-tmc13/build/tmc3/tmc3" --help 2>&1 | head -n 1

echo "==> [3/6] Applying idempotent Flux-GS and WebGL viewer patches"
python3 "$REPO_ROOT/patches/apply_flux_gs_patches.py" --flux-gs-dir "$UPSTREAM/Flux-GS"
python3 "$REPO_ROOT/patches/apply_viewer_patches.py" --viewer-dir "$UPSTREAM/flux-gs-project"

echo "==> [4/6] Creating training environment ($ENV_FLUXGS)"
if ! "$MAMBA" env list | awk '{print $1}' | grep -qx "$ENV_FLUXGS"; then
  "$MAMBA" create -n "$ENV_FLUXGS" python=3.11 -y
fi
ENV_PREFIX="$("$MAMBA" run -n "$ENV_FLUXGS" python -c 'import sys; print(sys.prefix)')"
"$ENV_PREFIX/bin/python" -m pip install --no-cache-dir \
  torch torchvision --index-url https://download.pytorch.org/whl/cu126
"$ENV_PREFIX/bin/python" -m pip install "setuptools<81"

# Use system CUDA 12.x toolkit if compatible (major == 12); otherwise install conda cuda-nvcc 12.6.
USE_CUDA_HOME=""
if [ -x /usr/local/cuda/bin/nvcc ]; then
  SYS_CUDA_MAJOR="$(/usr/local/cuda/bin/nvcc --version | sed -n 's/.*release \([0-9]*\)\..*/\1/p')"
  if [ "$SYS_CUDA_MAJOR" = "12" ]; then
    USE_CUDA_HOME="/usr/local/cuda"
    echo "    Using system CUDA toolkit at $USE_CUDA_HOME"
  fi
fi

if [ -z "$USE_CUDA_HOME" ]; then
  echo "    Installing conda-forge cuda-nvcc=12.6.85 into $ENV_FLUXGS"
  "$MAMBA" install -n "$ENV_FLUXGS" -c conda-forge cuda-nvcc=12.6.85 -y
  "$ENV_PREFIX/bin/python" -m pip install "nvidia-cuda-nvcc-cu12==12.6.85"
  [ -e "$ENV_PREFIX/lib64" ] || ln -s "$ENV_PREFIX/lib" "$ENV_PREFIX/lib64"
  SP="$ENV_PREFIX/lib/python3.11/site-packages/nvidia"
  TGT="$ENV_PREFIX/targets/x86_64-linux"
  mkdir -p "$TGT/include" "$ENV_PREFIX/include"
  for d in cublas cufft curand cusparse cusolver cudnn cusparselt nccl nvjitlink cuda_runtime cuda_nvcc cuda_cupti cuda_nvrtc nvtx; do
    if [ -d "$SP/$d/include" ]; then
      for f in "$SP/$d/include"/*; do
        t="$TGT/include/$(basename "$f")"
        [ -e "$t" ] || [ -L "$t" ] || ln -s "$f" "$t"
      done
    fi
    if [ -d "$SP/$d/lib" ]; then
      for f in "$SP/$d/lib"/*; do
        t="$ENV_PREFIX/lib/$(basename "$f")"
        [ -e "$t" ] || [ -L "$t" ] || ln -s "$f" "$t"
      done
    fi
  done
  for f in "$TGT/include"/*; do
    t="$ENV_PREFIX/include/$(basename "$f")"
    [ -e "$t" ] || [ -L "$t" ] || ln -s "$f" "$t"
  done
  (
    cd "$ENV_PREFIX/lib"
    for so in *.so.12; do [ -e "$so" ] || continue; base="${so%.so.12}"; [ -e "$base.so" ] || ln -s "$so" "$base.so"; done
    for so in libcudnn*.so.9; do [ -e "$so" ] || continue; base="${so%.so.9}"; [ -e "$base.so" ] || ln -s "$so" "$base.so"; done
  )
  USE_CUDA_HOME="$ENV_PREFIX"
fi

(
  cd "$UPSTREAM/Flux-GS"
  CUDA_HOME="$USE_CUDA_HOME" TORCH_CUDA_ARCH_LIST="$TORCH_CUDA_ARCH" \
    PATH="$ENV_PREFIX/bin:$USE_CUDA_HOME/bin:$PATH" \
    "$ENV_PREFIX/bin/python" -m pip install --no-build-isolation -r requirements.txt
)

echo "==> [5/6] Creating COLMAP 3.13 CUDA environment ($ENV_COLMAP) & warming LPIPS weights"
if ! "$MAMBA" env list | awk '{print $1}' | grep -qx "$ENV_COLMAP"; then
  "$MAMBA" create -n "$ENV_COLMAP" -c conda-forge "colmap=3.13.0=cuda_126*" -y
fi
(
  cd "$UPSTREAM/Flux-GS"
  "$ENV_PREFIX/bin/python" -c "
from lpipsPyTorch.modules.utils import get_state_dict
for net in ('vgg', 'alex'):
    get_state_dict(net_type=net)
print('LPIPS weights ready')"
)

echo "==> [6/6] Installing fluxgs-studio service package"
python3 -m pip install -e "$REPO_ROOT"

echo
echo "Setup complete. Export FLUXGS_COLMAP and FLUXGS_PY_TRAIN, then run:"
echo "  uvicorn fluxgs_studio.app:app --host 127.0.0.1 --port 8000"
