#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
VENV_DIR=/opt/ce-kmitl-stage1-lightgbm
python3 -m venv "$VENV_DIR"
source "$VENV_DIR/bin/activate"
python -m pip install --upgrade pip
# Keep the environment on WSL's Linux filesystem; compiling in /mnt/d is slow.
export CUDA_HOME=/usr/local/cuda-12.8
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/targets/x86_64-linux/lib:/usr/lib/wsl/lib:${LD_LIBRARY_PATH:-}"
export CMAKE_BUILD_PARALLEL_LEVEL="${CMAKE_BUILD_PARALLEL_LEVEL:-2}"
python -m pip install \
  --force-reinstall --no-cache-dir --no-binary=lightgbm \
  --config-settings=cmake.define.USE_CUDA=ON \
  --config-settings=cmake.define.CMAKE_CUDA_ARCHITECTURES=120 \
  'lightgbm>=4.7,<5' 'scikit-learn>=1.6,<2'
export LD_PRELOAD="$CUDA_HOME/targets/x86_64-linux/lib/libcudart.so${LD_PRELOAD:+:$LD_PRELOAD}"
export LIGHTGBM_CUDA_READY=1
python smoke_lightgbm_cuda.py
