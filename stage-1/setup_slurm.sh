#!/usr/bin/env bash
# Run once on a Linux build node with a compatible CUDA toolkit and host compiler.
set -euo pipefail
cd "$(dirname "$0")/.."
unset PYTHONPATH PYTHONHOME
export PYTHONNOUSERSITE=1
export CMAKE_BUILD_PARALLEL_LEVEL=${CMAKE_BUILD_PARALLEL_LEVEL:-2}
command -v nvcc >/dev/null || { echo "Load the cluster CUDA toolkit (nvcc) first." >&2; exit 1; }
# KMITL has CUDA 12.0 and defaults to a newer GCC than this nvcc supports.
# Include PTX so the B200 driver can JIT the kernels on Blackwell.
if nvcc --version | grep -q 'release 12.0,' && command -v g++-11 >/dev/null; then
    export CC=gcc-11 CXX=g++-11 CUDAHOSTCXX=g++-11
    export CUDAARCHS=90
fi
python3 -c 'import sys; assert sys.version_info >= (3, 11), "Use Python 3.11 or newer"'
python3 -m venv .venv-stage1
python="$PWD/.venv-stage1/bin/python"
"$python" -m pip install --upgrade pip
"$python" -m pip install --index-url "${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu128}" 'torch>=2.6,<3'
"$python" -m pip install 'numpy>=1.26,<3' 'pandas>=2.2,<3' pyarrow 'google-cloud-storage>=2.18,<4' \
    'python-dotenv>=1,<2' 'scikit-learn>=1.6,<2' 'xgboost>=3.1,<4' 'pytorch-forecasting>=1.5,<2'
"$python" -m pip install --no-cache-dir --no-binary=lightgbm --force-reinstall --no-deps \
    --config-settings=cmake.define.USE_CUDA=ON 'lightgbm>=4.6,<5'
"$python" -m pip check
cd stage-1
"$python" -m stage1.cli plan --config stage1_config.json
