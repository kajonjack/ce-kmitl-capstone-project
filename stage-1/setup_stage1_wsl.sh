#!/usr/bin/env bash
set -euo pipefail

# Minimal orchestration dependencies for running the LightGBM CUDA jobs in WSL.
# Other Stage 1 adapters run in the Windows project venv.
VENV_DIR=/opt/ce-kmitl-stage1-lightgbm
source "$VENV_DIR/bin/activate"

python -m pip install --index-url https://download.pytorch.org/whl/cpu \
  'torch==2.14.1+cpu'
python -m pip install \
  'pandas>=2.2,<3' 'pyarrow>=18,<25' 'python-dotenv>=1,<2' \
  'google-cloud-storage>=2.18,<4'

python -m pip check
