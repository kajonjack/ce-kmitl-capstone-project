#!/usr/bin/env bash
set -euo pipefail

CUDA_HOME=/usr/local/cuda-12.8
export CUDA_HOME
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/targets/x86_64-linux/lib:/usr/lib/wsl/lib:${LD_LIBRARY_PATH:-}"
export LD_PRELOAD="$CUDA_HOME/targets/x86_64-linux/lib/libcudart.so${LD_PRELOAD:+:$LD_PRELOAD}"
export LIGHTGBM_CUDA_READY=1
WINDOWS_APPDATA="$(cmd.exe /C 'echo %APPDATA%' | tr -d '\r')"
if [[ -n "$WINDOWS_APPDATA" ]]; then
  export CLOUDSDK_CONFIG="$(wslpath -u "$WINDOWS_APPDATA")/gcloud"
fi
exec /opt/ce-kmitl-stage1-lightgbm/bin/python "$@"
