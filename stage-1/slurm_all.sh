#!/usr/bin/env bash
#SBATCH --partition=large
#SBATCH --account=advanced
#SBATCH --qos=advanced
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=192G
#SBATCH --gres=gpu:3g.90gb:1
#SBATCH --time=5-00:00:00
#SBATCH --signal=B:USR1@300
#SBATCH --job-name=stage1-all
#SBATCH --output=stage1-all-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
script="$PWD/stage-1/slurm_all.sh"
smoke=0
if [[ ${1:-} == --smoke ]]; then
    smoke=1
    shift
fi
run=$(realpath -m "${1:-artifacts/stage1/full_run}")
attempt=${2:-1}
previous=${3:-}
limit=${STAGE1_MAX_JOBS:-10}
[[ "$attempt" =~ ^[1-9][0-9]*$ && "$limit" =~ ^[1-9][0-9]*$ ]] || exit 2
if [[ -n "$previous" ]]; then
    [[ "$previous" =~ ^[0-9]+$ ]] || exit 2
    record=$(scontrol show job "$previous" -o 2>/dev/null || true)
    state=$(sed -n 's/.*JobState=\([^ ]*\).*/\1/p' <<< "$record")
    if [[ -z "$state" ]]; then
        state=$(sacct -X -nP -j "$previous" --format=JobIDRaw,State |
            awk -F'|' -v id="$previous" '$1==id {print $2}')
    fi
    case "$state" in
        COMPLETED|TIMEOUT) ;;
        *) echo "Refusing restart after job $previous state=${state:-unknown}" >&2; exit 1 ;;
    esac
fi
if (( smoke )); then
    run="$PWD/artifacts/stage1/smoke/$SLURM_JOB_ID"
    limit=1
fi

mkdir -p "$run"
exec 9>>"$run/.slurm.lock"
flock -n 9 || { echo "Another job owns $run" >&2; exit 1; }
unset PYTHONPATH PYTHONHOME
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python=${STAGE1_PYTHON:-$PWD/.venv-stage1/bin/python}
export STAGE1_STOP_FILE="$run/.stop-${SLURM_JOB_ID:?}-${SLURM_RESTART_COUNT:-0}"
echo "Job=$SLURM_JOB_ID allocation=$attempt/$limit run=$run"

# Keep the submission directory at the repo root even when resubmitting.
next=''
warned=0
warn() {
    if (( warned )); then return; fi
    warned=1
    if (( attempt < limit )); then
        if next=$(sbatch --parsable --dependency="afterany:$SLURM_JOB_ID" \
                "$script" "$run" "$((attempt+1))" "$SLURM_JOB_ID"); then
            next=${next%%;*}
            echo "Queued successor $next"
        else
            next=''
            echo "Could not queue successor" >&2
        fi
    fi
    touch "$STAGE1_STOP_FILE"
}
cancel_next() {
    if [[ -n "$next" ]]; then scancel "$next" || echo "Check pending job $next" >&2; fi
}
trap warn USR1
(
    cd stage-1
    "$python" -c 'import torch, xgboost, pytorch_forecasting
if not torch.cuda.is_available(): raise SystemExit("PyTorch CUDA unavailable")
print("GPU:", torch.cuda.get_device_name(0))'
    "$python" smoke_lightgbm_cuda.py
    export LIGHTGBM_CUDA_READY=1
    if (( smoke )); then
        "$python" smoke_model_adapters.py --group trees --output "$run"
        exec "$python" smoke_model_adapters.py --group torch --output "$run"
    fi
    exec "$python" -u -m stage1.cli run --config stage1_config.json --output-dir "$run" --resume
) &
worker=$!
# Hard timeout also sends TERM. Leave the successor to check the final Slurm state.
trap 'trap "" USR1; kill -TERM "$worker" 2>/dev/null || true; exit 143' TERM INT
while true; do
    status=0
    wait "$worker" || status=$?
    # A trapped USR1 interrupts bash's wait, not the running model fit.
    if (( status == 128 + $(kill -l USR1) && warned )); then continue; fi
    break
done
trap '' USR1
if (( status == 75 && warned )); then
    if [[ -n "$next" ]]; then exit 0; fi
    echo "Stopped at a checkpoint. Resubmit manually with run directory $run" >&2
elif (( status != 143 && status != 137 )); then
    cancel_next
fi
exit "$status"
