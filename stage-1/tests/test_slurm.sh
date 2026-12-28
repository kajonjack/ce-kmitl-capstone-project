#!/usr/bin/env bash
# Run from the repository root. No Slurm client, GPU or cloud credentials needed.
set -euo pipefail
work=$(mktemp -d)
trap 'rm -f "$work"/{.slurm.lock,.stop-101-0,submitted,cancelled,trained,python}; rmdir "$work"' EXIT
export work SLURM_JOB_ID=101 SLURM_SUBMIT_DIR="$PWD" STAGE1_PYTHON="$work/python"
export SLURM_RESTART_COUNT=0 STAGE1_MAX_JOBS=10
script=stage-1/slurm_all.sh
bash -n "$script"
bash -n stage-1/setup_slurm.sh
grep -Fxq '#SBATCH --partition=large' "$script"
grep -Fxq '#SBATCH --gres=gpu:3g.90gb:1' "$script"
scontrol() { echo "JobId=100 JobState=$prior"; }
sacct() { echo '100|TIMEOUT'; }
sbatch() { echo "$*" >> "$work/submitted"; echo '102;cluster'; }
scancel() { echo "$1" > "$work/cancelled"; }
flock() { [[ "$scenario" != locked ]]; }
export -f scontrol sacct sbatch scancel flock
cat > "$work/python" <<'FAKE'
#!/usr/bin/env bash
set -eu
if [[ "$1" != -u ]]; then exit 0; fi
[[ "$*" == "-u -m stage1.cli run --config stage1_config.json --output-dir $work --resume" ]] || exit 3
echo ok >> "$work/trained"
if [[ "$scenario" == complete ]]; then exit 0; fi
kill -USR1 "$PPID"
for ((i=0; i<100; i++)); do
    if [[ -f "$STAGE1_STOP_FILE" ]]; then
        if [[ "$scenario" == failed ]]; then exit 2; fi
        exit 75
    fi
    sleep .05
done
exit 4
FAKE
chmod +x "$work/python"
export scenario=complete prior=CANCELLED
if bash "$script" "$work" 2 100; then exit 1; fi
scenario=locked
if bash "$script" "$work"; then exit 1; fi
[[ ! -f "$work/trained" ]]
scenario=complete
prior=''
bash "$script" "$work" 2 100
[[ -f "$work/trained" && ! -f "$work/submitted" ]]
scenario=stop
bash "$script" "$work"
grep -Fq -- "--dependency=afterany:101 $PWD/$script $work 2 101" "$work/submitted"
[[ ! -f "$work/cancelled" ]]
rm -f "$work/.stop-101-0"
scenario=failed
status=0
bash "$script" "$work" || status=$?
[[ "$status" == 2 && $(cat "$work/cancelled") == 102 ]]
rm -f "$work/.stop-101-0"
scenario=stop
status=0
bash "$script" "$work" 10 || status=$?
[[ "$status" == 75 && $(wc -l < "$work/submitted") == 2 ]]
echo "Slurm launcher tests passed"
