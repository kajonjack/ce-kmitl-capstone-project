# Stage 1

Stage 1 implements the experiment registry and runner described in [STAGE_1_IMPLEMENTATION.md](STAGE_1_IMPLEMENTATION.md). It uses the pinned v1 dataset and verifies the F9 publication metadata and CSV checksum before training.

## Full study on Slurm

From the **repository root**, use the [Slurm setup and resume guide](SLURM.md).
After one-time setup, `sbatch stage-1/slurm_all.sh` starts or resumes all 23 canonical
settings across F1–F4, including the regional and station-local partitions.

## Environment

Run commands from this directory. The project Windows environment provides CUDA PyTorch, XGBoost, and PyTorch Forecasting:

```powershell
..\.venv\Scripts\python.exe -m pip install -r requirements-ml.txt
```

For GCS access, authenticate with `gcloud` on the machine that runs the command. On a cloud VM or batch worker, provide Application Default Credentials through the platform's workload identity or service account. The worker needs read access to the configured dataset, manifest, and success marker.

The native Windows LightGBM wheel is CPU-only. Stage 1 configures LightGBM with `device_type=cuda`, which requires a Linux CUDA build. The tested local setup is Ubuntu 24.04 under WSL with CUDA Toolkit 12.8.

Build and smoke-test LightGBM in WSL from PowerShell while your current directory is `stage-1`:

```powershell
$stage1 = (Resolve-Path .).Path
$stage1Wsl = (wsl.exe -d Ubuntu-24.04 -- wslpath -u "$stage1").Trim()
wsl.exe -d Ubuntu-24.04 -u root -- bash -lc "cd '$stage1Wsl' && bash setup_cuda_wsl.sh"
```

Prepare the additional data and CLI dependencies needed by the WSL LightGBM runner:

```powershell
$stage1 = (Resolve-Path .).Path
$stage1Wsl = (wsl.exe -d Ubuntu-24.04 -- wslpath -u "$stage1").Trim()
wsl.exe -d Ubuntu-24.04 -u root -- bash -lc "cd '$stage1Wsl' && bash setup_stage1_wsl.sh"
```

`setup_stage1_wsl.sh` installs CPU Torch for Stage 1 module imports plus pandas, PyArrow, dotenv, and the GCS client. The LightGBM model itself uses CUDA. `run_cuda_wsl.sh` sets the CUDA 12.8 library path and uses the Windows gcloud profile for local WSL runs.

## Plan and validate

Start with the registry-only plan:

```powershell
..\.venv\Scripts\python.exe -m stage1.cli plan --config stage1_config.json
```

Count work against the verified dataset and inspect folds and partitions before training:

```powershell
..\.venv\Scripts\python.exe -m stage1.cli plan --config stage1_config.json --data-aware --json `
  > ..\artifacts\stage1\data_aware_plan.json
```

Validate the configured GCS publication:

```powershell
..\.venv\Scripts\python.exe -m stage1.cli validate --config stage1_config.json
```

The data-aware plan downloads and verifies the dataset once, then writes a reusable checksum-protected analysis cache under `artifacts/stage1/plan_cache/`. It does not fit models.

## Smoke-test the adapters

These synthetic smoke runs check the adapters and do not train on the Stage 1 dataset:

```powershell
..\.venv\Scripts\python.exe smoke_model_adapters.py --group trees
..\.venv\Scripts\python.exe smoke_model_adapters.py --group torch
$stage1 = (Resolve-Path .).Path
$stage1Wsl = (wsl.exe -d Ubuntu-24.04 -- wslpath -u "$stage1").Trim()
wsl.exe -d Ubuntu-24.04 -u root -- bash -lc "cd '$stage1Wsl' && bash run_cuda_wsl.sh smoke_lightgbm_cuda.py"
```

The LightGBM smoke must report `device: cuda`. Reports are written under `artifacts/stage1/smoke/`.

## Run experiments

Run one setting and fold, for example XGBoost A01 on F1:

```powershell
..\.venv\Scripts\python.exe -m stage1.cli run `
  --config stage1_config.json --experiment A01 --fold F1 `
  --output-dir artifacts/stage1/a01_f1 --resume
```

Run LightGBM A02 on F1 under WSL using the same Stage 1 configuration:

```powershell
$stage1 = (Resolve-Path .).Path
$stage1Wsl = (wsl.exe -d Ubuntu-24.04 -- wslpath -u "$stage1").Trim()
wsl.exe -d Ubuntu-24.04 -u root -- bash -lc `
  "cd '$stage1Wsl' && bash run_cuda_wsl.sh -m stage1.cli run --config stage1_config.json --experiment A02 --fold F1 --output-dir artifacts/stage1/a02_f1 --resume"
```

Run the full study in a Linux environment that has all five model adapters installed and a CUDA LightGBM build:

```bash
python -m stage1.cli run \
  --config stage1_config.json --output-dir artifacts/stage1/full_run --resume
```

The registry has 35 logical conditions, 23 canonical settings, and 12 reuse aliases. Without filters, `run` executes all canonical settings and all four folds. Use repeated `--experiment` or `--fold` options to select work. On native Windows, A02's CUDA LightGBM fits are blocked; use Linux/WSL for A02. For a cloud batch worker, use a Linux NVIDIA runtime with CUDA 12.8-compatible drivers and the same Stage 1 files; the worker identity needs GCS read access and the output directory must be persisted by the batch platform.

Artifacts include per-partition prediction shards, models, preprocessors, fold evaluation keys, and final metric/coverage reports under the selected output directory. Add `--resume` to reuse verified completed shards.

## Model adapters

XGBoost and LightGBM provide tree models; LSTM and GRU use PyTorch; TFT uses PyTorch Forecasting's stock `TemporalFusionTransformer` with `TimeSeriesDataSet`, a 28-step encoder, and a 7-step decoder. Direct training fits seven models, one per horizon; joint training fits one shared seven-output model.

## Tested status

Synthetic adapter smoke runs passed for XGBoost, LightGBM CUDA, LSTM, GRU, and TFT. LightGBM 4.7.0 completed A02/F1 on the verified dataset with seven CUDA fits. A02/F2 was started and interrupted after two fits. The complete Stage 1 study has not been completed. Native Windows does not support the configured LightGBM CUDA backend.
