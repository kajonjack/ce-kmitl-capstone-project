from __future__ import annotations

import argparse
from datetime import datetime, timezone
import importlib.util
import json
import os
from pathlib import Path
import sys

from .registry import ALIASES, build_registry, validate_registry


ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULTS = {
    "data": "gs://ce-kmitl-capstone-project-data-bucket/air4thai-v1/dataset/all_stations_daily_v2.csv",
    "manifest": "gs://ce-kmitl-capstone-project-data-bucket/air4thai-v1/dataset/manifest_v2.json",
    "success_marker": "gs://ce-kmitl-capstone-project-data-bucket/air4thai-v1/_SUCCESS_v2",
    "manifest_generation": "1797268343453623",
    "seed": 42,
    "development_start": "2017-01-01",
    "development_end": "2024-12-31",
    "folds": {
        "F1": ["2017-01-01", "2020-12-31", "2021-01-01", "2021-12-31"],
        "F2": ["2017-01-01", "2021-12-31", "2022-01-01", "2022-12-31"],
        "F3": ["2017-01-01", "2022-12-31", "2023-01-01", "2023-12-31"],
        "F4": ["2017-01-01", "2023-12-31", "2024-01-01", "2024-12-31"],
    },
    "lookback_days": 28,
    "horizons": [1, 2, 3, 4, 5, 6, 7],
    "loss": "mae",
}


def load_config(path: str | None) -> dict:
    if path is None:
        return dict(DEFAULTS)
    text = Path(path).read_text(encoding="utf-8")
    try:
        values = json.loads(text)
        return {**DEFAULTS, **values}
    except json.JSONDecodeError:
        pass
    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError("Reading YAML config requires PyYAML; use the bundled JSON config or install PyYAML") from exc
    values = yaml.safe_load(text) or {}
    return {**DEFAULTS, **values}


def validate_config(config: dict) -> list[str]:
    errors: list[str] = []
    for field in ("data", "manifest", "success_marker"):
        if not str(config.get(field, "")).startswith("gs://"):
            errors.append(f"{field} must be a gs:// URI")
    if config.get("horizons") != list(range(1, 8)):
        errors.append("horizons must be [1, 2, 3, 4, 5, 6, 7]")
    if config.get("loss") != "mae":
        errors.append("Stage 1 training loss must be MAE")
    if set(config.get("folds", {})) != {"F1", "F2", "F3", "F4"}:
        errors.append("folds must define F1 through F4")
    profiles = config.get("model_profiles", {})
    required_models = {"xgboost", "lightgbm", "lstm", "gru", "tft"}
    if set(profiles) != required_models:
        errors.append("model_profiles must define xgboost, lightgbm, lstm, gru, and tft")
    required_protocol = ("issue_time", "sample_policy", "minimum_partition_train_samples",
                         "coverage_policy", "uncertainty", "neighbor_policy", "regional_policy")
    for field in required_protocol:
        if field not in config:
            errors.append(f"missing protocol setting: {field}")
    if int(config.get("minimum_partition_train_samples", 0) or 0) < 1:
        errors.append("minimum_partition_train_samples must be positive")
    uncertainty = config.get("uncertainty", {})
    if uncertainty and (int(uncertainty.get("block_days", 0)) < 1 or
                        int(uncertainty.get("replicates", 0)) < 1 or
                        uncertainty.get("method") != "paired_date_block_bootstrap"):
        errors.append("uncertainty must define paired_date_block_bootstrap with positive block_days and replicates")
    for model in required_models & set(profiles):
        profile = profiles[model]
        if not isinstance(profile, dict) or not profile:
            errors.append(f"model_profiles.{model} must be a non-empty object")
    if config.get("issue_time") != "end_of_day_t_local":
        errors.append("issue_time must be locked to end_of_day_t_local")
    if config.get("sample_policy") != "complete_seven_observed_targets":
        errors.append("sample_policy must be complete_seven_observed_targets")
    return errors


def fit_plan(rows) -> dict:
    canonical = [row for row in rows if not row.reuse_of]
    global_rows = [row for row in canonical if row.dataset_scope == "global"]
    base = sum(7 if row.strategy == "direct" else 1 for row in global_rows) * 4
    by_model = {}
    for row in canonical:
        by_model[row.model] = by_model.get(row.model, 0) + 1
    return {
        "logical_setting_folds": len(rows) * 4,
        "canonical_setting_folds": len(canonical) * 4,
        "global_fit_count": base,
        "partitioned_fit_formula": "add each eligible regional or station-local partition × 7 horizons for direct, or × 1 for joint, across its folds",
        "by_model_canonical_settings": by_model,
        "partition_count": "data-dependent; reported in fit_index.csv after data preflight",
    }


def gcs_preflight(config: dict) -> dict:
    sys.path.insert(0, str(ROOT))
    try:
        from pm25_relationship.loader import source_metadata
        meta = source_metadata(config["data"], config["manifest"], config["success_marker"],
                               config.get("manifest_generation"))
        status = meta.get("status")
        return {"status": "OBJECTS_PRESENT" if status == "VERIFIED_METADATA_ONLY" else status,
                "metadata": meta, "reason": meta.get("reason")}
    except Exception as exc:
        return {"status": "BLOCKED_DATA_ACCESS", "reason": f"{type(exc).__name__}: {exc}"}


def model_capabilities() -> dict:
    modules = {"xgboost": "xgboost", "lightgbm": "lightgbm", "lstm": "torch", "gru": "torch", "tft": "pytorch_forecasting"}
    available = {"xgboost": True, "lightgbm": True, "lstm": True, "gru": True, "tft": True}
    result = {model: {"dependency": module, "installed": importlib.util.find_spec(module) is not None,
                      "fit_adapter": available[model],
                      "status": "READY" if importlib.util.find_spec(module) and available[model] else "BLOCKED_DEPENDENCY"}
              for model, module in modules.items()}
    try:
        import torch
        result["cuda"] = {"available": torch.cuda.is_available(),
                          "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                          "torch_version": torch.__version__, "cuda_build": torch.version.cuda}
    except Exception as exc:
        result["cuda"] = {"available": False, "reason": f"{type(exc).__name__}: {exc}"}
    if sys.platform == "win32":
        result["lightgbm"]["status"] = "CPU_ONLY_CURRENT_WINDOWS_BUILD"
        result["lightgbm"]["cuda_available"] = False
        result["lightgbm_cuda"] = {"status": "WINDOWS_UNSUPPORTED"}
    else:
        ready = os.environ.get("LIGHTGBM_CUDA_READY") == "1"
        result["lightgbm_cuda"] = {"status": "CUDA_BUILD_SMOKE_PASSED" if ready else "REQUIRES_RUNTIME_BUILD_CHECK",
                                   "cuda_available": ready}
    result["tft_adapter"] = {"status": "STOCK_PYTORCH_FORECASTING_TFT_WIRED",
                              "stock_dependency_installed": importlib.util.find_spec("pytorch_forecasting") is not None,
                              "training_smoke_run": "NOT_RUN"}
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage 1 PM2.5 registry and preflight")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("plan", "validate", "run"):
        cmd = sub.add_parser(name)
        cmd.add_argument("--config")
        cmd.add_argument("--json", action="store_true")
        if name == "plan":
            cmd.add_argument("--data-aware", action="store_true",
                             help="load and verify the dataset, then count real fold/partition fits without training")
        if name == "run":
            cmd.add_argument("--experiment", action="append", dest="experiments")
            cmd.add_argument("--fold", action="append", dest="folds")
            cmd.add_argument("--resume", action="store_true")
            cmd.add_argument("--output-dir")
    args = parser.parse_args(argv)
    config = load_config(args.config)
    errors = validate_config(config)
    counts = validate_registry()
    rows = build_registry()
    capability = model_capabilities()
    report = {"registry": counts, "config_errors": errors,
              "fit_plan": fit_plan(rows),
              "canonical_ids": sorted({r.canonical_id for r in rows}),
              "aliases": ALIASES,
              "experiments": [{"id": r.id, "stage": r.stage, "model": r.model,
                               "feature_set": r.feature_set, "strategy": r.strategy,
                               "neighbor_policy": r.neighbor_policy, "dataset_scope": r.dataset_scope,
                               "canonical_id": r.canonical_id} for r in rows],
              "model_capabilities": capability}
    if args.command == "validate":
        report["gcs"] = gcs_preflight(config)
        report["status"] = "BLOCKED" if errors or report["gcs"]["status"] != "OBJECTS_PRESENT" else "PREFLIGHT_INCOMPLETE"
        report["configured_protocol_items"] = ["model profiles", "complete-seven sample policy", "neighbor policy", "train-only 5-region coordinate clustering", "end-of-day issue time", "common-key coverage policy"]
    if args.command == "plan" and args.data_aware:
        if errors:
            report["status"] = "BLOCKED_CONFIG"
        else:
            try:
                from .workflow import plan_data
                report["data_plan"] = plan_data(config)
                report["status"] = report["data_plan"]["status"]
            except Exception as exc:
                report["status"] = "BLOCKED_DATA_AUDIT"
                report["data_plan_error"] = f"{type(exc).__name__}: {exc}"
    if args.command == "run":
        valid_ids = {r.id for r in rows}
        requested_ids = set(args.experiments or [])
        unknown_ids = sorted(requested_ids - valid_ids)
        if unknown_ids:
            report["status"] = "BLOCKED_CONFIG"
            report["unknown_experiments"] = unknown_ids
            if args.json: print(json.dumps(report, indent=2))
            else: print(json.dumps(report, indent=2))
            return 2
        unknown_folds = sorted(set(args.folds or []) - {"F1", "F2", "F3", "F4"})
        if unknown_folds:
            report["status"] = "BLOCKED_CONFIG"
            report["unknown_folds"] = unknown_folds
            print(json.dumps(report, indent=2))
            return 2
        report["gcs"] = gcs_preflight(config)
        if errors or report["gcs"]["status"] != "OBJECTS_PRESENT":
            report["status"] = "BLOCKED_PREFLIGHT"
            report["training_started"] = False
        else:
            from .checkpoint import StopRequested
            try:
                from .workflow import run
                run_dir=args.output_dir or f"artifacts/stage1/{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
                report["run"] = run(config, run_dir, experiments=args.experiments,
                                    folds=args.folds, resume=args.resume)
                report["output_dir"] = str((ROOT/run_dir).resolve()) if not Path(run_dir).is_absolute() else str(Path(run_dir))
                report["status"] = report["run"]["status"]
                report["training_started"] = True
            except StopRequested:
                print("Time limit approaching. Stopped at a fit boundary.", file=sys.stderr)
                return 75
            except Exception as exc:
                report["status"] = "FAILED"
                report["training_started"] = False
                report["error"] = f"{type(exc).__name__}: {exc}"
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(json.dumps(report, indent=2))
    if args.command == "validate" and (errors or report["gcs"]["status"] != "OBJECTS_PRESENT"): return 2
    if args.command == "run" and report.get("status") != "COMPLETE": return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
