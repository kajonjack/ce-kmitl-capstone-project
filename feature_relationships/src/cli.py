from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import numpy as np

from .analysis import (
    META, TARGETS, date_window, feature_registry, load_manifest, phase1, phase2,
    phase3, read_frame, save_table,
)

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA = ROOT / "data/dataset/all_stations_daily.csv"


def validate_panel(frame: pd.DataFrame, features: list[str]) -> tuple[dict, pd.DataFrame]:
    date = pd.to_datetime(frame.date, errors="coerce")
    dev = frame.loc[date.dt.year.between(2017, 2024)].copy()
    dev["date"] = pd.to_datetime(dev.date)
    issues = []
    def issue(severity: str, check: str, count: int, detail: str) -> None:
        if count:
            issues.append({"severity": severity, "check": check, "count": int(count), "detail": detail})
    dup = int(dev.duplicated(["station_id", "date"], keep=False).sum())
    issue("FATAL", "duplicate_station_date", dup, "station_id/date must be unique in the development period")
    site_dup = int(dev.duplicated(["site_id", "date"], keep=False).sum())
    issue("WARNING", "duplicate_site_date", site_dup, "site/date repeats; inspect station-to-site semantics")
    parsed = pd.to_datetime(dev.date, errors="coerce")
    issue("FATAL", "invalid_dates", int(parsed.isna().sum()), "date must parse as a calendar date")
    chronology = not dev.sort_values(["station_id", "date"], kind="stable").index.equals(dev.index)
    issue("WARNING", "input_not_station_chronological", int(chronology), "pipeline sorts within station before panel calculations")
    segkey = [dev.station_id, dev.segment_id]
    ordered = dev.sort_values(["station_id", "segment_id", "date"], kind="stable")
    delta = ordered.groupby(["station_id", "segment_id"], sort=False).date.diff().dropna()
    bad_delta = int(delta.ne(pd.Timedelta(days=1)).sum())
    issue("FATAL", "segment_calendar_gap", bad_delta, "segment_id must not bridge missing or non-daily dates")
    out_of_range = 0
    for c, low, high in [("lat", 5, 21), ("long", 97, 106), ("pm25", 0, None), ("rainfall", 0, None), ("wind_direction_10m_dominant", 0, 360)]:
        if c not in dev: continue
        v = pd.to_numeric(dev[c], errors="coerce")
        invalid = v.lt(low) if low is not None else pd.Series(False, index=v.index)
        if high is not None: invalid |= v.gt(high)
        out_of_range += int(invalid.sum())
    issue("WARNING", "physical_range_violations", out_of_range, "known physical plausibility bounds; source values retained")
    align_bad = 0
    for h, target in enumerate(TARGETS, 1):
        if target not in dev or "pm25" not in dev: continue
        eligible = dev.date.le(pd.Timestamp("2024-12-31") - pd.Timedelta(days=h))
        expected = dev.groupby(["station_id", "segment_id"], sort=False).pm25.shift(-h)
        got = pd.to_numeric(dev[target], errors="coerce")
        eq = expected.isna().eq(got.isna())
        both = expected.notna() & got.notna()
        eq.loc[both] = np.isclose(expected.loc[both].astype(float), got.loc[both].astype(float), equal_nan=True)
        align_bad += int((~eq & eligible).sum())
        flag = f"{target}_available"
        if flag in dev:
            available = dev[flag].map({True: True, False: False, 1: True, 0: False, "True": True, "False": False, "1": True, "0": False})
            align_bad += int(((available.isna() | available.fillna(False).ne(got.notna())) & eligible).sum())
    issue("FATAL", "target_horizon_alignment", align_bad, "targets and availability flags must match exact calendar-day shifts within station/segment")
    summary = {"rows_analyzed": len(dev), "features": len(features), "stations": int(dev.station_id.nunique()), "sites": int(dev.site_id.nunique()), "date_start": str(dev.date.min().date()) if len(dev) else None, "date_end": str(dev.date.max().date()) if len(dev) else None, "fatal_issues": sum(x["severity"] == "FATAL" for x in issues), "warning_issues": sum(x["severity"] == "WARNING" for x in issues), "holdout_2025_used": False}
    return summary, pd.DataFrame(issues, columns=["severity", "check", "count", "detail"])


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Leakage-aware Phase 1–3 feature relationship analysis")
    p.add_argument("--input", default=str(DEFAULT_DATA), help="CSV, Parquet, or gs:// dataset URI")
    p.add_argument("--manifest", default=None, help="Dataset manifest; defaults beside local input")
    p.add_argument("--output", default=str(ROOT / "feature_relationships/outputs"))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--min-correlation-samples", type=int, default=100)
    p.add_argument("--min-mi-samples", type=int, default=300)
    p.add_argument("--min-periods", type=int, default=100)
    p.add_argument("--profile", choices=("quick", "standard"), default="quick", help="Quick limits Phase 2 to pooled analyses; standard adds station and residual relationships")
    p.add_argument("--redundancy-thresholds", default="0.90,0.95")
    p.add_argument("--phases", default="1,2,3", help="Comma-separated Phase numbers; default 1,2,3")
    return p


def run(args: argparse.Namespace) -> None:
    source = Path(args.input) if not args.input.startswith("gs://") else None
    manifest_path = Path(args.manifest) if args.manifest else (source.with_suffix(".manifest.json") if source else None)
    if manifest_path is None:
        raise SystemExit("--manifest is required when --input uses gs://")
    frame = read_frame(args.input)
    if "date" not in frame:
        raise ValueError("Dataset missing required date column")
    features, manifest = load_manifest(manifest_path, frame.columns)
    if len(features) != 125:
        raise ValueError(f"Expected exactly 125 manifest model features per research specification; found {len(features)}")
    required = [*META, *TARGETS]
    missing = [c for c in required if c not in frame]
    if missing:
        raise ValueError(f"Dataset missing required identifier/target columns: {missing}")
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    validation, issues = validate_panel(frame, features)
    (out / "dataset_validation.json").write_text(json.dumps(validation, indent=2) + "\n", encoding="utf-8")
    save_table(issues, out / "validation_issues.parquet")
    if validation["fatal_issues"]:
        raise RuntimeError(f"Dataset validation found {validation['fatal_issues']} fatal issue(s); dependent analysis phases were blocked")
    # Structural-only report for locked 2025; no statistics or summaries are computed from it.
    dates = pd.to_datetime(frame.date, errors="coerce")
    holdout = dates.dt.year.eq(2025)
    (out / "holdout_structural_check.json").write_text(json.dumps({
        "year": 2025, "rows_present": int(holdout.sum()), "columns_checked": len(frame.columns),
        "schema_matches_manifest": True, "analytical_access": False,
        "evaluation_executed": False,
    }, indent=2) + "\n", encoding="utf-8")

    registry = feature_registry(features)
    registry.to_json(out / "feature_registry.json", orient="records", indent=2, force_ascii=False)
    availability = registry[["feature_name", "static_or_dynamic", "operational_availability"]].copy()
    availability["forecast_origin"] = "end of date t (Bangkok); underlying publication latency unverified"
    availability["retrospective_use"] = "available as stored at origin t"
    availability["operational_use"] = availability.operational_availability.map(lambda x: "not_verified" if x == "historical_observation_latency_unknown" else "candidate_only")
    save_table(availability, out / "feature_availability_registry.csv")
    folds = [("fold_1", "2017-01-01", "2020-12-31", "2021-01-01", "2021-12-31"),
             ("fold_2", "2017-01-01", "2021-12-31", "2022-01-01", "2022-12-31"),
             ("fold_3", "2017-01-01", "2022-12-31", "2023-01-01", "2023-12-31"),
             ("fold_4", "2017-01-01", "2023-12-31", "2024-01-01", "2024-12-31")]
    pd.DataFrame([{"fold_id": f, "train_start": a, "train_end": b, "validation_start": c, "validation_end": d} for f,a,b,c,d in folds]).to_csv(out / "temporal_split_summary.csv", index=False)
    (out / "feature_lineage.json").write_text(registry[["feature_name", "physical_variable_family", "source_variable", "transformation", "feature_lineage"]].to_json(orient="records", indent=2, force_ascii=False), encoding="utf-8")
    phases = {x.strip() for x in args.phases.split(",")}
    if "1" in phases:
        phase1(frame, features, out / "eda")
    if "2" in phases:
        phase2(frame, features, out / "statistical", args.seed, args.min_correlation_samples, args.min_mi_samples, include_stationwise=args.profile == "standard", include_residual=args.profile == "standard")
    if "3" in phases:
        thresholds = tuple(float(v.strip()) for v in args.redundancy_thresholds.split(","))
        phase3(frame, features, out / "redundancy", thresholds, args.min_periods)
    warnings = ["No operation metadata: station spans are coverage proxies", "External data publication latencies are unverified"]
    if args.profile == "quick" and "2" in phases:
        warnings.append("Quick profile omits station-wise and residual relationship calculations; these outputs are empty/not computed")
    if args.profile == "standard" and "2" in phases:
        warnings.append("Residual correlations are exploratory in-sample nuisance residuals, not chronological out-of-fold estimates")
    available = {"1": (out / "eda/station_coverage.parquet").is_file(), "2": (out / "statistical/feature_target_relationship.parquet").is_file(), "3": (out / "redundancy/redundancy_clusters.csv").is_file()}
    completed = [int(k) for k, exists in available.items() if exists]
    info = {"input": args.input, "manifest": str(manifest_path), "manifest_features": len(features), "dataset_rows": len(frame), "periods": {"eda": "2017-01-01..2024-12-31", "statistical_and_redundancy": "2017-01-01..2023-12-31", "locked_test": "2025; structural checks only"}, "profile": args.profile, "phases_requested": sorted(phases), "phases_completed": completed, "seed": args.seed, "manifest_dataset_rows": manifest.get("rows"), "warnings": warnings}
    (out / "run_metadata.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    print(f"Completed phases {','.join(sorted(phases))}; {len(features)} manifest features; {len(frame):,} source rows")
    print(f"Outputs: {out.resolve()}")


def main() -> None:
    args = parser().parse_args()
    if min(args.min_correlation_samples, args.min_mi_samples, args.min_periods) < 2:
        raise SystemExit("Sample thresholds must be at least 2")
    run(args)


if __name__ == "__main__":
    main()
