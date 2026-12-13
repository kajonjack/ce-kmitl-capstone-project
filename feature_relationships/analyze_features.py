"""Create auditable feature-correlation outputs for the Air4Thai panel dataset."""

from __future__ import annotations

import argparse
from pathlib import Path
import re

import numpy as np
import pandas as pd

ID_COLUMNS = {"station_id", "site_id", "date", "station_name", "segment_id"}
VALIDITY_COLUMNS = {"history_days_available", "max_required_lag_available",
                    "xgboost_history_valid", "tft_history_valid"}
TARGET_RE = re.compile(r"^target_pm25_t[1-7](?:_available)?$")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/all_stations_daily.csv"))
    parser.add_argument("--output", type=Path, default=Path("reports"))
    parser.add_argument("--min-periods", type=int, default=100,
                        help="Minimum pairwise complete rows required per correlation")
    args = parser.parse_args()
    if args.min_periods < 2:
        parser.error("--min-periods must be at least 2")
    return args


def is_target_column(name: str) -> bool:
    return bool(TARGET_RE.fullmatch(name))


def main() -> None:
    args = parse_args()
    if not args.input.is_file():
        raise SystemExit(f"Input CSV not found: {args.input}")

    frame = pd.read_csv(args.input, low_memory=False)
    numeric = frame.select_dtypes(include=[np.number]).replace([np.inf, -np.inf], np.nan)
    targets = [name for name in numeric.columns
               if re.fullmatch(r"target_pm25_t[1-7]", name)]
    excluded = ID_COLUMNS | VALIDITY_COLUMNS
    features = [name for name in numeric.columns
                if name not in excluded and not is_target_column(name)]
    if not features:
        raise SystemExit("No numeric feature columns found after excluding IDs and targets")

    feature_frame = numeric[features]
    args.output.mkdir(parents=True, exist_ok=True)
    pair_rows: list[dict] = []
    association_rows: list[dict] = []

    for method in ("pearson", "spearman"):
        matrix = feature_frame.corr(method=method, min_periods=args.min_periods)
        matrix.to_csv(args.output / f"feature_correlations_{method}.csv", index=True)
        names = matrix.columns.to_list()
        values = matrix.to_numpy()
        for i, left in enumerate(names):
            for j in range(i + 1, len(names)):
                value = values[i, j]
                if np.isfinite(value):
                    pair_rows.append({"method": method, "feature_a": left,
                                      "feature_b": names[j], "correlation": value,
                                      "abs_correlation": abs(value)})

        for target in targets:
            pairwise = pd.concat([feature_frame, numeric[target].rename(target)], axis=1)
            target_corr = pairwise.corr(method=method, min_periods=args.min_periods)[target]
            complete_counts = feature_frame.notna().mul(numeric[target].notna(), axis=0).sum()
            for feature in features:
                value = target_corr.get(feature)
                if pd.notna(value):
                    association_rows.append({"method": method, "target": target,
                                             "feature": feature, "correlation": value,
                                             "abs_correlation": abs(value),
                                             "complete_rows": int(complete_counts[feature])})

    if pair_rows:
        pd.DataFrame(pair_rows).sort_values(
            ["method", "abs_correlation"], ascending=[True, False]
        ).to_csv(args.output / "top_feature_pairs.csv", index=False)
    if association_rows:
        pd.DataFrame(association_rows).sort_values(
            ["target", "method", "abs_correlation"], ascending=[True, True, False]
        ).to_csv(args.output / "feature_target_associations.csv", index=False)

    print(f"Analyzed {len(features)} numeric features across {len(frame):,} rows")
    print(f"Targets: {', '.join(targets) if targets else 'none found'}")
    print(f"Outputs: {args.output.resolve()}")


if __name__ == "__main__":
    main()
