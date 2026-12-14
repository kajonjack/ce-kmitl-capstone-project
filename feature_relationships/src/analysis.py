from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

TARGETS = [f"target_pm25_t{i}" for i in range(1, 8)]
META = ["station_id", "site_id", "date", "station_name", "segment_id"]
AUDIT_RE = re.compile(r"(_missing_original|_imputed|_available)$|^(history_days_available|max_required_lag_available|xgboost_history_valid|tft_history_valid)$")
STATIC = {"lat", "long"}
CORR_MIN = 100
MI_MIN = 300


def load_manifest(path: Path, columns: Iterable[str]) -> tuple[list[str], dict]:
    """The generation manifest is authoritative; never infer model inputs from numeric columns."""
    if not path.is_file():
        raise FileNotFoundError(f"Feature manifest not found: {path}. Build the dataset first.")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    features = manifest.get("features")
    if not isinstance(features, list) or not features:
        raise ValueError("Manifest must contain a non-empty 'features' list")
    duplicates = sorted({x for x in features if features.count(x) > 1})
    missing = [x for x in features if x not in columns]
    if duplicates or missing:
        raise ValueError(f"Manifest feature mismatch; duplicates={duplicates}, missing={missing}")
    prohibited = [x for x in features if x in TARGETS or AUDIT_RE.search(x)]
    if prohibited:
        raise ValueError(f"Prohibited target/audit columns in model feature whitelist: {prohibited}")
    return features, manifest


def read_frame(uri: str) -> pd.DataFrame:
    if uri.startswith("gs://"):
        try:
            import gcsfs  # type: ignore
        except ImportError as exc:
            raise RuntimeError("Reading gs:// requires gcsfs and Google ADC credentials") from exc
        return pd.read_csv(uri, storage_options={"token": "google_default"}, low_memory=False)
    path = Path(uri)
    if path.suffix.lower() in {".parquet", ".pq"}:
        return pd.read_parquet(path)
    return pd.read_csv(path, low_memory=False)


def save_table(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".parquet":
        try:
            frame.to_parquet(path, index=False)
        except ImportError as exc:
            raise RuntimeError("Parquet output requires pyarrow or fastparquet; install feature_relationships/requirements.txt") from exc
    else:
        frame.to_csv(path, index=False)


def date_window(df: pd.DataFrame, start: str, end: str, allow_test_structure: bool = False) -> pd.DataFrame:
    dates = pd.to_datetime(df.date, errors="coerce")
    # No analytical function receives 2025; that year is reserved for schema-only checks.
    if not allow_test_structure and dates.dt.year.eq(2025).any():
        df = df.loc[dates.dt.year.ne(2025)].copy()
        dates = pd.to_datetime(df.date, errors="coerce")
    return df.loc[dates.between(pd.Timestamp(start), pd.Timestamp(end))].copy()


def _variable_group(name: str) -> str:
    n = name.lower()
    for family in ("pm25", "temperature", "humidity", "pressure", "wind_direction", "wind_speed", "rain", "hotspot", "co_", "aod", "lat", "long"):
        if family in n:
            return {"rain": "rainfall", "co_": "carbon_monoxide", "aod": "aerosol_optical_depth", "lat": "latitude", "long": "longitude"}.get(family, family)
    if any(x in n for x in ("year", "month", "day", "week", "quarter", "doy", "dow")):
        return "calendar"
    return "other"


def _feature_type(name: str) -> str:
    if name.endswith(("_sin", "_cos")):
        return "circular_or_cyclic"
    if any(x in name for x in ("event", "present", "_missing")):
        return "binary"
    if any(x in name for x in ("year", "month", "day", "week", "quarter", "days_7d")):
        return "discrete"
    if "_lag_" in name:
        return "lagged"
    if "_roll_" in name:
        return "rolling"
    if "_diff_" in name:
        return "difference"
    if "log1p" in name:
        return "transformed"
    return "raw_or_derived"


def _manifest_group(name: str) -> str:
    if name in {"pm25", "lat", "long", "temperature_avg", "temperature_min", "temperature_max", "humidity_avg", "humidity_min", "humidity_max", "pressure_avg", "pressure_min", "pressure_max", "wind_speed_avg", "wind_speed_max", "rainfall", "sunshine_duration", "wind_direction_10m_dominant", "hotspot_count_2km", "hotspot_count_20km", "co_mean_kgkg", "co_9h_max_kgkg", "aod550_mean"}:
        return "group_1_daily_base"
    if _variable_group(name) == "calendar" or name in {"wind_direction_10m_dominant_sin", "wind_direction_10m_dominant_cos"}:
        return "group_2_calendar_cyclic"
    if name in {"temperature_range", "humidity_range", "pressure_range"}:
        return "group_3_daily_range"
    if name.startswith("pm25_"):
        return "group_4_pm25_history"
    if any(name.startswith(f"{x}_") for x in ("temperature_avg", "humidity_avg", "pressure_avg", "wind_speed_avg")):
        return "group_5_weather_history"
    if any(x in name for x in ("rainfall", "rain_event", "rain_days")):
        return "group_6_rainfall"
    if "hotspot" in name:
        return "group_7_hotspot"
    if any(x in name for x in ("co_mean", "co_9h", "aod550")):
        return "group_8_cams"
    return "unclassified"


def _source_variable(name: str) -> str:
    if name.startswith("log1p_"):
        return name.removeprefix("log1p_")
    if name == "rain_event" or name == "rain_days_7d":
        return "rainfall"
    if name.startswith("hotspot_present_"):
        suffix = name.removeprefix("hotspot_present_").replace("_days_7d", "")
        return f"hotspot_count_{suffix}"
    if name.endswith(("_sin", "_cos")):
        if name.startswith("wind_direction"):
            return "wind_direction_10m_dominant"
        return "date"
    if name in {"temperature_range", "humidity_range", "pressure_range"}:
        return name.removesuffix("_range") + "_min|max"
    source = re.sub(r"_(?:lag_\d+|roll_(?:mean|sum|std|min|max)_\d+d|diff_\d+d)$", "", name)
    if source.endswith("_missing"):
        source = source.removesuffix("_missing")
    return source


def feature_registry(features: list[str]) -> pd.DataFrame:
    rows = []
    for name in features:
        fam = _variable_group(name)
        nums = [int(x) for x in re.findall(r"(?:lag_|diff_|roll_(?:mean|sum|std|min|max)_)(\d+)", name)]
        source = _source_variable(name)
        availability = "static_geography" if name in STATIC else ("known_future_calendar" if fam == "calendar" else "historical_observation_latency_unknown")
        unit = "dataset_source_units"
        if fam == "carbon_monoxide": unit = "kg/kg"
        elif fam == "aerosol_optical_depth": unit = "dimensionless"
        elif name in {"lat"}: unit = "degrees_north"
        elif name in {"long"}: unit = "degrees_east"
        elif fam == "pm25": unit = "µg/m³"
        elif fam == "temperature": unit = "°C"
        elif fam == "humidity": unit = "%"
        elif fam == "pressure": unit = "hPa"
        elif fam == "wind_speed": unit = "m/s"
        elif fam == "wind_direction": unit = "degrees_or_sin_cos"
        elif fam == "rainfall": unit = "mm"
        elif fam == "hotspot": unit = "count"
        elif fam == "calendar": unit = "calendar_unit_or_unitless"
        rows.append({
            "feature_name": name, "manifest_group": _manifest_group(name), "physical_variable_family": fam,
            "feature_type": _feature_type(name), "source_variable": source,
            "transformation": _feature_type(name), "lag_days": nums[0] if "_lag_" in name and nums else None,
            "rolling_window_days": nums[0] if "_roll_" in name and nums else None,
            "units": unit,
            "static_or_dynamic": "static" if name in STATIC else "dynamic",
            "continuous_or_discrete": "discrete" if _feature_type(name) in {"binary", "discrete"} else "continuous",
            "circular_representation": "sin_cos_pair" if "wind_direction" in name else ("cyclic" if name.endswith(("_sin", "_cos")) else None),
            "missingness_indicator": name.endswith("_missing"), "operational_availability": availability,
            "feature_lineage": source, "supported_model_architectures": "tree;sequence;TFT;TSFM;GNN (subject to input contract)"
        })
    return pd.DataFrame(rows)


def _numeric(df: pd.DataFrame, names: list[str]) -> pd.DataFrame:
    return df[names].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)


def _corr(x: pd.Series, y: pd.Series, method: str, minimum: int) -> tuple[float | None, int, str]:
    pair = pd.concat([x, y], axis=1).dropna()
    n = len(pair)
    if n < minimum:
        return None, n, "insufficient_samples"
    if pair.iloc[:, 0].nunique() < 2 or pair.iloc[:, 1].nunique() < 2:
        return None, n, "constant"
    value = pair.iloc[:, 0].corr(pair.iloc[:, 1], method=method)
    return (float(value) if pd.notna(value) else None), n, "ok" if pd.notna(value) else "undefined"


def _mutual_information(x: pd.Series, y: pd.Series, seed: int, minimum: int = MI_MIN, max_samples: int = 5000) -> tuple[float | None, int, int, str]:
    from sklearn.feature_selection import mutual_info_regression
    pair = pd.concat([x, y], axis=1).dropna()
    n = len(pair)
    if n < minimum:
        return None, n, n, "insufficient_samples"
    if pair.iloc[:, 0].nunique() < 2 or pair.iloc[:, 1].nunique() < 2:
        return None, n, n, "constant"
    if n > max_samples:
        pair = pair.sample(n=max_samples, random_state=seed)
    xval = pair.iloc[:, 0].to_numpy().reshape(-1, 1)
    yval = pair.iloc[:, 1].to_numpy()
    discrete = pair.iloc[:, 0].nunique() <= 2
    mi = mutual_info_regression(xval, yval, discrete_features=[discrete], random_state=seed)[0]
    return float(mi), n, len(pair), "deterministic_subsample" if n > max_samples else "ok"


def _center_by_station(values: pd.DataFrame, station_id: pd.Series, names: list[str]) -> pd.DataFrame:
    result = values[names].copy()
    return result - result.groupby(station_id).transform("mean")


def _plot_matrix(matrix: pd.DataFrame, path: Path, title: str, figsize=(18, 12)) -> None:
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=figsize)
    im = ax.imshow(matrix.to_numpy(), aspect="auto", interpolation="nearest", cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_title(title)
    ax.set_xlabel("Forecast horizon")
    ax.set_ylabel("Feature")
    ax.set_xticks(range(len(matrix.columns)), matrix.columns, rotation=0)
    ax.set_yticks(range(len(matrix.index)), matrix.index, fontsize=5)
    fig.colorbar(im, ax=ax, label="Correlation")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300)
    fig.savefig(path.with_suffix(".svg"))
    plt.close(fig)


def _plot_eda(df: pd.DataFrame, features: list[str], out: Path) -> None:
    import matplotlib.pyplot as plt
    out.mkdir(parents=True, exist_ok=True)
    counts = df.groupby("station_id").size().sort_values()
    fig, ax = plt.subplots(figsize=(14, 5)); counts.plot.bar(ax=ax, width=1)
    ax.set(title="Station observation coverage (2017–2024)", xlabel="Station", ylabel="Observed station-days")
    fig.tight_layout(); fig.savefig(out / "station_observation_counts.png", dpi=300); plt.close(fig)
    years = pd.to_datetime(df.date).dt.year
    monthly = df.assign(year=years, month=pd.to_datetime(df.date).dt.month).groupby(["year", "month"]).size().unstack(0)
    fig, ax = plt.subplots(figsize=(10, 6)); im = ax.imshow(monthly.fillna(0), aspect="auto", cmap="viridis")
    ax.set(title="Station-date coverage by month and year", xlabel="Year", ylabel="Month")
    ax.set_xticks(range(len(monthly.columns)), monthly.columns); ax.set_yticks(range(12), range(1, 13)); fig.colorbar(im, ax=ax, label="Rows")
    fig.tight_layout(); fig.savefig(out / "coverage_month_year.png", dpi=300); plt.close(fig)
    if len(features):
        missing = df[features].isna().mean().sort_values(ascending=False)
        fig, ax = plt.subplots(figsize=(18, 5)); missing.plot.bar(ax=ax, width=1)
        ax.set(title="Feature missingness rate (2017–2024)", xlabel="Manifest feature", ylabel="Missing fraction"); ax.tick_params(axis="x", labelsize=5)
        fig.tight_layout(); fig.savefig(out / "feature_missingness.png", dpi=300); plt.close(fig)


def phase1(df: pd.DataFrame, features: list[str], out: Path) -> None:
    (out / "figures").mkdir(parents=True, exist_ok=True)
    d = date_window(df, "2017-01-01", "2024-12-31")
    d["date"] = pd.to_datetime(d.date)
    group = d.groupby("station_id", sort=False)
    timeline = group.agg(first_observation=("date", "min"), last_observation=("date", "max"), observations=("date", "size"), sites=("site_id", "nunique"), segments=("segment_id", "nunique")).reset_index()
    timeline["span_days_proxy"] = (timeline.last_observation - timeline.first_observation).dt.days + 1
    timeline["coverage_ratio_proxy"] = timeline.observations / timeline.span_days_proxy
    timeline["coverage_interpretation"] = "first-to-last span proxy; operational status metadata unavailable"
    save_table(timeline, out / "station_timeline.csv")
    coverage = timeline.copy()
    coverage["missing_dates_within_span_proxy"] = coverage.span_days_proxy - coverage.observations
    save_table(coverage, out / "station_coverage.parquet")
    segment = d.groupby(["station_id", "segment_id"], dropna=False).agg(first_observation=("date", "min"), last_observation=("date", "max"), observed_days=("date", "size")).reset_index()
    segment["span_days"] = (segment.last_observation - segment.first_observation).dt.days + 1
    segment["missing_calendar_days_within_segment"] = segment.span_days - segment.observed_days
    save_table(segment, out / "segment_lengths.csv")
    counts = d.groupby(d.date).size().rename("station_observations").reset_index()
    save_table(counts, out / "daily_coverage.csv")
    cal = pd.date_range(d.date.min(), d.date.max(), freq="D")
    station_calendar = pd.MultiIndex.from_product([sorted(d.station_id.dropna().unique()), cal], names=["station_id", "date"])
    observed = pd.MultiIndex.from_frame(d[["station_id", "date"]].drop_duplicates())
    heat = pd.Series(station_calendar.isin(observed).astype("uint8"), index=station_calendar).unstack("date")
    heat.index.name = "station_id"
    save_table(heat.reset_index(), out / "station_date_coverage.parquet")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(18, 8)); image = ax.imshow(heat.to_numpy(), aspect="auto", interpolation="nearest", cmap="Greys")
    ax.set(title="Station-date coverage heatmap (2017–2024)", xlabel="Calendar date", ylabel="Station")
    ax.set_yticks(range(len(heat.index)), heat.index, fontsize=5); fig.colorbar(image, ax=ax, label="Observed (1) / missing (0)")
    fig.tight_layout(); fig.savefig(out / "figures" / "station_date_heatmap.png", dpi=300); plt.close(fig)

    present = _numeric(d, features)
    miss = present.isna().astype("uint8")
    summary = pd.DataFrame({"feature": features, "n_rows": len(d), "missing_count": miss.sum().values, "missing_rate": miss.mean().values, "observed_count": present.count().values})
    save_table(summary, out / "missingness_summary.parquet")
    co = miss.T.dot(miss).astype("int64"); co.index.name = "feature"
    co.reset_index().to_parquet(out / "missingness_cooccurrence.parquet", index=False)
    for key, cols in [("station_id", ["station_id"]), ("year", [pd.to_datetime(d.date).dt.year.rename("year")]), ("month", [pd.to_datetime(d.date).dt.month.rename("month")])]:
        z = d.assign(**{key: cols[0]}) if key != "station_id" else d
        m = _numeric(z, features).isna().groupby(z[key]).mean().stack().rename("missing_rate").reset_index()
        m.columns = [key, "feature", "missing_rate"]
        save_table(m, out / f"missingness_by_{key}.csv")
    # Missing-run lengths are calculated per observed row, bounded by station and segment.
    runs = []
    ordered = d.sort_values(["station_id", "segment_id", "date"])
    for feat in features:
        state = ordered[feat].isna()
        keys = [ordered.station_id, ordered.segment_id, state.ne(state.shift()).cumsum()]
        tmp = ordered.assign(_missing=state).groupby(keys, dropna=False).agg(start=("date", "min"), end=("date", "max"), days=("date", "size"), missing=("_missing", "first"))
        for row in tmp[tmp.missing].itertuples():
            runs.append({"feature": feat, "start": row.start, "end": row.end, "observed_rows_in_run": row.days})
    save_table(pd.DataFrame(runs, columns=["feature", "start", "end", "observed_rows_in_run"]), out / "missing_runs.csv")

    nums = [c for c in features if c in d and pd.api.types.is_numeric_dtype(d[c])]
    vals = _numeric(d, nums)
    desc = vals.describe(percentiles=[.01, .05, .25, .5, .75, .95, .99]).T
    desc["skewness"] = vals.skew(); desc["zero_ratio"] = vals.eq(0).sum() / vals.notna().sum(); desc["unique_count"] = vals.nunique(dropna=True)
    desc["iqr"] = desc["75%"] - desc["25%"]
    desc.index.name = "feature"; save_table(desc.reset_index(), out / "feature_distribution.csv")
    target_rows = []
    for h, target in enumerate(TARGETS, 1):
        if target not in d: continue
        eligible = d.date.le(pd.Timestamp("2024-12-31") - pd.Timedelta(days=h))
        mask = d.get(f"{target}_available", d[target].notna()).fillna(False).astype(bool) & eligible
        target_rows.append({"target": target, "horizon": h, "available_count": int(mask.sum()), "availability_rate": float(mask.sum() / max(1, eligible.sum())), "stations": int(d.loc[mask, "station_id"].nunique())})
    save_table(pd.DataFrame(target_rows), out / "target_availability.csv")
    station_availability = []
    for h, target in enumerate(TARGETS, 1):
        if target not in d: continue
        eligible = d.date.le(pd.Timestamp("2024-12-31") - pd.Timedelta(days=h))
        subset = d.loc[eligible]
        mask = d.get(f"{target}_available", d[target].notna()).fillna(False).loc[eligible].astype(bool)
        by = subset.assign(_available=mask).groupby("station_id")._available.agg(available_count="sum", availability_rate="mean").reset_index()
        by["horizon"] = h; station_availability.append(by)
    save_table(pd.concat(station_availability, ignore_index=True) if station_availability else pd.DataFrame(), out / "target_availability_by_station.csv")
    miss_assoc = []
    for feat in features:
        indicator = d[feat].isna().astype(float)
        for h, target in enumerate(TARGETS, 1):
            if target not in d: continue
            eligible = d.date.le(pd.Timestamp("2024-12-31") - pd.Timedelta(days=h))
            val, n, status = _corr(indicator.loc[eligible], pd.to_numeric(d.loc[eligible, target], errors="coerce"), "spearman", CORR_MIN)
            miss_assoc.append({"feature": feat, "target": target, "horizon": h, "method": "missingness_vs_future_target_spearman", "score": val, "n_samples": n, "status": status})
    save_table(pd.DataFrame(miss_assoc), out / "missingness_target_association.csv")
    imputed = [x for x in d.columns if x.endswith("_imputed")]
    original = [x for x in d.columns if x.endswith("_missing_original")]
    imp_rows = [{"source": x.removesuffix("_imputed"), "imputed_count": int(d[x].fillna(False).astype(bool).sum()), "original_missing_count": int(d.get(x.removesuffix("_imputed") + "_missing_original", pd.Series(False, index=d.index)).fillna(False).astype(bool).sum())} for x in imputed]
    if not imp_rows:
        imp_rows = [{"source": x.removesuffix("_missing_original"), "imputed_count": None, "original_missing_count": int(d[x].fillna(False).astype(bool).sum())} for x in original]
    save_table(pd.DataFrame(imp_rows), out / "imputation_summary.csv")
    _plot_eda(d, features, out / "figures")


def phase2(df: pd.DataFrame, features: list[str], out: Path, seed: int = 42, corr_min: int = CORR_MIN, mi_min: int = MI_MIN, include_stationwise: bool = True, include_residual: bool = True) -> None:
    d = date_window(df, "2017-01-01", "2023-12-31")
    x = _numeric(d, features)
    y = _numeric(d, [t for t in TARGETS if t in d])
    if not len(x): raise ValueError("No development-period observations for Phase 2")
    rows, station_rows, within_rows, between_rows, residual_rows = [], [], [], [], []
    methods = ("pearson", "spearman")
    for target in y:
        for feat in features:
            # Pairwise validity, no complete-case deletion across the feature set.
            for method in methods:
                val, n, status = _corr(x[feat], y[target], method, corr_min)
                rows.append({"feature": feat, "feature_group": _variable_group(feat), "method": method, "scope": "pooled", "station_id": None, "horizon": int(target[-1]), "lag_days": None, "score": val, "n_samples": n, "n_stations": int(d.loc[x[feat].notna() & y[target].notna(), "station_id"].nunique()), "coverage": n / len(d), "period_start": "2017-01-01", "period_end": "2023-12-31", "status": status})
            val, n, n_eff, status = _mutual_information(x[feat], y[target], seed, mi_min)
            rows.append({"feature": feat, "feature_group": _variable_group(feat), "method": "mutual_information", "scope": "pooled", "station_id": None, "horizon": int(target[-1]), "lag_days": None, "score": val, "n_samples": n, "effective_samples": n_eff, "estimator_parameters": f"k=3; deterministic random subsample max 5000; seed={seed}", "n_stations": int(d.loc[x[feat].notna() & y[target].notna(), "station_id"].nunique()), "coverage": n / len(d), "period_start": "2017-01-01", "period_end": "2023-12-31", "status": status})
            # Residual correlation: station fixed effects and current PM2.5 baseline removed.
            basecols = [c for c in ("pm25", "pm25_lag_1", "month_sin", "month_cos") if c in x]
            paircols = list(dict.fromkeys([feat, *basecols]))
            pair = pd.concat([x[paircols], y[target], d.station_id.rename("_station")], axis=1).dropna()
            if include_residual and len(pair) >= corr_min:
                design = pd.get_dummies(pair[basecols + ["_station"]], columns=["_station"], drop_first=True, dtype=float)
                design.insert(0, "_intercept", 1.)
                a = pair[feat].to_numpy(dtype=float); b = pair[target].to_numpy(dtype=float); z = design.to_numpy(dtype=float)
                ra = a - z @ np.linalg.lstsq(z, a, rcond=None)[0]; rb = b - z @ np.linalg.lstsq(z, b, rcond=None)[0]
                rv = np.corrcoef(ra, rb)[0, 1] if np.std(ra) and np.std(rb) else np.nan
                residual_rows.append({"feature": feat, "target": target, "horizon": int(target[-1]), "method": "residual_pearson", "scope": "in_sample_nuisance_residuals", "score": float(rv) if np.isfinite(rv) else None, "n_samples": len(pair), "controls": ";".join(basecols) + ";station_fixed_effects", "status": "exploratory_not_oof" if np.isfinite(rv) else "undefined"})

            for sid, idx in (d.groupby("station_id").groups.items() if include_stationwise else []):
                for method in methods:
                    val, n, status = _corr(x.loc[idx, feat], y.loc[idx, target], method, corr_min)
                    station_rows.append({"feature": feat, "target": target, "horizon": int(target[-1]), "method": method, "station_id": sid, "score": val, "n_samples": n, "coverage": n / max(1, len(idx)), "status": status})
                val, n, n_eff, status = _mutual_information(x.loc[idx, feat], y.loc[idx, target], seed, mi_min)
                station_rows.append({"feature": feat, "target": target, "horizon": int(target[-1]), "method": "mutual_information", "station_id": sid, "score": val, "n_samples": n, "effective_samples": n_eff, "coverage": n / max(1, len(idx)), "status": status})
            # Circular wind angle: use sine and cosine jointly in MI via joint two-column input.
            if feat in {"wind_direction_10m_dominant_sin", "wind_direction_10m_dominant_cos"}:
                continue
    pooled = pd.DataFrame(rows)
    save_table(pooled, out / "feature_target_relationship.parquet")
    s = pd.DataFrame(station_rows, columns=["feature", "target", "horizon", "method", "station_id", "score", "n_samples", "effective_samples", "coverage", "status"]); save_table(s, out / "station_feature_relationship.parquet")
    if len(s):
        numeric_s = s.dropna(subset=["score"])
        within = numeric_s.groupby(["feature", "target", "horizon", "method"]).score.agg(median_signed="median", median_absolute=lambda z: z.abs().median(), q25=lambda z: z.quantile(.25), q75=lambda z: z.quantile(.75), n_eligible_stations="count").reset_index()
        within["sign_consistency"] = numeric_s.groupby(["feature", "target", "horizon", "method"]).score.apply(lambda z: max((z > 0).mean(), (z < 0).mean())).to_numpy()
        save_table(within, out / "within_station_relationship.parquet")
    else: save_table(pd.DataFrame(columns=["feature", "target", "horizon", "method", "station_id", "score", "n_samples", "coverage", "status"]), out / "within_station_relationship.parquet")
    # Between-station analysis uses station-level feature/target means; static latitude/longitude remain uncentered.
    station_mean = pd.concat([x, y, d[["station_id"]]], axis=1).groupby("station_id").mean(numeric_only=True)
    br = []
    for feat in features:
        for target in y:
            val, n, status = _corr(station_mean[feat], station_mean[target], "pearson", 3)
            br.append({"feature": feat, "target": target, "horizon": int(target[-1]), "score": val, "n_stations": n, "status": status, "interpretation": "between-station association of station means; not within-station effect"})
    save_table(pd.DataFrame(br), out / "between_station_relationship.parquet")
    save_table(pd.DataFrame(residual_rows), out / "residual_relationship.parquet")
    # Quantile-binned response summaries expose non-linear and threshold-shaped patterns.
    binned = []
    for feat in features:
        vals = x[feat]
        if vals.nunique(dropna=True) < 2: continue
        try:
            bins = pd.qcut(vals, q=min(10, vals.nunique()), duplicates="drop")
        except ValueError:
            continue
        for target in y:
            tmp = pd.DataFrame({"bin": bins, "target": y[target]}).dropna()
            if tmp.empty: continue
            agg = tmp.groupby("bin", observed=True).target.agg(n="count", mean="mean", median="median", q25=lambda z: z.quantile(.25), q75=lambda z: z.quantile(.75)).reset_index()
            for row in agg.itertuples(index=False):
                binned.append({"feature": feat, "target": target, "horizon": int(target[-1]), "bin": str(row.bin), "n_samples": row.n, "target_mean": row.mean, "target_median": row.median, "target_q25": row.q25, "target_q75": row.q75})
    save_table(pd.DataFrame(binned), out / "binned_feature_response.csv")
    # Wind direction is circular: include a joint sine/cosine dependency score.
    wind_pair = ["wind_direction_10m_dominant_sin", "wind_direction_10m_dominant_cos"]
    if all(c in x for c in wind_pair):
        circ = []
        for target in y:
            pair = pd.concat([x[wind_pair], y[target]], axis=1).dropna()
            if len(pair) < mi_min or pair[wind_pair].nunique().min() < 2:
                score, status = None, "insufficient_samples_or_constant"
            else:
                rs = [pair[c].corr(pair[target]) for c in wind_pair]
                score = float(math.sqrt(sum(float(r) ** 2 for r in rs))) if all(pd.notna(r) for r in rs) else None
                status = "ok"
            circ.append({"feature": "wind_direction_10m_dominant_sin+cos", "target": target, "horizon": int(target[-1]), "method": "circular_linear_harmonic_association", "score": score, "n_samples": len(pair), "status": status, "interpretation": "unsigned association from sine/cosine harmonic components; not a general dependency measure"})
        save_table(pd.DataFrame(circ), out / "circular_wind_relationship.csv")
    rank = pooled[pooled.method.isin(methods + ("mutual_information",))].copy()
    rank["rank"] = rank.groupby(["method", "horizon"]).score.rank(method="min", ascending=False)
    save_table(rank.sort_values(["method", "horizon", "rank"], na_position="last"), out / "feature_horizon_rankings.csv")
    for method in ("pearson", "spearman", "mutual_information"):
        pivot = pooled[pooled.method.eq(method)].pivot(index="feature", columns="horizon", values="score").reindex(features)
        _plot_matrix(pivot, out / "figures" / f"{method}_feature_horizon_heatmap.png", f"{method.title()} feature–target relationships, 2017–2023")
    # Station-wise distributions for inspectable relationship heterogeneity.
    import matplotlib.pyplot as plt
    if len(s):
        for method in methods:
            plotdata = s[s.method.eq(method)].dropna(subset=["score"])
            if plotdata.empty: continue
            fig, ax = plt.subplots(figsize=(18, 6))
            vals = [plotdata.loc[plotdata.feature.eq(f), "score"].to_numpy() for f in features]
            ax.boxplot(vals, showfliers=False); ax.axhline(0, color="black", lw=.5)
            ax.set(title=f"Station-wise {method} by feature (all horizons pooled; 2017–2023)", xlabel="Manifest feature", ylabel=f"{method.title()} correlation")
            ax.set_xticks(range(1, len(features)+1), features, rotation=90, fontsize=5)
            fig.tight_layout(); fig.savefig(out / "figures" / f"stationwise_{method}_boxplots.png", dpi=300); plt.close(fig)


def _cluster_labels(corr: pd.DataFrame, threshold: float) -> np.ndarray:
    from scipy.cluster.hierarchy import fcluster, linkage
    dist = 1 - corr.abs().clip(0, 1)
    arr = dist.to_numpy(copy=True)
    np.fill_diagonal(arr, 0)
    condensed = arr[np.triu_indices_from(arr, k=1)]
    z = linkage(condensed, method="average")
    return fcluster(z, t=1-threshold, criterion="distance")


def phase3(df: pd.DataFrame, features: list[str], out: Path, thresholds=(.90, .95), min_periods=100) -> None:
    d = date_window(df, "2017-01-01", "2023-12-31")
    x = _numeric(d, features)
    out.mkdir(parents=True, exist_ok=True)
    pearson_path, spearman_path, counts_path = (out / "pearson_matrix.parquet", out / "spearman_matrix.parquet", out / "correlation_sample_counts.parquet")
    if pearson_path.exists() and spearman_path.exists() and counts_path.exists():
        def read_matrix(path):
            z = pd.read_parquet(path).set_index("feature")
            return z.reindex(index=features, columns=features)
        pearson, spearman, counts = read_matrix(pearson_path), read_matrix(spearman_path), read_matrix(counts_path)
    else:
        pearson = x.corr(method="pearson", min_periods=min_periods)
        spearman = x.corr(method="spearman", min_periods=min_periods)
        pearson.index.name = "feature"
        spearman.index.name = "feature"
        save_table(pearson.reset_index(), pearson_path)
        save_table(spearman.reset_index(), spearman_path)
        counts = x.notna().astype("int64").T.dot(x.notna().astype("int64"))
        counts.index.name = "feature"
        save_table(counts.reset_index(), counts_path)
    # Within-station correlation is mean-centered and pooled, leaving static features undefined.
    within_path = out / "within_station_spearman_matrix.parquet"
    if within_path.exists():
        wcor = pd.read_parquet(within_path).set_index("feature").reindex(index=features, columns=features)
    else:
        wx = _center_by_station(x, d.station_id, features)
        wcor = wx.corr(method="spearman", min_periods=min_periods)
        save_table(wcor.rename_axis("feature").reset_index(), within_path)
    clusters=[]; deps=[]
    for threshold in thresholds:
        labels = _cluster_labels(spearman.fillna(0), threshold)
        clusters.extend({"threshold": threshold, "feature": f, "cluster_id": int(labels[i]), "correlation_scope": "pooled_spearman"} for i, f in enumerate(features))
        for i, a in enumerate(features):
            for j in range(i+1, len(features)):
                b=features[j]; v=spearman.iloc[i,j]
                if pd.notna(v) and abs(v) >= threshold:
                    deps.append({"feature_a":a,"feature_b":b,"spearman":float(v),"abs_spearman":abs(float(v)),"threshold":threshold,"within_station_spearman":float(wcor.iloc[i,j]) if pd.notna(wcor.iloc[i,j]) else None,"n_pairwise":int(counts.iloc[i,j]),"status":"screening_candidate_not_automatic_removal"})
    save_table(pd.DataFrame(clusters), out / "redundancy_clusters.csv")
    # Deterministic and lineage-informed candidates are checks, not automatic deletion rules.
    known = [("year", "year_index", "calendar encoding"),
             ("temperature_min", "temperature_max", "range derivation"), ("temperature_min", "temperature_range", "range derivation"), ("temperature_max", "temperature_range", "range derivation"),
             ("humidity_min", "humidity_max", "range derivation"), ("humidity_min", "humidity_range", "range derivation"), ("humidity_max", "humidity_range", "range derivation"),
             ("pressure_min", "pressure_max", "range derivation"), ("pressure_min", "pressure_range", "range derivation"), ("pressure_max", "pressure_range", "range derivation"),
             ("pm25_roll_mean_3d", "pm25_roll_mean_7d", "overlapping rolling windows"), ("pm25_roll_mean_7d", "pm25_roll_mean_14d", "overlapping rolling windows"),
             ("rainfall", "log1p_rainfall", "monotonic transform"), ("rainfall", "rain_event", "event indicator"),
             ("hotspot_count_2km", "hotspot_present_2km", "event indicator"), ("hotspot_count_20km", "hotspot_present_20km", "event indicator"), ("hotspot_count_2km", "hotspot_count_20km", "nested spatial radii"),
             ("co_mean_kgkg", "co_9h_max_kgkg", "related atmospheric measurements"),
             ("month", "month_sin", "calendar and cyclic encoding"), ("month", "month_cos", "calendar and cyclic encoding"),
             ("day_of_week", "dow_sin", "calendar and cyclic encoding"), ("day_of_week", "dow_cos", "calendar and cyclic encoding"),
             ("day_of_year", "doy_sin", "calendar and cyclic encoding"), ("day_of_year", "doy_cos", "calendar and cyclic encoding"),
             ("wind_direction_10m_dominant", "wind_direction_10m_dominant_sin", "circular-angle encoding"), ("wind_direction_10m_dominant", "wind_direction_10m_dominant_cos", "circular-angle encoding"),
             ("wind_direction_10m_dominant_sin", "wind_direction_10m_dominant_cos", "atomic circular representation")]
    for a,b,note in known:
        if a in x and b in x:
            val,n,status=_corr(x[a],x[b],"pearson",min_periods)
            deps.append({"feature_a":a,"feature_b":b,"pearson":val,"n_pairwise":n,"threshold":None,"status":"lineage_candidate","relationship":note})
    save_table(pd.DataFrame(deps), out / "deterministic_dependencies.csv")
    rec=[]
    dep=pd.DataFrame(deps)
    if len(dep):
        for r in dep[dep.status.eq("screening_candidate_not_automatic_removal")].to_dict("records"):
            rec.append({**r,"recommendation":"retain both pending stability, availability, physical rationale, and predictive validation","decision":"no_automatic_drop"})
    save_table(pd.DataFrame(rec), out / "redundancy_recommendations.csv")
    _plot_matrix(spearman, out / "figures" / "feature_correlation_clustered_heatmap.png", "Spearman feature correlation (2017–2023)", figsize=(16, 14))
    import matplotlib.pyplot as plt
    from scipy.cluster.hierarchy import dendrogram, linkage
    dist=1-spearman.abs().fillna(0).clip(0,1)
    dist_arr=dist.to_numpy(copy=True); np.fill_diagonal(dist_arr,0)
    condensed=dist_arr[np.triu_indices_from(dist_arr,k=1)]; z=linkage(condensed,method="average")
    fig,ax=plt.subplots(figsize=(18,8)); dendrogram(z,labels=features,leaf_rotation=90,leaf_font_size=5,ax=ax)
    ax.set(title="Average-linkage feature redundancy dendrogram; distance = 1 − |Spearman|",ylabel="Correlation dissimilarity")
    fig.tight_layout(); fig.savefig(out / "figures" / "feature_redundancy_dendrogram.png",dpi=300); plt.close(fig)
