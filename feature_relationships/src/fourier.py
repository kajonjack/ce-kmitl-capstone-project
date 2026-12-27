from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime, timezone
from urllib.parse import urlparse

import numpy as np
import pandas as pd

FOURIER_NAMES = (
    "fourier_annual_sin_2", "fourier_annual_cos_2",
    "fourier_annual_sin_3", "fourier_annual_cos_3",
    "fourier_annual_sin_4", "fourier_annual_cos_4",
    "fourier_weekly_sin_2", "fourier_weekly_cos_2",
    "fourier_weekly_sin_3", "fourier_weekly_cos_3",
)
SOURCE_VARIABLES = ("pm25", "wind_speed_avg", "rainfall", "hotspot_count_20km", "co_mean_kgkg", "aod550_mean")
WINDOWS = (28, 56)
METRICS = ("dominant_period", "total_power", "high_freq_power_ratio", "mid_freq_power_ratio", "low_freq_power_ratio", "spectral_entropy")
SPECTRAL_NAMES = tuple(f"{v}_fft_{w}d_{m}" for v in SOURCE_VARIABLES for w in WINDOWS for m in METRICS)
NEW_NAMES = FOURIER_NAMES + SPECTRAL_NAMES

class ValidationError(ValueError):
    """Raised when a proposed dataset fails preservation or publication checks."""


def _dates(frame: pd.DataFrame) -> pd.Series:
    if "date" not in frame:
        raise ValidationError("date column is required")
    return pd.to_datetime(frame["date"], errors="raise")


def make_fourier_features(frame: pd.DataFrame) -> pd.DataFrame:
    dates = _dates(frame)
    # Match first-order conventions: day-of-year is zero-based and normalized by
    # the actual length of that calendar year; weekly phase starts Monday at zero.
    year_days = dates.dt.is_leap_year.map({True: 366, False: 365}).astype(float)
    annual_phase = 2 * np.pi * (dates.dt.day_of_year.to_numpy() - 1) / year_days.to_numpy()
    weekly_phase = 2 * np.pi * dates.dt.day_of_week.to_numpy() / 7.0
    values = {}
    for harmonic in (2, 3, 4):
        values[f"fourier_annual_sin_{harmonic}"] = np.sin(harmonic * annual_phase)
        values[f"fourier_annual_cos_{harmonic}"] = np.cos(harmonic * annual_phase)
    for harmonic in (2, 3):
        values[f"fourier_weekly_sin_{harmonic}"] = np.sin(harmonic * weekly_phase)
        values[f"fourier_weekly_cos_{harmonic}"] = np.cos(harmonic * weekly_phase)
    return pd.DataFrame(values, index=frame.index).loc[:, list(FOURIER_NAMES)]


def _groups(frame: pd.DataFrame):
    cols = [c for c in ("station_id", "site_id", "segment_id") if c in frame]
    return frame.groupby(cols, sort=False, dropna=False).indices.values() if cols else [np.arange(len(frame))]


def _metrics(x: np.ndarray):
    if len(x) == 0 or not np.isfinite(x).all():
        return (np.nan,) * 6
    centered = x - x.mean()
    if np.all(centered == 0):
        return (np.nan, 0.0, np.nan, np.nan, np.nan, np.nan)
    window = np.hanning(len(x))
    # scipy periodogram's density normalization: PSD × frequency-bin width gives
    # integrated power, with the DC component excluded.
    from scipy.signal import periodogram
    freq, psd = periodogram(centered, fs=1.0, window=window, detrend=False, scaling="density", return_onesided=True)
    if len(freq) > 1:
        df = freq[1] - freq[0]
        power = psd[1:] * df
        f = freq[1:]
    else:
        return (np.nan,) * 6
    total = float(power.sum())
    if not np.isfinite(total) or total <= 0:
        return (np.nan, 0.0, np.nan, np.nan, np.nan, np.nan)
    periods = 1.0 / f
    dominant = float(periods[int(np.argmax(power))])
    high = (periods >= 2) & (periods < 7)
    medium = (periods >= 7) & (periods < 14)
    low = periods >= 14
    p = power / total
    positive = p > 0
    entropy = float(-(p[positive] * np.log(p[positive])).sum() / np.log(len(p))) if len(p) > 1 else np.nan
    return dominant, total, float(power[high].sum() / total), float(power[medium].sum() / total), float(power[low].sum() / total), entropy


def make_spectral_features(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    missing = [c for c in SOURCE_VARIABLES if c not in frame]
    if missing:
        raise ValidationError(f"missing spectral source columns: {missing}")
    dates = _dates(frame).dt.normalize()
    result = pd.DataFrame(np.nan, index=frame.index, columns=SPECTRAL_NAMES, dtype=float)
    coverage = []
    numeric = {c: pd.to_numeric(frame[c], errors="coerce").to_numpy(dtype=float, na_value=np.nan) for c in SOURCE_VARIABLES}
    for indices in _groups(frame):
        pos = np.asarray(indices, dtype=int)
        order = np.argsort(dates.iloc[pos].to_numpy(), kind="stable")
        pos = pos[order]
        group_dates = dates.iloc[pos].to_numpy(dtype="datetime64[ns]")
        for end in range(len(pos)):
            for window_size in WINDOWS:
                if end + 1 < window_size:
                    continue
                start = end + 1 - window_size
                expected = np.arange(group_dates[start], group_dates[end] + np.timedelta64(1, "D"), np.timedelta64(1, "D"))
                if len(expected) != window_size or not np.array_equal(group_dates[start:end + 1], expected):
                    continue
                for variable in SOURCE_VARIABLES:
                    x = numeric[variable][pos[start:end + 1]]
                    vals = _metrics(x)
                    for metric, value in zip(METRICS, vals):
                        result.iat[frame.index.get_loc(frame.index[pos[end]]), result.columns.get_loc(f"{variable}_fft_{window_size}d_{metric}")] = value
    # Coverage is one row per generated feature, with non-null and fraction counts.
    for name in SPECTRAL_NAMES:
        valid = int(result[name].notna().sum())
        coverage.append({"feature": name, "valid_rows": valid, "coverage_fraction": valid / len(frame) if len(frame) else 0.0})
    result.index = frame.index
    return result, pd.DataFrame(coverage)


def validate_preservation(original: pd.DataFrame, extended: pd.DataFrame) -> dict:
    original_cols = list(original.columns)
    if list(extended.columns[:len(original_cols)]) != original_cols:
        raise ValidationError("original column order or names changed")
    if len(original) != len(extended):
        raise ValidationError("row count changed")
    left = original.reset_index(drop=True)
    right = extended.loc[:, original_cols].reset_index(drop=True)
    if not left.equals(right):
        raise ValidationError("original values or row order changed")
    added = list(extended.columns[len(original_cols):])
    if len(extended.columns) != len(set(extended.columns)):
        raise ValidationError("duplicate feature names")
    if added != list(NEW_NAMES):
        raise ValidationError(f"expected exactly 82 appended features, got {len(added)}")
    return {"original_rows_changed": 0, "original_values_changed": 0, "original_columns_removed": 0,
            "original_columns_renamed": 0, "original_row_order_changed": False,
            "original_column_order_changed": False, "new_features_added": len(added)}


def validate_source_destination(source_uri: str, destination_uri: str, allow_source_prefix_write: bool = False):
    src, dst = source_uri.rstrip("/"), destination_uri.rstrip("/")
    if src == dst:
        raise ValueError("source and destination must differ")
    if src.startswith("gs://") and dst.startswith(src + "/"):
        raise ValueError("destination cannot be inside the source object path")
    if src.startswith("gs://"):
        source_bucket, _, source_key = src[5:].partition("/")
        dest_bucket, _, dest_key = dst[5:].partition("/") if dst.startswith("gs://") else ("", "", "")
        source_prefix = source_key.split("/", 1)[0]
        dest_prefix = dest_key.split("/", 1)[0]
        if source_bucket == dest_bucket and source_prefix == "air4thai-v1" and dest_prefix == source_prefix and not allow_source_prefix_write:
            raise ValueError("writes under the immutable air4thai-v1 source prefix are prohibited")
    return True


def artifact_uris(dataset_uri: str) -> dict:
    if not dataset_uri.startswith("gs://"):
        raise ValueError("dataset URI must use gs://")
    bucket, _, key = dataset_uri[5:].partition("/")
    parent = key.rsplit("/", 1)[0] if "/" in key else ""
    root = f"gs://{bucket}/{parent}" if parent else f"gs://{bucket}"
    version_root = parent.rsplit("/", 1)[0] if parent.endswith("/dataset") else parent
    artifacts = f"gs://{bucket}/{version_root}" if version_root else f"gs://{bucket}"
    return {"dataset": dataset_uri, "manifest": f"{root}/manifest_v2.json",
            "calendar": f"{artifacts}/features/fourier_calendar_v2.parquet",
            "spectral": f"{artifacts}/features/rolling_spectral_v2.parquet",
            "registry": f"{artifacts}/features/feature_registry_v2.json",
            "validation": f"{artifacts}/validation/dataset_validation_v2.json",
            "preservation": f"{artifacts}/validation/original_data_preservation_v2.json",
            "leakage": f"{artifacts}/validation/leakage_validation_v2.json",
            "coverage": f"{artifacts}/validation/spectral_feature_coverage_v2.csv",
            "success": f"{artifacts}/_SUCCESS_v2"}


def sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def make_manifest(original_manifest: dict, source_uri: str, source_generation, source_fingerprint: str,
                  destination_uri: str, destination_generation, destination_fingerprint: str,
                  configuration_hash: str) -> dict:
    manifest = json.loads(json.dumps(original_manifest))
    original_features = list(original_manifest.get("features", []))
    manifest.update({"dataset_version": "air4thai-v2-fourier", "parent_dataset_version": "air4thai-v1",
        "source_dataset_uri": source_uri, "source_dataset_generation": source_generation,
        "source_dataset_fingerprint": source_fingerprint, "destination_dataset_uri": destination_uri,
        "destination_dataset_generation": destination_generation, "destination_dataset_fingerprint": destination_fingerprint,
        "original_feature_count": len(original_features), "added_feature_count": len(NEW_NAMES),
        "model_feature_count": len(original_features) + len(NEW_NAMES), "features": original_features + list(NEW_NAMES),
        "original_feature_subset": original_features, "configuration_hash": configuration_hash,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "feature_groups": {"fourier_calendar": list(FOURIER_NAMES), "rolling_spectral": list(SPECTRAL_NAMES)},
        "feature_lineage": {name: {"sources": ["date"] if name in FOURIER_NAMES else [name.split("_fft_")[0]],
            "causal": True} for name in NEW_NAMES}})
    return manifest


def destination_matches_intent(csv_payload: bytes, manifest: dict, source_fingerprint: str,
                               configuration_hash: str, destination_fingerprint: str, features: list[str]) -> bool:
    return (sha256(csv_payload) == destination_fingerprint and
            manifest.get("source_dataset_fingerprint") == source_fingerprint and
            manifest.get("configuration_hash") == configuration_hash and
            manifest.get("destination_dataset_fingerprint") == destination_fingerprint and
            manifest.get("features") == list(features))


def write_create_only(uri: str, payload: bytes, content_type: str) -> int:
    if not uri.startswith("gs://"):
        raise ValueError("create-only upload requires a gs:// destination")
    bucket, _, key = uri[5:].partition("/")
    from google.cloud import storage
    blob = storage.Client().bucket(bucket).blob(key)
    blob.upload_from_string(payload, content_type=content_type, if_generation_match=0)
    return blob.generation


def upload_verified_bundle(objects: dict[str, tuple[bytes, str]], success_uri: str, verify_payload,
                           uploader=write_create_only):
    generations = {}
    for uri, (payload, content_type) in objects.items():
        generations[uri] = uploader(uri, payload, content_type, generations) if uploader is not write_create_only else uploader(uri, payload, content_type)
    verification = verify_payload()
    marker_payload = verification if isinstance(verification, bytes) else json.dumps(verification, sort_keys=True).encode()
    uploader(success_uri, marker_payload, "application/json", generations) if uploader is not write_create_only else uploader(success_uri, marker_payload, "application/json")
    return generations
