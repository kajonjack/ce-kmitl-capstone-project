"""Build the station-day forecasting table from cleaned partitions."""

from concurrent.futures import ThreadPoolExecutor
from datetime import date
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd

from .core import ID_TYPES, KEY, ROOT, Store, days, unique
from .tables import partition

SOURCE_COLUMNS = {
    "pm25": "pm25_target",
    "lat": "latitude",
    "long": "longitude",
    "temperature_avg": "temperature_2m_mean",
    "temperature_min": "temperature_2m_min",
    "temperature_max": "temperature_2m_max",
    "humidity_avg": "relative_humidity_2m_mean",
    "humidity_min": "relative_humidity_2m_min",
    "humidity_max": "relative_humidity_2m_max",
    "pressure_avg": "surface_pressure_mean",
    "pressure_min": "surface_pressure_min",
    "pressure_max": "surface_pressure_max",
    "wind_speed_avg": "wind_speed_10m_mean",
    "wind_speed_max": "wind_speed_10m_max",
    "rainfall": "rain_sum",
    "sunshine_duration": "sunshine_duration",
    "wind_direction_10m_dominant": "wind_direction_10m_dominant",
    "hotspot_count_2km": "hotspot_count_2km",
    "hotspot_count_20km": "hotspot_count_20km",
    "co_mean_kgkg": "co_mean_kgkg",
    "co_9h_max_kgkg": "co_9h_max_kgkg",
    "aod550_mean": "aod550_mean",
}
WEATHER = ("temperature_avg", "humidity_avg", "pressure_avg", "wind_speed_avg")
WEATHER_FILL = (*WEATHER, "wind_speed_max", "temperature_min", "temperature_max",
                "humidity_min", "humidity_max", "pressure_min", "pressure_max")
HOTSPOTS = ("hotspot_count_2km", "hotspot_count_20km")
ATMOSPHERE = ("co_mean_kgkg", "co_9h_max_kgkg", "aod550_mean")
CRITICAL = ("pm25", *WEATHER, "rainfall", "hotspot_count_20km")
HORIZONS = tuple(range(1, 8))
THREE_DAYS = pd.Timedelta(days=3)
ONE_DAY = pd.Timedelta(days=1)


def build_features(cleaned: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Compute features as of the end of each Bangkok day and exact-day labels."""
    unique(cleaned, ["station_id", "date"], "Clean dataset input")
    cleaned = cleaned.reset_index(drop=True)
    frame = cleaned[KEY].copy()
    frame["date"] = pd.to_datetime(frame.date, format="%Y-%m-%d")
    frame = frame.sort_values(["station_id", "date"], kind="stable")
    frame = frame.join(cleaned[list(SOURCE_COLUMNS.values())].rename(
        columns={source: feature for feature, source in SOURCE_COLUMNS.items()}
    ).apply(pd.to_numeric, errors="raise")).reset_index(drop=True)
    dates = frame.date
    station = frame.station_id
    physical_break = (station.ne(station.shift()).fillna(True) | dates.diff().ne(ONE_DAY)
                      | frame.site_id.fillna("").ne(frame.site_id.fillna("").shift()).fillna(True))
    # Cast explicitly: newer pandas/Arrow combinations do not implement bool cumsum.
    site_run = physical_break.astype("int64").cumsum()
    # Start a new segment on recovery after three missing critical days.
    # Decisions for day t use values observed on or before t.
    observed = frame[list(CRITICAL)].notna()
    last_observed = observed.apply(lambda col: dates.where(col).groupby(site_run).ffill())
    site_first_day = dates.groupby(site_run).transform("first")
    previous_observed = last_observed.groupby(site_run).shift()
    recovery = (observed & previous_observed.apply(
        lambda col: dates.sub(col.fillna(site_first_day - ONE_DAY)).gt(THREE_DAYS)
    )).any(axis=1)
    segment = (physical_break | recovery).groupby(station, sort=False).cumsum()
    frame["segment_id"] = segment
    group_keys = [station, segment]

    imputed = {}
    fill_limits = dict.fromkeys(WEATHER_FILL, 3) | {"co_mean_kgkg": 1}
    for column, limit in fill_limits.items():
        missing = frame[column].isna()
        frame[column] = frame[column].groupby(group_keys, sort=False).ffill(limit=limit)
        imputed[f"{column}_missing_original"] = missing
        imputed[f"{column}_imputed"] = missing & frame[column].notna()

    derived = {}
    calendar = dates.dt
    weekday = calendar.day_of_week
    day_of_year = calendar.day_of_year
    derived.update(year=calendar.year, year_index=calendar.year - calendar.year.min(),
                   month=calendar.month, day=calendar.day, day_of_week=weekday,
                   day_of_year=day_of_year, week_of_year=calendar.isocalendar().week,
                   quarter=calendar.quarter)
    for name, angle in (
        ("dow", 2 * np.pi * weekday / 7),
        ("month", 2 * np.pi * (calendar.month - 1) / 12),
        ("doy", 2 * np.pi * (day_of_year - 1) / np.where(calendar.is_leap_year, 366, 365)),
        ("wind_direction_10m_dominant", np.deg2rad(frame.wind_direction_10m_dominant)),
    ):
        derived[f"{name}_sin"] = np.sin(angle)
        derived[f"{name}_cos"] = np.cos(angle)
    for name in ("temperature", "humidity", "pressure"):
        spread = frame[f"{name}_max"] - frame[f"{name}_min"]
        derived[f"{name}_range"] = spread.where(spread.ge(0))

    grouped = frame.groupby(group_keys, sort=False)
    for column in ("pm25", *WEATHER, "rainfall", *HOTSPOTS, *ATMOSPHERE):
        series = grouped[column]
        lags = (1, 2, 3, 7, 14) if column == "pm25" else (1, 3, 7)
        for lag in lags:
            derived[f"{column}_lag_{lag}"] = series.shift(lag)
        windows = (3, 7, 14) if column in ("pm25", "rainfall") else (3, 7)
        for window in windows:
            stat = "sum" if column in ("rainfall", *HOTSPOTS) else "mean"
            rolling = series.rolling(window, min_periods=1)
            derived[f"{column}_roll_{stat}_{window}d"] = getattr(rolling, stat)().droplevel([0, 1])
            if column == "pm25" and window in (3, 7):
                derived[f"pm25_roll_std_{window}d"] = rolling.std().droplevel([0, 1])
                if window == 7:
                    derived["pm25_roll_min_7d"] = rolling.min().droplevel([0, 1])
                    derived["pm25_roll_max_7d"] = rolling.max().droplevel([0, 1])
        if column in ("pm25", *WEATHER, *HOTSPOTS, "co_mean_kgkg"):
            derived[f"{column}_diff_1d"] = series.diff()
        if column in ("rainfall", *HOTSPOTS):
            event = frame[column].gt(0).astype(float).where(frame[column].notna())
            event_name = "rain_event" if column == "rainfall" else column.replace("count", "present")
            days_name = "rain_days_7d" if column == "rainfall" else f"{event_name}_days_7d"
            derived[event_name] = event
            derived[days_name] = event.groupby(group_keys, sort=False).rolling(
                7, min_periods=1
            ).sum().droplevel([0, 1])
            derived[f"log1p_{column}"] = np.log1p(frame[column])
    derived["pm25_diff_3d"] = grouped.pm25.diff(3)
    for column in ATMOSPHERE:
        derived[f"{column}_missing"] = frame[column].isna().astype("int8")
        if column not in fill_limits:
            imputed[f"{column}_missing_original"] = frame[column].isna()
            imputed[f"{column}_imputed"] = False

    audit = dict(imputed)
    audit["pm25_missing_original"] = frame.pm25.isna()
    audit["pm25_imputed"] = False
    history_days = grouped.cumcount()
    audit["history_days_available"] = history_days
    audit["max_required_lag_available"] = history_days.ge(14)
    audit["xgboost_history_valid"] = audit["max_required_lag_available"]
    audit["tft_history_valid"] = history_days.ge(13)
    for horizon in HORIZONS:
        target = f"target_pm25_t{horizon}"
        audit[target] = grouped.pm25.shift(-horizon)
        audit[f"{target}_available"] = audit[target].notna()
    # Contiguous segments make these shifts calendar-day based, including leap days.
    features = [*SOURCE_COLUMNS, *derived]
    output = pd.concat([frame, pd.DataFrame(derived), pd.DataFrame(audit, index=frame.index)], axis=1)
    return output, features


def build_dataset(store: Store, start: date, end: date, output: Path, workers: int) -> dict:
    """Read every clean partition and publish the local table and feature manifest."""
    calendar = days(start, end)
    paths = [partition("clean", "", day) for day in calendar]
    available = {year: store.names(f"clean/{year}") for year in range(start.year, end.year + 1)}
    missing = [path for day, path in zip(calendar, paths) if f"{day}.csv" not in available[day.year]]
    if missing:
        raise FileNotFoundError(f"Missing {len(missing)} clean partitions. First: {missing[0]}")

    def read_day(day: date) -> pd.DataFrame:
        path = partition("clean", "", day)
        table = store.read(path)
        if not table.date.eq(day.isoformat()).all():
            raise ValueError(f"Unexpected station date in {path}")
        return table[[*KEY, *SOURCE_COLUMNS.values()]]

    with ThreadPoolExecutor(max_workers=workers) as pool:
        partitions = []
        for index, table in enumerate(pool.map(read_day, calendar), 1):
            if not table.empty:
                partitions.append(table)
            if index % 365 == 0 or index == len(calendar):
                print(f"dataset: read {index}/{len(calendar)} clean partitions", flush=True)
    if not partitions:
        raise ValueError("No station rows in the requested clean partitions")
    cleaned = pd.concat(partitions, ignore_index=True)
    frame, features = build_features(cleaned)

    mapping = pd.read_csv(ROOT / "air4thai_data/derived/station_mapping_by_year.csv",
                          dtype=ID_TYPES, keep_default_na=False)
    mapping["station_name"] = mapping.excel_site_name.replace("", pd.NA).fillna(
        mapping.excel_station_name.replace("", pd.NA)
    ).fillna(mapping.api_station_name.replace("", pd.NA))
    mapping = mapping.drop_duplicates(["year", "station_id", "site_id"])
    frame = frame.merge(mapping[["year", "station_id", "site_id", "station_name"]],
                        on=["year", "station_id", "site_id"], how="left", validate="many_to_one")
    frame["station_name"] = frame.station_name.fillna(frame.station_id)

    manifest = {
        "start": start.isoformat(), "end": end.isoformat(), "timezone": "Asia/Bangkok",
        "partitions": len(paths), "rows": len(frame), "stations": int(frame.station_id.nunique()),
        "identifiers": [*KEY, "station_name", "segment_id"],
        "features": features, "clean_column_mapping": SOURCE_COLUMNS,
        "features_without_values": [column for column in features if frame[column].isna().all()],
        "target_counts": {f"target_pm25_t{h}": int(frame[f"target_pm25_t{h}_available"].sum())
                          for h in HORIZONS},
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    temp_path = None
    try:
        with NamedTemporaryFile(dir=output.parent, suffix=".csv", delete=False) as temporary:
            temp_path = Path(temporary.name)
        frame.to_csv(temp_path, index=False, date_format="%Y-%m-%d", encoding="utf-8-sig")
        temp_path.replace(output)
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
    output.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest
