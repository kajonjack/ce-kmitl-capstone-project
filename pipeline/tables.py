"""Combine station-day tables on their measurement site and apply basic QC."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from .core import KEY, Store, unique
from .firms import FIELDS as FIRMS_FIELDS
from .sources import CAMS_FIELDS, TEMP_EXTREMES, WEATHER, WEATHER_FIELDS

FEATURES = {"weather": WEATHER_FIELDS, "cams": CAMS_FIELDS, "firms": FIRMS_FIELDS}
CO = ["co_mean_ugm3", "co_max_ugm3", "co_std_ugm3", "co_8h_max_ugm3"]
HOTSPOTS = ["hotspot_count_2km", "hotspot_count_20km"]


def partition(stage: str, source: str, day: date) -> str:
    if stage == "raw":
        return f"{stage}/{source}/{day.year}/{day}.csv"
    return f"{stage}/{day.year}/{day}.csv"


def integrate(store: Store, day: date) -> pd.DataFrame:
    target = store.read(partition("raw", "air4thai", day))
    unique(target, ["station_id", "date"], "Air4Thai")
    for source, columns in FEATURES.items():
        path = partition("raw", source, day)
        extra = store.read(path) if store.exists(path) else pd.DataFrame(columns=columns)
        unique(extra, KEY, source)
        tag = f"{source}_source_available"
        target = target.merge(extra.assign(**{tag: True}), on=KEY, how="left", validate="one_to_one")
        target[tag] = target[tag].eq(True)
    return target


def clean(input_frame: pd.DataFrame, min_co_hours: int = 18) -> pd.DataFrame:
    frame = input_frame.copy()
    unique(frame, ["station_id", "date"], "Integrated data")
    bounds = {
        "pm25_target": (0, None), "latitude": (5, 21), "longitude": (97, 106),
        "relative_humidity_2m_mean": (0, 100), "surface_pressure_mean": (0, None),
        "wind_direction_10m_dominant": (0, 360),
        "weather_valid_hours": (0, 24), "aod550_valid_hours": (0, 24),
        "co_valid_hours": (0, 24), "co_valid_8h_windows": (0, 17),
        "firms_utc_days_available": (0, 2), "pm25_valid_hours": (0, 24),
        **{v: (0, None) for v in (
            "precipitation_sum", "wind_speed_10m_mean", "wind_speed_10m_max",
            "shortwave_radiation_sum", "sunshine_duration", "aod550_mean", *CO, *HOTSPOTS,
        )},
    }
    nullable_numbers = set(bounds) | set(WEATHER) | set(TEMP_EXTREMES)
    for column in sorted(nullable_numbers):
        raw = frame[column]
        values = pd.to_numeric(raw, errors="coerce")
        invalid = raw.notna() & raw.ne("") & ~np.isfinite(values)
        lo, hi = bounds.get(column, (None, None))
        if lo is not None:
            invalid |= values.lt(lo)
        if hi is not None:
            invalid |= values.gt(hi)
        if column.endswith(("_hours", "_windows", "_available")) or column in HOTSPOTS:
            invalid |= values.mod(1).ne(0) & values.notna()
        frame[f"qc_{column}_invalid"] = invalid
        frame[column] = values.mask(invalid)

    frame["qc_weather_daily_incomplete"] = frame.weather_valid_hours.lt(24)
    frame.loc[frame.qc_weather_daily_incomplete, [*WEATHER, *TEMP_EXTREMES]] = np.nan
    frame["qc_temperature_order"] = (
        frame.temperature_2m_min.gt(frame.temperature_2m_mean)
        | frame.temperature_2m_mean.gt(frame.temperature_2m_max)
        | frame.temperature_2m_min.gt(frame.temperature_2m_max)
    )
    frame.loc[frame.qc_temperature_order, [*TEMP_EXTREMES, "temperature_2m_mean"]] = np.nan
    frame["qc_co_hours"] = frame.co_valid_hours.fillna(0).lt(min_co_hours)
    frame["qc_co_order"] = frame.co_mean_ugm3.gt(frame.co_max_ugm3) | frame.co_8h_max_ugm3.gt(frame.co_max_ugm3)
    frame.loc[frame.qc_co_hours | frame.qc_co_order, CO] = np.nan
    frame.loc[frame.co_valid_8h_windows.fillna(0).eq(0), "co_8h_max_ugm3"] = np.nan
    frame.loc[frame.aod550_valid_hours.fillna(0).eq(0), "aod550_mean"] = np.nan
    frame["aod550_coverage_fraction"] = frame.aod550_valid_hours / 24
    frame["co_coverage_fraction"] = frame.co_valid_hours / 24
    frame["qc_firms_counts"] = (
        frame.firms_utc_days_available.fillna(0).ne(2)
        | frame.hotspot_count_2km.gt(frame.hotspot_count_20km)
    )
    frame.loc[frame.qc_firms_counts, HOTSPOTS] = np.nan
    frame["target_available"] = frame.pm25_target.notna()
    return frame
