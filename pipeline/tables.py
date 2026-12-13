"""Combine station-day tables on their measurement site and apply basic QC."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from .core import KEY, Store, unique
from .eac4 import CO, FIELDS as CAMS_FIELDS
from .firms import FIELDS as FIRMS_FIELDS
from .sources import TEMP_EXTREMES, WEATHER, WEATHER_FIELDS

FEATURES = {"weather": WEATHER_FIELDS, "cams": CAMS_FIELDS, "firms": FIRMS_FIELDS}
HOTSPOTS = ["hotspot_count_2km", "hotspot_count_20km"]
WEATHER_TIME_FIELDS = {"sunrise", "sunset"}
WEATHER_NUMERIC = [column for column in WEATHER if column not in WEATHER_TIME_FIELDS]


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
        if source == "weather":
            # Keep existing daily values while adding newly requested weather fields.
            extra = extra.reindex(columns=columns)
        if source == "cams":
            # Old partitions were Open-Meteo CAMS; keep only the EAC4 schema.
            extra = extra.reindex(columns=columns)
            extra = extra[extra.cams_source.eq("cams_eac4_reanalysis")]
        unique(extra, KEY, source)
        tag = f"{source}_source_available"
        target = target.merge(extra.assign(**{tag: True}), on=KEY, how="left", validate="one_to_one")
        target[tag] = target[tag].eq(True)
    return target


def clean(input_frame: pd.DataFrame, min_co_observations: int = 6) -> pd.DataFrame:
    frame = input_frame.copy()
    unique(frame, ["station_id", "date"], "Integrated data")
    bounds = {
        "pm25_target": (0, None), "latitude": (5, 21), "longitude": (97, 106),
        "relative_humidity_2m_mean": (0, 100), "surface_pressure_mean": (0, None),
        "relative_humidity_2m_max": (0, 100), "relative_humidity_2m_min": (0, 100),
        "cloud_cover_mean": (0, 100), "cloud_cover_max": (0, 100), "cloud_cover_min": (0, 100),
        "weather_code": (0, 99),
        "wind_direction_10m_dominant": (0, 360), "precipitation_hours": (0, 24),
        "aod550_mean": (0, None),
        "aod550_valid_observations": (0, None),
        "co_valid_observations": (0, 8), "co_valid_9h_windows": (0, 6),
        "firms_utc_days_available": (0, 2), "pm25_valid_hours": (0, 24),
        **{v: (0, None) for v in (
            "precipitation_sum", "rain_sum", "snowfall_sum", "snowfall_water_equivalent_sum",
            "wind_speed_10m_mean", "wind_speed_10m_max", "wind_speed_10m_min",
            "wind_gusts_10m_mean", "wind_gusts_10m_max", "wind_gusts_10m_min",
            "shortwave_radiation_sum", "sunshine_duration", "daylight_duration",
            "et0_fao_evapotranspiration", "et0_fao_evapotranspiration_sum",
            "vapour_pressure_deficit_max", *CO, *HOTSPOTS,
        )},
    }
    bounds.update({
        column: (0, None) for column in (
            "pressure_msl_mean", "pressure_msl_max", "pressure_msl_min",
            "surface_pressure_max", "surface_pressure_min",
        )
    })
    bounds.update({column: (0, 1) for column in (
        "soil_moisture_0_to_100cm_mean", "soil_moisture_0_to_7cm_mean",
        "soil_moisture_28_to_100cm_mean", "soil_moisture_7_to_28cm_mean",
    )})
    nullable_numbers = set(bounds) | set(WEATHER_NUMERIC) | set(TEMP_EXTREMES)
    for column in sorted(nullable_numbers):
        raw = frame[column]
        values = pd.to_numeric(raw, errors="coerce")
        invalid = raw.notna() & raw.ne("") & ~np.isfinite(values)
        lo, hi = bounds.get(column, (None, None))
        if lo is not None:
            invalid |= values.lt(lo)
        if hi is not None:
            invalid |= values.gt(hi)
        if column.endswith(("_hours", "_windows", "_available", "_observations")) or column in HOTSPOTS:
            invalid |= values.mod(1).ne(0) & values.notna()
        if column == "weather_code":
            invalid |= values.mod(1).ne(0) & values.notna()
        frame[f"qc_{column}_invalid"] = invalid
        frame[column] = values.mask(invalid)

    frame["qc_temperature_order"] = (
        frame.temperature_2m_min.gt(frame.temperature_2m_mean)
        | frame.temperature_2m_mean.gt(frame.temperature_2m_max)
        | frame.temperature_2m_min.gt(frame.temperature_2m_max)
    )
    frame.loc[frame.qc_temperature_order, [*TEMP_EXTREMES, "temperature_2m_mean"]] = np.nan
    frame["qc_co_observations"] = frame.co_valid_observations.fillna(0).lt(min_co_observations)
    frame["qc_co_order"] = frame.co_mean_kgkg.gt(frame.co_max_kgkg) | frame.co_9h_max_kgkg.gt(frame.co_max_kgkg)
    frame.loc[frame.qc_co_observations | frame.qc_co_order, CO] = np.nan
    frame.loc[frame.co_valid_9h_windows.fillna(0).eq(0), "co_9h_max_kgkg"] = np.nan
    frame.loc[frame.aod550_valid_observations.fillna(0).eq(0), "aod550_mean"] = np.nan
    frame["aod550_coverage_fraction"] = frame.aod550_valid_observations / 8
    frame["co_coverage_fraction"] = frame.co_valid_observations / 8
    frame["qc_firms_counts"] = (
        frame.firms_utc_days_available.fillna(0).ne(2)
        | frame.hotspot_count_2km.gt(frame.hotspot_count_20km)
    )
    frame.loc[frame.qc_firms_counts, HOTSPOTS] = np.nan
    frame["target_available"] = frame.pm25_target.notna()
    return frame
