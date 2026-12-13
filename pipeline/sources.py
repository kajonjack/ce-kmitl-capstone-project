"""Open-Meteo IFS and Air4Thai history clients."""

from __future__ import annotations

from collections import defaultdict
from datetime import date, datetime, timedelta
import math
import os
import time
from urllib.parse import urlsplit

import pandas as pd
import requests

from .core import KEY, Site, TZ, batches, days

AIR4THAI = "https://air4thai.pcd.go.th/forweb/getHistoryData.php"
IFS_START = date(2017, 1, 1)
TEMP_EXTREMES = ("temperature_2m_min", "temperature_2m_max")
WEATHER = (
    "weather_code",
    "temperature_2m_mean", "temperature_2m_max", "temperature_2m_min",
    "apparent_temperature_mean", "apparent_temperature_max", "apparent_temperature_min",
    "sunrise", "sunset", "daylight_duration", "sunshine_duration",
    "precipitation_sum", "rain_sum", "snowfall_sum", "precipitation_hours",
    "wind_speed_10m_max", "wind_gusts_10m_max", "wind_direction_10m_dominant",
    "shortwave_radiation_sum", "et0_fao_evapotranspiration",
    "cloud_cover_mean", "cloud_cover_max", "cloud_cover_min",
    "dew_point_2m_mean", "dew_point_2m_max", "dew_point_2m_min",
    "et0_fao_evapotranspiration_sum",
    "relative_humidity_2m_mean", "relative_humidity_2m_max", "relative_humidity_2m_min",
    "snowfall_water_equivalent_sum",
    "pressure_msl_mean", "pressure_msl_max", "pressure_msl_min",
    "surface_pressure_mean", "surface_pressure_max", "surface_pressure_min",
    "wind_gusts_10m_mean", "wind_speed_10m_mean",
    "wind_gusts_10m_min", "wind_speed_10m_min",
    "wet_bulb_temperature_2m_mean", "wet_bulb_temperature_2m_max",
    "wet_bulb_temperature_2m_min", "vapour_pressure_deficit_max",
    "soil_moisture_0_to_100cm_mean", "soil_moisture_0_to_7cm_mean",
    "soil_moisture_28_to_100cm_mean", "soil_moisture_7_to_28cm_mean",
    "soil_temperature_0_to_100cm_mean", "soil_temperature_0_to_7cm_mean",
    "soil_temperature_28_to_100cm_mean", "soil_temperature_7_to_28cm_mean",
)
WEATHER_FIELDS = [*KEY, "weather_source", "weather_grid_lat", "weather_grid_lon", *WEATHER]


class HTTP:
    def __init__(self):
        self.session = requests.Session()
        self.session.headers["User-Agent"] = "air4thai-station-pipeline/1.0"

    def get(self, url: str, **kwargs) -> requests.Response:
        host = urlsplit(url).hostname
        for attempt in range(4):
            delay = 2 ** attempt
            try:
                response = self.session.get(url, timeout=(15, 90), **kwargs)
            except requests.exceptions.SSLError:
                raise RuntimeError(f"{host}: TLS verification failed. Check the VM CA bundle.") from None
            except (requests.ConnectionError, requests.Timeout):
                pass
            else:
                if response.ok:
                    return response
                status = response.status_code
                retry_after = response.headers.get("Retry-After", "")
                response.close()
                if status != 429 and status < 500:
                    raise RuntimeError(f"{host}: HTTP {status}")
                if status == 429:
                    delay = min(60, max(delay, int(retry_after) if retry_after.isdigit() else 15))
            if attempt < 3:
                time.sleep(delay)
        raise RuntimeError(f"{host}: requests exhausted after rate limit or upstream failure")

    def json(self, url: str, **kwargs):
        with self.get(url, **kwargs) as response:
            try:
                return response.json()
            except ValueError:
                raise ValueError(f"{urlsplit(url).hostname}: expected JSON") from None


def number(value) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def nonnegative(value) -> float | None:
    result = number(value)
    return result if result is not None and result >= 0 else None


class OpenMeteo:
    def __init__(self, http: HTTP, batch_size: int):
        self.http = http
        self.batch_size = batch_size
        self.key = os.getenv("OPEN_METEO_API_KEY", "")

    def request(self, first: date, last: date, sites: list[Site]):
        by_coordinate = defaultdict(list)
        for site in sites:
            by_coordinate[site.latitude, site.longitude].append(site)
        host, endpoint, options = (
            "archive-api", "archive", {
                "models": "ecmwf_ifs",
                "daily": ",".join(WEATHER),
                "wind_speed_unit": "ms",
            }
        )
        if self.key:
            host = "customer-" + host
            options["apikey"] = self.key
        for group in batches(sorted(by_coordinate), self.batch_size):
            params = {
                "latitude": ",".join(str(lat) for lat, _ in group),
                "longitude": ",".join(str(lon) for _, lon in group),
                "start_date": first.isoformat(), "end_date": last.isoformat(), "timezone": TZ.key,
                "cell_selection": "nearest", **options,
            }
            result = self.http.json(f"https://{host}.open-meteo.com/v1/{endpoint}", params=params)
            records = result if isinstance(result, list) else [result]
            mapped = {item.get("location_id", 0): item for item in records}
            if len(records) != len(group) or set(mapped) != set(range(len(group))):
                raise ValueError("Open-Meteo returned unexpected location IDs")
            for i, coords in enumerate(group):
                yield by_coordinate[coords], mapped[i]

    def fetch(self, first: date, last: date, membership: dict[date, set[Site]]) -> pd.DataFrame:
        first = max(first, IFS_START)
        fields = WEATHER_FIELDS
        calendar = days(first, last)
        sites = sorted({s for day in calendar for s in membership.get(day, ())}, key=lambda s: s.site_id)
        if not sites:
            return pd.DataFrame(columns=fields)
        rows = []
        for group, item in self.request(first, last, sites):
            daily = item.get("daily")
            if (
                not isinstance(daily, dict)
                or item.get("timezone") != TZ.key
                or daily.get("time") != [str(day) for day in calendar]
                or any(
                    name not in daily or len(daily[name]) != len(calendar)
                    for name in WEATHER
                )
            ):
                raise ValueError("Unexpected Open-Meteo daily series")
            for i, day in enumerate(calendar):
                data = {"weather_source": "open_meteo_ecmwf_ifs",
                        "weather_grid_lat": item["latitude"], "weather_grid_lon": item["longitude"],
                        **{v: daily[v][i] for v in WEATHER}}
                rows.extend({**site.key(day), **data} for site in group if site in membership.get(day, ()))
        return pd.DataFrame(rows, columns=fields)


def air4thai_hourly(http: HTTP, first: date, last: date, sites: set[Site], batch_size: int) -> dict:
    """PM25 is hourly; midnight labels the hour ending the previous Bangkok day."""
    api_ids = sorted({site.api_station_id.lower() for site in sites if site.api_station_id})
    verify = os.getenv("AIR4THAI_CA_BUNDLE") or True
    values = defaultdict(dict)
    for group in batches(api_ids, batch_size):
        result = http.json(AIR4THAI, verify=verify, params={
            "stationID": ",".join(group), "param": "PM25", "type": "hr",
            "sdate": str(first), "edate": str(last), "stime": "00", "etime": "24",
        })
        if not isinstance(result, dict) or result.get("result") != "OK":
            raise ValueError("Unexpected Air4Thai history response")
        returned = {station["stationID"].lower(): station["data"] for station in result["stations"]}
        if set(returned) != set(group) or len(returned) != len(result["stations"]):
            raise ValueError("Air4Thai returned unexpected station IDs")
        for station_id, records in returned.items():
            for record in records:
                stamp = datetime.fromisoformat(record["DATETIMEDATA"])
                if stamp.minute or stamp.second or stamp.microsecond or stamp.tzinfo:
                    raise ValueError("Unexpected Air4Thai hour label")
                day = (stamp - timedelta(hours=1)).date()
                if not first <= day <= last:
                    continue
                value = nonnegative(record["PM25"])
                points = values[station_id, day]
                if stamp in points and points[stamp] != value:
                    raise ValueError(f"Conflicting Air4Thai hourly values for {station_id} {stamp}")
                points[stamp] = value
    return {key: [v for v in points.values() if v is not None] for key, points in values.items()}
