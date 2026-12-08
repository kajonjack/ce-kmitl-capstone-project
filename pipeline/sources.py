"""Open-Meteo IFS/CAMS and Air4Thai history clients."""

from __future__ import annotations

from collections import defaultdict
from datetime import date, datetime, timedelta
import math
import os
from statistics import fmean, pstdev
import time
from urllib.parse import urlsplit

import pandas as pd
import requests

from .core import KEY, Site, TZ, batches, days

AIR4THAI = "https://air4thai.pcd.go.th/forweb/getHistoryData.php"
IFS_START = date(2017, 1, 1)
CAMS_START = date(2022, 8, 4)
TEMP = "temperature_2m"
TEMP_EXTREMES = ("temperature_2m_min", "temperature_2m_max")
WEATHER = (
    "temperature_2m_mean", "relative_humidity_2m_mean", "surface_pressure_mean",
    "precipitation_sum", "wind_speed_10m_mean", "wind_speed_10m_max",
    "wind_direction_10m_dominant", "shortwave_radiation_sum", "sunshine_duration",
)
AQ = ("aerosol_optical_depth", "carbon_monoxide")
WEATHER_FIELDS = [*KEY, "weather_source", "weather_grid_lat", "weather_grid_lon",
                  "weather_valid_hours", *WEATHER, *TEMP_EXTREMES]
CAMS_FIELDS = [*KEY, "cams_source", "cams_grid_lat", "cams_grid_lon",
               "aod550_mean", "aod550_valid_hours", "co_mean_ugm3", "co_max_ugm3",
               "co_std_ugm3", "co_8h_max_ugm3", "co_valid_hours", "co_valid_8h_windows"]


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

    def request(self, first: date, last: date, sites: list[Site], weather: bool):
        by_coordinate = defaultdict(list)
        for site in sites:
            by_coordinate[site.latitude, site.longitude].append(site)
        host, endpoint, options = (
            ("archive-api", "archive", {"models": "ecmwf_ifs", "hourly": TEMP,
             "daily": ",".join(WEATHER), "wind_speed_unit": "ms"})
            if weather else
            ("air-quality-api", "air-quality", {"domains": "cams_global", "hourly": ",".join(AQ)})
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

    def fetch(self, first: date, last: date, membership: dict[date, set[Site]], weather: bool) -> pd.DataFrame:
        first = max(first, IFS_START if weather else CAMS_START)
        fields = WEATHER_FIELDS if weather else CAMS_FIELDS
        calendar = days(first, last)
        sites = sorted({s for day in calendar for s in membership.get(day, ())}, key=lambda s: s.site_id)
        if not sites:
            return pd.DataFrame(columns=fields)
        expected = [f"{day}T{hour:02d}:00" for day in calendar for hour in range(24)]
        rows = []
        for group, item in self.request(first, last, sites, weather):
            hourly = item["hourly"]
            names = (TEMP,) if weather else AQ
            if item["utc_offset_seconds"] != 25200 or hourly["time"] != expected or any(
                len(hourly[name]) != len(expected) for name in names
            ):
                raise ValueError("Unexpected Open-Meteo hourly series")
            daily = item.get("daily")
            if weather and (daily["time"] != [str(day) for day in calendar] or any(
                len(daily[name]) != len(calendar) for name in WEATHER
            )):
                raise ValueError("Unexpected Open-Meteo daily series")
            for i, day in enumerate(calendar):
                chunk = slice(i * 24, (i + 1) * 24)
                if weather:
                    values = [number(v) for v in hourly[TEMP][chunk]]
                    valid = sum(v is not None for v in values)
                    data = {"weather_source": "open_meteo_ecmwf_ifs",
                            "weather_grid_lat": item["latitude"], "weather_grid_lon": item["longitude"],
                            "weather_valid_hours": valid, **{v: daily[v][i] for v in WEATHER},
                            TEMP_EXTREMES[0]: min(values) if valid == 24 else None,
                            TEMP_EXTREMES[1]: max(values) if valid == 24 else None}
                else:
                    data = cams_values(item, chunk)
                rows.extend({**site.key(day), **data} for site in group if site in membership.get(day, ()))
        return pd.DataFrame(rows, columns=fields)


def cams_values(item: dict, chunk: slice) -> dict:
    aod = [value for v in item["hourly"][AQ[0]][chunk] if (value := nonnegative(v)) is not None]
    co = [nonnegative(v) for v in item["hourly"][AQ[1]][chunk]]
    observed = [v for v in co if v is not None]
    windows = [fmean(co[i:i + 8]) for i in range(17) if None not in co[i:i + 8]]
    return {
        "cams_source": "open_meteo_cams_global", "cams_grid_lat": item["latitude"],
        "cams_grid_lon": item["longitude"], "aod550_mean": fmean(aod) if aod else None,
        "aod550_valid_hours": len(aod), "co_mean_ugm3": fmean(observed) if observed else None,
        "co_max_ugm3": max(observed, default=None), "co_std_ugm3": pstdev(observed) if observed else None,
        "co_8h_max_ugm3": max(windows, default=None), "co_valid_hours": len(observed),
        "co_valid_8h_windows": len(windows),
    }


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
