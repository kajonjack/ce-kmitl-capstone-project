"""Read FIRMS annual files or fetch recent UTC windows, then count by Bangkok day."""

from __future__ import annotations

from collections import defaultdict
from datetime import date, timedelta
from functools import lru_cache
import io
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import quote

import numpy as np
import pandas as pd

from firms_heatmap import BASE_URL, FARMING_RADIUS_KM, WILDFIRE_RADIUS_KM, bounding_box
from .core import KEY, Site, TZ, batches, days
from .sources import HTTP

ARCHIVE = "https://firms.modaps.eosdis.nasa.gov/data/country"
COUNTRIES = ("Thailand", "Myanmar", "Lao_PDR", "Cambodia", "Malaysia")
ARCHIVE_SENSORS = {"viirs-snpp": "SNPP", "viirs-jpss1": "NOAA20", "viirs-noaa21": "NOAA21"}
API_SENSORS = ("SNPP", "NOAA20", "NOAA21")
POINTS = ["latitude", "longitude", "acq_date", "acq_time"]
POINT_TYPES = {"latitude": "float64", "longitude": "float64", "acq_date": "string", "acq_time": "string"}
FIELDS = [*KEY, "firms_source", "firms_sensors", "firms_utc_days_available",
          "hotspot_count_2km", "hotspot_count_20km"]


def empty_points() -> pd.DataFrame:
    return pd.DataFrame({column: pd.Series(dtype=dtype) for column, dtype in POINT_TYPES.items()})


def read_points(path) -> pd.DataFrame:
    return pd.read_csv(path, usecols=POINTS, dtype=POINT_TYPES)


class Firms:
    def __init__(self, http: HTTP, cache: Path):
        self.http = http
        self.cache = cache

    @lru_cache(maxsize=1)
    def manifest(self) -> set[str]:
        with self.http.get(f"{ARCHIVE}/yearly_summary_files.txt") as response:
            files = {line.split(",", 1)[0].strip() for line in response.text.splitlines()}
        if not any(name.startswith("viirs-snpp_") for name in files):
            raise ValueError("Unexpected FIRMS archive manifest")
        return files

    def archive_file(self, sensor: str, year: int, name: str) -> Path:
        file = self.cache / name
        if file.is_file():
            return file
        self.cache.mkdir(parents=True, exist_ok=True)
        url = f"{ARCHIVE}/{sensor}/{year}/{name}"
        with self.http.get(url, stream=True) as response, NamedTemporaryFile(dir=self.cache, delete=False) as tmp:
            temporary = Path(tmp.name)
            try:
                for chunk in response.iter_content(1024 * 1024):
                    tmp.write(chunk)
                tmp.close()
                pd.read_csv(temporary, usecols=POINTS, nrows=1)
                temporary.replace(file)
            finally:
                temporary.unlink(missing_ok=True)
        return file

    @lru_cache(maxsize=2)
    def archive_year(self, year: int) -> tuple[pd.DataFrame, set[str]]:
        frames = []
        sensors = set()
        manifest = self.manifest()
        for name, sensor in ARCHIVE_SENSORS.items():
            country_files = [f"{name}_{year}_{country}.csv" for country in COUNTRIES]
            if not all(file in manifest for file in country_files):
                continue
            sensors.add(f"{sensor}_SP")
            frames.extend(read_points(self.archive_file(name, year, file)) for file in country_files)
        return (pd.concat(frames, ignore_index=True) if frames else empty_points()), sensors

    @lru_cache(maxsize=1)
    def availability(self, key: str) -> dict[str, tuple[date, date]]:
        with self.http.get(f"{BASE_URL}/data_availability/csv/{key}/ALL") as response:
            frame = pd.read_csv(io.StringIO(response.text))
        return {
            r.data_id: (date.fromisoformat(r.min_date), date.fromisoformat(r.max_date))
            for r in frame.itertuples(index=False)
            if str(r.data_id).startswith("VIIRS_") and pd.notna(r.min_date) and pd.notna(r.max_date)
        }

    def recent(self, dates: list[date], sites: set[Site]):
        token = os.getenv("FIRMS_MAP_KEY")
        if not token:
            raise RuntimeError("FIRMS_MAP_KEY is required for dates outside the public annual archives")
        key = quote(token, safe="")
        boxes = [bounding_box(s.latitude, s.longitude, WILDFIRE_RADIUS_KM + 0.1) for s in sites]
        west, south, east, north = zip(*boxes)
        area = f"{min(west):.6f},{min(south):.6f},{max(east):.6f},{max(north):.6f}"
        available = self.availability(key)
        products = defaultdict(list)
        coverage = defaultdict(set)
        for day in dates:
            for sensor in API_SENSORS:
                for mode in ("SP", "NRT"):
                    name = f"VIIRS_{sensor}_{mode}"
                    start, stop = available.get(name, (date.max, date.min))
                    if start <= day <= stop:
                        products[name].append(day)
                        coverage[day].add(f"{sensor}_{mode}")
                        break
        frames = []
        for product, product_dates in products.items():
            for group in batches(product_dates, 5):
                # Do not query intervening dates outside this product's requested group.
                first, last = group[0], group[-1]
                if (last - first).days + 1 != len(group):
                    spans = [(d, 1) for d in group]
                else:
                    spans = [(first, len(group))]
                for start, length in spans:
                    url = f"{BASE_URL}/area/csv/{key}/{product}/{area}/{length}/{start}"
                    with self.http.get(url) as response:
                        frames.append(read_points(io.StringIO(response.text)))
        return frames, coverage

    def fetch(self, first: date, last: date, membership: dict[date, set[Site]]) -> pd.DataFrame:
        local_days = days(first, last)
        sites = {site for day in local_days for site in membership.get(day, ())}
        if not sites:
            return pd.DataFrame(columns=FIELDS)
        utc_days = days(first - timedelta(days=1), last)
        frames, coverage, remaining = [], {}, []
        for year in sorted({day.year for day in utc_days}):
            points, sensors = self.archive_year(year)
            wanted = [day for day in utc_days if day.year == year]
            if sensors:
                frames.append(points[points.acq_date.isin({str(day) for day in wanted})])
                coverage.update({day: sensors for day in wanted})
            else:
                remaining.extend(wanted)
        if remaining:
            api_frames, api_coverage = self.recent(remaining, sites)
            frames.extend(api_frames)
            coverage.update(api_coverage)
        points = pd.concat(frames, ignore_index=True) if frames else empty_points()
        stamps = pd.to_datetime(points.acq_date + points.acq_time.str.zfill(4), format="%Y-%m-%d%H%M", utc=True)
        points["date"] = stamps.dt.tz_convert(TZ).dt.strftime("%Y-%m-%d")
        rows = []
        for site in sorted(sites, key=lambda s: s.site_id):
            west, south, east, north = bounding_box(site.latitude, site.longitude, WILDFIRE_RADIUS_KM + 0.1)
            local = points[points.latitude.between(south, north) & points.longitude.between(west, east)]
            lat1, lon1 = np.radians([site.latitude, site.longitude])
            lat2, lon2 = np.radians(local.latitude), np.radians(local.longitude)
            arc = np.sin((lat2 - lat1) / 2)**2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2)**2
            distance = 2 * 6371.0088 * np.arcsin(np.sqrt(arc.clip(0, 1)))
            near = local.loc[distance <= FARMING_RADIUS_KM, "date"].value_counts()
            wide = local.loc[distance <= WILDFIRE_RADIUS_KM, "date"].value_counts()
            for day in local_days:
                if site not in membership.get(day, ()):
                    continue
                yesterday = coverage.get(day - timedelta(days=1), set())
                today = coverage.get(day, set())
                complete = bool(yesterday and today)
                rows.append({**site.key(day), "firms_source": "nasa_firms_viirs",
                             "firms_sensors": ",".join(sorted(yesterday | today)),
                             "firms_utc_days_available": int(bool(yesterday)) + int(bool(today)),
                             "hotspot_count_2km": int(near.get(str(day), 0)) if complete else None,
                             "hotspot_count_20km": int(wide.get(str(day), 0)) if complete else None})
        return pd.DataFrame(rows, columns=FIELDS)
