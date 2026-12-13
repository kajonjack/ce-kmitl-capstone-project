"""Download CAMS EAC4 AOD and CO, then summarize in Bangkok station-days."""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
import hashlib
import os
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd
import xarray as xr

from .core import KEY, Site, TZ, days

DATASET = "cams-global-reanalysis-eac4"
FIRST_DATE = date(2003, 1, 1)
LAST_DATE = date(2025, 12, 31)
TIMES = [f"{hour:02d}:00" for hour in range(0, 24, 3)]
VARIABLES = {
    "total_aerosol_optical_depth_550nm": "aod550",
    "carbon_monoxide": "co",
}
FIELDS = [*KEY, "cams_source", "cams_grid_lat", "cams_grid_lon",
          "aod550_mean", "aod550_valid_observations",
          "co_mean_kgkg", "co_max_kgkg", "co_std_kgkg", "co_9h_max_kgkg",
          "co_valid_observations", "co_valid_9h_windows"]
CO = ["co_mean_kgkg", "co_max_kgkg", "co_std_kgkg", "co_9h_max_kgkg"]


class EAC4:
    def __init__(self, cache: Path):
        self.cache = cache
        self.client = None

    def _client(self):
        if self.client is None:
            try:
                import cdsapi
            except ImportError as exc:
                raise RuntimeError("Install cdsapi to download CAMS EAC4") from exc
            url = os.getenv("CDSAPI_URL")
            key = os.getenv("CDSAPI_KEY")
            self.client = cdsapi.Client(url=url, key=key) if url and key else cdsapi.Client()
        return self.client

    def _netcdf(self, variable: str, first: date, last: date,
                area: tuple[float, float, float, float]) -> xr.Dataset:
        self.cache.mkdir(parents=True, exist_ok=True)
        stamp = hashlib.sha1(",".join(f"{v:.2f}" for v in area).encode()).hexdigest()[:10]
        target = self.cache / f"{variable}_{first}_{last}_{stamp}.zip"
        if not target.is_file():
            request = {
                "variable": [variable],
                "date": [f"{first}/{last}"],
                "time": TIMES,
                "area": list(area),
                "data_format": "netcdf_zip",
            }
            if variable == "carbon_monoxide":
                request["model_level"] = ["60"]
            self._client().retrieve(DATASET, request, str(target))
        extracted = self.cache / f"{target.stem}_nc"
        extracted.mkdir(exist_ok=True)
        with zipfile.ZipFile(target) as archive:
            for member in archive.namelist():
                if member.lower().endswith(".nc"):
                    archive.extract(member, extracted)
        files = sorted(extracted.rglob("*.nc"))
        if not files:
            raise ValueError(f"CAMS EAC4 response contains no NetCDF files: {target}")
        opened = [xr.open_dataset(path) for path in files]
        try:
            merged = xr.combine_by_coords(opened).load()
        finally:
            for dataset in opened:
                dataset.close()
        return merged

    @staticmethod
    def _variable(dataset: xr.Dataset, preferred: str) -> xr.DataArray:
        if preferred in dataset.data_vars:
            return dataset[preferred]
        aliases = {"aod550": ("total_aerosol_optical_depth_550nm",),
                   "co": ("carbon_monoxide",)}
        for name in aliases[preferred]:
            if name in dataset.data_vars:
                return dataset[name]
        candidates = [name for name in dataset.data_vars if name not in {"latitude", "longitude"}]
        if len(candidates) != 1:
            raise ValueError(f"Unexpected variables in CAMS EAC4 file: {list(dataset.data_vars)}")
        return dataset[candidates[0]]

    @staticmethod
    def _axis(array: xr.DataArray, candidates: tuple[str, ...]) -> str:
        for name in candidates:
            if name in array.coords or name in array.dims:
                return name
        raise ValueError(f"Could not find coordinate {candidates} in {array.dims}")

    @staticmethod
    def _time(value) -> datetime:
        stamp = pd.Timestamp(value).to_pydatetime()
        if stamp.tzinfo is None:
            stamp = stamp.replace(tzinfo=timezone.utc)
        return stamp.astimezone(TZ)

    def fetch(self, first: date, last: date,
              membership: dict[date, set[Site]]) -> pd.DataFrame:
        calendar = days(first, last)
        sites = {site for day in calendar for site in membership.get(day, ())}
        if not sites:
            return pd.DataFrame(columns=FIELDS)
        supported_first = max(first, FIRST_DATE)
        supported_last = min(last, LAST_DATE)
        sampled: dict[tuple[Site, date], dict[str, list[tuple[datetime, float]]]] = {}
        grid_coordinates: dict[Site, tuple[float, float]] = {}
        if supported_first <= supported_last:
            sites_by_coord = {(site.latitude, site.longitude) for site in sites}
            south = max(-90.0, min(lat for lat, _ in sites_by_coord) - 1.0)
            north = min(90.0, max(lat for lat, _ in sites_by_coord) + 1.0)
            west = max(-180.0, min(lon for _, lon in sites_by_coord) - 1.0)
            east = min(180.0, max(lon for _, lon in sites_by_coord) + 1.0)
            area = (north, west, south, east)
            utc_first = max(supported_first - timedelta(days=1), FIRST_DATE)
            aod = self._netcdf("total_aerosol_optical_depth_550nm", utc_first, supported_last, area)
            co = self._netcdf("carbon_monoxide", utc_first, supported_last, area)
            for variable, dataset in (("aod550", aod), ("co", co)):
                data = self._variable(dataset, variable)
                lat_name = self._axis(data, ("latitude", "lat"))
                lon_name = self._axis(data, ("longitude", "lon"))
                time_name = self._axis(data, ("valid_time", "time"))
                for site in sites:
                    point = data.sel({lat_name: site.latitude, lon_name: site.longitude}, method="nearest").sortby(time_name)
                    grid_coordinates[site] = (float(point[lat_name].values), float(point[lon_name].values))
                    values = np.asarray(point.values).reshape(-1)
                    stamps = np.asarray(point[time_name].values).reshape(-1)
                    if len(values) != len(stamps):
                        raise ValueError("CAMS EAC4 returned mismatched time/value arrays")
                    for stamp, value in zip(stamps, values):
                        local_time = self._time(stamp)
                        local_day = local_time.date()
                        if not first <= local_day <= last or site not in membership.get(local_day, ()):
                            continue
                        target = sampled.setdefault((site, local_day), {"aod550": [], "co": []})
                        number = float(value)
                        if np.isfinite(number) and number >= 0:
                            target[variable].append((local_time, number))
            aod.close()
            co.close()

        records = []
        for day in calendar:
            for site in sorted(membership.get(day, ()), key=lambda value: value.site_id):
                values = sampled.get((site, day), {"aod550": [], "co": []})
                grid_lat, grid_lon = grid_coordinates.get(site, (np.nan, np.nan))
                aod_values = [value for _, value in values["aod550"]]
                co_samples = sorted(values["co"])
                co_values = [value for _, value in co_samples]
                windows = [float(np.mean(co_values[i:i + 3]))
                           for i in range(max(0, len(co_values) - 2))
                           if all((co_samples[j + 1][0] - co_samples[j][0]) == timedelta(hours=3)
                                  for j in range(i, i + 2))]
                records.append({**site.key(day), "cams_source": "cams_eac4_reanalysis",
                                "cams_grid_lat": grid_lat, "cams_grid_lon": grid_lon,
                                "aod550_mean": float(np.mean(aod_values)) if aod_values else None,
                                "aod550_valid_observations": len(aod_values),
                                "co_mean_kgkg": float(np.mean(co_values)) if co_values else None,
                                "co_max_kgkg": max(co_values, default=None),
                                "co_std_kgkg": float(np.std(co_values)) if co_values else None,
                                "co_9h_max_kgkg": max(windows, default=None),
                                "co_valid_observations": len(co_values),
                                "co_valid_9h_windows": len(windows)})
        return pd.DataFrame(records, columns=FIELDS)
