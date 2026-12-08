"""Local/GCS partition I/O and station-date membership."""

from __future__ import annotations

import io
import os
from dataclasses import dataclass
from datetime import date, timedelta
from itertools import islice
from pathlib import Path
import subprocess
import sys
from tempfile import NamedTemporaryFile
from zoneinfo import ZoneInfo

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
TZ = ZoneInfo("Asia/Bangkok")
KEY = ["station_id", "site_id", "date"]
COORDS = ["latitude", "longitude"]
ID_TYPES = {key: "string" for key in (*KEY, "api_station_id", "workbook_station_id")}
TARGET_FIELDS = [*KEY, *COORDS, "pm25_target", "target_status", "pm25_source",
                 "pm25_valid_hours", "coordinate_status", "workbook", "sheet",
                 "workbook_station_id", "excel_rows"]


def days(first: date, last: date) -> list[date]:
    return [first + timedelta(days=i) for i in range((last - first).days + 1)]


def batches(values, size: int):
    iterator = iter(values)
    while batch := list(islice(iterator, size)):
        yield batch


def unique(frame: pd.DataFrame, key: list[str], source: str) -> None:
    if (frame[key].isna() | frame[key].eq("")).any().any() or frame.duplicated(key).any():
        raise ValueError(f"{source}: empty or duplicated keys {key}")


class Store:
    def __init__(self, uri: str):
        self.local = None
        if uri.startswith("gs://"):
            from google.cloud import storage

            bucket, _, self.prefix = uri[5:].partition("/")
            if not bucket:
                raise ValueError("Set a valid GCS bucket")
            self.prefix = self.prefix.strip("/")
            self.bucket = storage.Client().bucket(bucket)
        else:
            self.local = Path(uri).expanduser().resolve()

    def blob(self, name: str):
        return self.bucket.blob("/".join(filter(None, (self.prefix, name))))

    def exists(self, name: str) -> bool:
        return (self.local / name).is_file() if self.local is not None else self.blob(name).exists()

    def names(self, folder: str) -> set[str]:
        if self.local is not None:
            return {p.name for p in (self.local / folder).glob("*.csv")}
        prefix = "/".join(filter(None, (self.prefix, folder))) + "/"
        return {blob.name.removeprefix(prefix) for blob in self.bucket.list_blobs(prefix=prefix)}

    def read(self, name: str) -> pd.DataFrame:
        path = self.local / name if self.local is not None else io.BytesIO(self.blob(name).download_as_bytes())
        return pd.read_csv(path, dtype=ID_TYPES, keep_default_na=False)

    def write(self, name: str, frame: pd.DataFrame, replace: bool) -> bool:
        csv_text = frame.to_csv(index=False)
        if self.local is not None:
            path = self.local / name
            path.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
                temporary = Path(tmp.name)
                tmp.write(csv_text.encode("utf-8-sig"))
            try:
                if replace:
                    temporary.replace(path)
                else:
                    os.link(temporary, path)
            except FileExistsError:
                return False
            finally:
                temporary.unlink(missing_ok=True)
        else:
            from google.api_core.exceptions import NotFound, PreconditionFailed

            blob = self.blob(name)
            generation = 0
            if replace:
                try:
                    blob.reload()
                    generation = int(blob.generation)
                except NotFound:
                    pass
            try:
                blob.upload_from_string(
                    csv_text.encode("utf-8-sig"), content_type="text/csv; charset=utf-8",
                    if_generation_match=generation,
                )
            except PreconditionFailed:
                if replace:
                    raise
                return False
        return True


@dataclass(frozen=True)
class Site:
    station_id: str
    site_id: str
    latitude: float
    longitude: float
    api_station_id: str

    def key(self, day: date) -> dict:
        return {"station_id": self.station_id, "site_id": self.site_id, "date": day.isoformat()}


class Stations:
    def __init__(self, station_ids: list[str]):
        location = ROOT / "air4thai_data/derived"
        products = location / "pm25_station_daily.csv"
        mapping_path = location / "station_mapping_by_year.csv"
        assets = [mapping_path, ROOT / "air4thai_data/build_pm25_daily.py", *(ROOT / "Air4Thai").glob("*.xlsx")]
        if not products.exists() or any(p.stat().st_mtime > products.stat().st_mtime for p in assets):
            subprocess.run([sys.executable, str(assets[1])], check=True, cwd=ROOT)
        self.history = pd.read_csv(products, dtype=ID_TYPES, keep_default_na=False, low_memory=False)
        self.last = date.fromisoformat(self.history.date.max())
        mapping = pd.read_csv(mapping_path, dtype=ID_TYPES, keep_default_na=False)
        latest = mapping[mapping.year.eq(mapping.year.max())].copy()
        unique(latest, ["station_id"], "Latest station mapping")
        self.latest = latest
        self.by_site = {}
        for r in mapping.itertuples(index=False):
            if r.latitude == "" or r.longitude == "":
                continue
            key = int(r.year), r.station_id, r.site_id
            site = Site(r.station_id, r.site_id, float(r.latitude), float(r.longitude), r.api_station_id)
            if key in self.by_site and self.by_site[key] != site:
                raise ValueError(f"Conflicting site coordinates for {key}")
            self.by_site[key] = site
        if station_ids:
            missing = set(station_ids) - set(mapping.station_id)
            if missing:
                raise ValueError(f"Unknown stations: {sorted(missing)}")
            self.history = self.history[self.history.station_id.isin(station_ids)]
            self.latest = self.latest[self.latest.station_id.isin(station_ids)]
        self.by_date = {date.fromisoformat(d): g for d, g in self.history.groupby("date", sort=False)}

    def calendar(self, day: date) -> pd.DataFrame:
        if day in self.by_date:
            frame = self.by_date[day].copy()
            frame["pm25_source"] = "air4thai_workbook"
        elif day > self.last:
            frame = self.latest[[*KEY[:2], *COORDS, "status"]].rename(columns={"status": "coordinate_status"}).copy()
            frame["date"] = day.isoformat()
            frame["target_status"] = "api_pending"
            frame["pm25_source"] = "air4thai_hourly_api"
        else:
            frame = pd.DataFrame(columns=TARGET_FIELDS)
        return frame.reindex(columns=TARGET_FIELDS)

    def sites(self, calendar: pd.DataFrame, day: date) -> set[Site]:
        year = min(day, self.last).year
        return {
            self.by_site[key]
            for r in calendar.itertuples(index=False)
            if (key := (year, r.station_id, r.site_id)) in self.by_site
        }
