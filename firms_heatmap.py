#!/usr/bin/env python3
"""Find NASA FIRMS active-fire detections near a coordinate and write CSV."""

from __future__ import annotations

import argparse
import csv
import io
import math
import os
import sys
import threading
import time
from datetime import date
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen

BASE_URL = "https://firms.modaps.eosdis.nasa.gov/api"
FARMING_RADIUS_KM = 2.0
WILDFIRE_RADIUS_KM = 20.0
OUTPUT_COLUMNS = [
    "query_latitude", "query_longitude", "query_date", "fire_type",
    "search_radius_km", "distance_km", "source",
]


class FirmsError(RuntimeError):
    pass


_RATE_LIMIT_LOCK = threading.Lock()
_NEXT_ALLOWED_TS = 0.0
_MIN_INTERVAL_SECONDS = 0.0


def load_dotenv(path: Path = Path(".env")) -> None:
    """Load simple KEY=VALUE entries without overriding existing variables."""
    if not path.is_file():
        return
    for raw_line in path.read_text(encoding="utf-8-sig").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key, value = key.strip(), value.strip().strip("\"'")
        if key:
            os.environ.setdefault(key, value)


def configure_rate_limit(requests_per_second: float | None) -> None:
    """Set a global request cap shared by all FIRMS HTTP calls in this process."""
    global _MIN_INTERVAL_SECONDS
    if requests_per_second is None:
        _MIN_INTERVAL_SECONDS = 0.0
        return
    if requests_per_second <= 0:
        raise ValueError("requests_per_second must be positive")
    _MIN_INTERVAL_SECONDS = 1.0 / requests_per_second


def wait_for_rate_slot() -> None:
    """Simple process-wide rate limiter using monotonic time."""
    global _NEXT_ALLOWED_TS
    if _MIN_INTERVAL_SECONDS <= 0:
        return
    while True:
        with _RATE_LIMIT_LOCK:
            now = time.monotonic()
            if now >= _NEXT_ALLOWED_TS:
                _NEXT_ALLOWED_TS = now + _MIN_INTERVAL_SECONDS
                return
            sleep_for = _NEXT_ALLOWED_TS - now
        time.sleep(sleep_for)


def fetch_text(url: str, timeout: int = 30) -> str:
    wait_for_rate_slot()
    request = Request(url, headers={"User-Agent": "firms-nearby/1.0"})
    try:
        with urlopen(request, timeout=timeout) as response:
            return response.read().decode("utf-8-sig")
    except HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace").strip()
        raise FirmsError(f"FIRMS returned HTTP {exc.code}: {body or exc.reason}") from exc
    except URLError as exc:
        raise FirmsError(f"Could not contact FIRMS: {exc.reason}") from exc


def parse_csv(text: str) -> list[dict[str, str]]:
    stripped = text.strip()
    if not stripped:
        return []
    if stripped.lower().startswith(("invalid", "error")):
        raise FirmsError(stripped)
    return list(csv.DictReader(io.StringIO(stripped)))


def available_sources(map_key: str, target: date) -> list[str]:
    url = f"{BASE_URL}/data_availability/csv/{quote(map_key)}/ALL"
    rows = parse_csv(fetch_text(url))
    preferred = [
        "VIIRS_SNPP_NRT", "VIIRS_SNPP_SP",
        "VIIRS_NOAA20_NRT", "VIIRS_NOAA20_SP",
        "VIIRS_NOAA21_NRT",
    ]
    ranges = {row.get("data_id", ""): row for row in rows}
    result = []
    for source in preferred:
        row = ranges.get(source)
        if not row:
            continue
        try:
            if date.fromisoformat(row["min_date"]) <= target <= date.fromisoformat(row["max_date"]):
                result.append(source)
        except (KeyError, ValueError):
            continue
    if not result:
        raise FirmsError(f"No VIIRS dataset reports coverage for {target.isoformat()}")
    return result


def bounding_box(lat: float, lon: float, radius_km: float) -> tuple[float, float, float, float]:
    lat_delta = radius_km / 110.574
    cos_lat = max(abs(math.cos(math.radians(lat))), 1e-6)
    lon_delta = radius_km / (111.320 * cos_lat)
    return (
        max(-180.0, lon - lon_delta), max(-90.0, lat - lat_delta),
        min(180.0, lon + lon_delta), min(90.0, lat + lat_delta),
    )


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 6371.0088 * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def fetch_detections(map_key: str, sources: list[str], lat: float, lon: float,
                     target: date, radius_km: float) -> list[dict[str, str]]:
    west, south, east, north = bounding_box(lat, lon, radius_km)
    area = f"{west:.6f},{south:.6f},{east:.6f},{north:.6f}"
    detections: list[dict[str, str]] = []
    errors = []
    for source in sources:
        url = (f"{BASE_URL}/area/csv/{quote(map_key)}/{source}/{area}/1/"
               f"{target.isoformat()}")
        try:
            rows = parse_csv(fetch_text(url))
        except FirmsError as exc:
            errors.append(f"{source}: {exc}")
            continue
        for row in rows:
            try:
                distance = haversine_km(lat, lon, float(row["latitude"]), float(row["longitude"]))
            except (KeyError, ValueError):
                continue
            if distance <= radius_km and row.get("acq_date") == target.isoformat():
                row["distance_km"] = f"{distance:.3f}"
                row["source"] = source
                detections.append(row)
    if errors and not detections and len(errors) == len(sources):
        raise FirmsError("; ".join(errors))
    return detections


def infer_fire_type(rows: list[dict[str, str]]) -> str:
    """Conservative hotspot-pattern heuristic; not a land-use classification."""
    if not rows:
        return "wildfire"  # Keep the wider search when evidence is absent.
    distances = [float(row["distance_km"]) for row in rows]
    frp = sum(float(row.get("frp") or 0) for row in rows)
    nearby = sum(distance <= FARMING_RADIUS_KM for distance in distances)
    # Small, low-energy clusters close to the supplied point resemble field burns.
    return "farming" if nearby and max(distances) <= 3.0 and frp < 50.0 else "wildfire"


def write_output(path: Path, rows: list[dict[str, str]], lat: float, lon: float,
                 target: date, fire_type: str, radius_km: float) -> None:
    sensor_columns: list[str] = []
    for row in rows:
        for key in row:
            if key not in sensor_columns and key not in OUTPUT_COLUMNS:
                sensor_columns.append(key)
    fieldnames = OUTPUT_COLUMNS + sensor_columns
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in sorted(rows, key=lambda item: float(item["distance_km"])):
            writer.writerow({
                **row, "query_latitude": lat, "query_longitude": lon,
                "query_date": target.isoformat(), "fire_type": fire_type,
                "search_radius_km": radius_km,
            })


def cli() -> argparse.Namespace:
    load_dotenv()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("latitude", type=float)
    parser.add_argument("longitude", type=float)
    parser.add_argument("date", type=date.fromisoformat, help="UTC date (YYYY-MM-DD)")
    parser.add_argument("--map-key", default=os.getenv("FIRMS_MAP_KEY"), help="NASA FIRMS MAP_KEY (or set FIRMS_MAP_KEY)")
    parser.add_argument("--fire-type", choices=("auto", "farming", "wildfire"), default="auto")
    parser.add_argument("--radius-km", type=float, help="Override the selected radius")
    parser.add_argument("--output", type=Path, default=Path("firms_heat.csv"))
    args = parser.parse_args()
    if not -90 <= args.latitude <= 90 or not -180 <= args.longitude <= 180:
        parser.error("latitude/longitude is outside its valid range")
    if not args.map_key:
        parser.error("provide --map-key or set FIRMS_MAP_KEY")
    if args.radius_km is not None and args.radius_km <= 0:
        parser.error("--radius-km must be positive")
    return args


def main() -> int:
    args = cli()
    try:
        sources = available_sources(args.map_key, args.date)
        if args.radius_km:
            radius, fire_type = args.radius_km, args.fire_type
            rows = fetch_detections(args.map_key, sources, args.latitude, args.longitude, args.date, radius)
        elif args.fire_type == "auto":
            pilot = fetch_detections(args.map_key, sources, args.latitude, args.longitude, args.date, WILDFIRE_RADIUS_KM)
            fire_type = infer_fire_type(pilot)
            radius = FARMING_RADIUS_KM if fire_type == "farming" else WILDFIRE_RADIUS_KM
            rows = [row for row in pilot if float(row["distance_km"]) <= radius]
        else:
            fire_type = args.fire_type
            radius = FARMING_RADIUS_KM if fire_type == "farming" else WILDFIRE_RADIUS_KM
            rows = fetch_detections(args.map_key, sources, args.latitude, args.longitude, args.date, radius)
        write_output(args.output, rows, args.latitude, args.longitude, args.date, fire_type, radius)
        print(f"Wrote {len(rows)} detection(s) to {args.output} (type={fire_type}, radius={radius:g} km)")
        return 0
    except FirmsError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
