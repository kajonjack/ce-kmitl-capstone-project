#!/usr/bin/env python3
"""Map Air4Thai PM2.5 workbook columns to their monitoring sites."""

from __future__ import annotations

import argparse
import csv
from collections.abc import Iterable
from datetime import datetime
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from zoneinfo import ZoneInfo

import requests
from openpyxl import load_workbook

DATA_DIR = Path(__file__).resolve().parent
API_URL = "https://air4thai.pcd.go.th/services/getNewAQI_JSON.php"
LOOKUP_PATH = DATA_DIR / "reference" / "air4thai_station_lookup.csv"
LOOKUP_FIELDS = (
    "station_id", "station_name", "area", "latitude", "longitude",
    "station_type", "coordinate_source", "retrieved_at",
)
MAPPING_FIELDS = (
    "year", "workbook", "sheet", "workbook_station_id", "station_id", "site_id",
    "excel_station_name", "excel_site_name", "api_station_id", "api_station_name",
    "latitude", "longitude", "status", "coordinate_source", "mapping_evidence",
)


def station_key(value: str) -> str:
    return re.sub(r"\s+", "", value).upper()


def coordinates(latitude, longitude) -> tuple[float | None, float | None]:
    try:
        lat, lon = float(latitude), float(longitude)
    except (TypeError, ValueError):
        return None, None
    return (lat, lon) if 5 <= lat <= 21 and 97 <= lon <= 106 else (None, None)


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def write_csv(path: Path, fields: tuple[str, ...], rows: Iterable[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    file = NamedTemporaryFile(
        mode="w", encoding="utf-8-sig", newline="", dir=path.parent, delete=False,
    )
    temporary = Path(file.name)
    try:
        with file:
            writer = csv.DictWriter(file, fieldnames=fields, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def fetch_lookup(ca_bundle: Path | None) -> list[dict]:
    options = {"verify": str(ca_bundle)} if ca_bundle else {}
    response = requests.get(API_URL, timeout=60, **options)
    response.raise_for_status()
    stations = response.json()["stations"]
    retrieved_at = datetime.now(ZoneInfo("Asia/Bangkok")).isoformat(timespec="seconds")
    rows = []
    for station in stations:
        lat, lon = coordinates(station.get("lat"), station.get("long"))
        rows.append({
            "station_id": station_key(station["stationID"]),
            "station_name": station.get("nameTH"),
            "area": station.get("areaTH"),
            "latitude": lat,
            "longitude": lon,
            "station_type": station.get("stationType"),
            "coordinate_source": API_URL,
            "retrieved_at": retrieved_at,
        })
    return sorted(rows, key=lambda row: row["station_id"])


def workbook_stations(path: Path) -> list[dict]:
    workbook = load_workbook(path, read_only=True, data_only=True)
    try:
        sheet = next(
            (sheet for sheet in workbook if sheet.title.casefold() in {"pm2.5", "data"}), None,
        )
        if sheet is None:
            raise ValueError(f"{path.name}: missing PM2.5 or DATA sheet")
        header = next(sheet.values, ())
        if not header or str(header[0]).strip().casefold() != "date":
            raise ValueError(f"{path.name}: expected Date in A1")
        ids = [str(value).strip() for value in header[1:] if value is not None]
        if not ids or len({station_key(value) for value in ids}) != len(ids):
            raise ValueError(f"{path.name}: expected unique station columns")

        details = {}
        for metadata_sheet in workbook:
            if metadata_sheet is sheet:
                continue
            rows = iter(metadata_sheet.values)
            for row in rows:
                columns = {str(value).strip(): index for index, value in enumerate(row)}
                id_column = columns.get("รหัสสถานี", columns.get("ID"))
                if id_column is not None and "รายละเอียดจุดติดตั้งสถานี" in columns:
                    break
            else:
                continue
            for row in rows:
                value = row[id_column]
                if value is None:
                    continue
                key = station_key(str(value))
                name = row[columns["ชื่อสถานี"]]
                site = row[columns["รายละเอียดจุดติดตั้งสถานี"]]
                details[key] = (str(name or "").strip(), str(site or "").strip())

        result = []
        for value in ids:
            key = station_key(value)
            name, site = details.get(key, details.get(key.removesuffix("(ใหม่)"), ("", "")))
            result.append({
                "year": int(path.stem), "workbook": path.name, "sheet": sheet.title,
                "workbook_station_id": value, "excel_station_name": name, "excel_site_name": site,
            })
        return result
    finally:
        workbook.close()


def map_stations(workbook_rows: list[dict], lookup: list[dict], rules: list[dict]) -> list[dict]:
    by_id = {station_key(row["station_id"]): row for row in lookup}
    if not by_id or "" in by_id or len(by_id) != len(lookup):
        raise ValueError("Air4Thai lookup requires unique, nonempty station IDs")
    by_year_and_id = {}
    for rule in rules:
        for year in range(int(rule["first_year"]), int(rule["last_year"]) + 1):
            key = year, station_key(rule["workbook_station_id"])
            if key in by_year_and_id:
                raise ValueError(f"Overlapping station mapping rules for {key}")
            by_year_and_id[key] = rule

    result = []
    for row in workbook_rows:
        key = station_key(row["workbook_station_id"])
        rule = by_year_and_id.get((row["year"], key), {})
        station_id = rule.get("station_id", key)
        api_id = rule.get("api_station_id", key)
        station = by_id.get(api_id, {})
        if api_id:
            lat, lon = coordinates(station.get("latitude"), station.get("longitude"))
            source = station.get("coordinate_source", "")
            status = (rule.get("coordinate_status") or "current_api") if station else "missing_from_api"
            if station and lat is None:
                status = "invalid_coordinates"
        else:
            lat, lon = coordinates(rule["latitude"], rule["longitude"])
            if lat is None and (rule["latitude"] or rule["longitude"]):
                raise ValueError(f"Invalid historical coordinates for {row['year']} {key}")
            source = rule["evidence"] if lat is not None else ""
            status = "historical_reference" if lat is not None else "historical_location_unresolved"
        result.append({
            **row, "station_id": station_id, "site_id": rule.get("site_id", station_id),
            "api_station_id": station.get("station_id", ""),
            "api_station_name": station.get("station_name", ""),
            "latitude": lat, "longitude": lon, "status": status,
            "coordinate_source": source, "mapping_evidence": rule.get("evidence", ""),
        })
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workbooks", type=Path, default=DATA_DIR.parent / "Air4Thai")
    parser.add_argument("--output-dir", type=Path, default=DATA_DIR)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--refresh", action="store_true", help="Refresh the lookup from Air4Thai")
    inputs.add_argument("--ca-bundle", type=Path, help="Refresh Air4Thai using a custom HTTPS CA bundle")
    inputs.add_argument("--lookup", type=Path, help="Use a different Air4Thai lookup CSV")
    args = parser.parse_args()

    files = sorted(path for path in args.workbooks.glob("*.xlsx") if re.fullmatch(r"\d{4}", path.stem))
    if not files:
        parser.error(f"No annual Air4Thai Excel files in {args.workbooks}")
    workbook_rows = [row for path in files for row in workbook_stations(path)]
    lookup_path = args.lookup or LOOKUP_PATH
    use_saved_lookup = args.lookup or (LOOKUP_PATH.exists() and not args.refresh and not args.ca_bundle)
    if use_saved_lookup:
        lookup = read_csv(lookup_path)
    else:
        lookup = fetch_lookup(args.ca_bundle)
    rules = read_csv(DATA_DIR / "reference" / "station_location_rules.csv")
    mapped = map_stations(workbook_rows, lookup, rules)
    unresolved = [row for row in mapped if row["latitude"] is None]

    write_csv(args.output_dir / "reference" / "air4thai_station_lookup.csv", LOOKUP_FIELDS, lookup)
    write_csv(args.output_dir / "derived" / "station_mapping_by_year.csv", MAPPING_FIELDS, mapped)
    write_csv(args.output_dir / "derived" / "station_mapping_unresolved.csv", MAPPING_FIELDS, unresolved)
    print(f"{len(files)} workbooks, {len(lookup)} API stations, "
          f"{len(mapped) - len(unresolved)}/{len(mapped)} workbook station columns mapped")


if __name__ == "__main__":
    main()
