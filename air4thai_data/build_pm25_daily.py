#!/usr/bin/env python3
"""Reshape annual Air4Thai workbooks into a station-day target table."""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import date, datetime, timedelta
from pathlib import Path

from openpyxl import load_workbook

from map_stations import DATA_DIR, read_csv, station_key, write_csv

DAILY_FIELDS = (
    "station_id", "site_id", "date", "pm25_target", "target_status",
    "latitude", "longitude", "coordinate_status", "workbook", "sheet",
    "workbook_station_id", "excel_rows",
)
CONFLICT_FIELDS = (
    "date", "station_id", "workbook", "sheet", "excel_row", "workbook_station_id", "pm25_raw",
)


def pm25_value(value, workbook: str, row: int, station: str) -> int | float | None:
    if value is None or isinstance(value, str) and value.strip().lower() in {"n/a", ""}:
        return None
    if type(value) in {int, float}:
        return value
    raise ValueError(f"{workbook} row {row} {station}: unexpected PM2.5 cell {value!r}")


def read_workbook_days(path: Path, sheet_name: str) -> tuple[tuple, dict]:
    days = defaultdict(list)
    book = load_workbook(path, read_only=True, data_only=True)
    try:
        rows = iter(book[sheet_name].values)
        header = next(rows, ())
        if not header or str(header[0]).strip().lower() != "date":
            raise ValueError(f"{path.name}: expected Date in A1")
        for row_number, row in enumerate(rows, 2):
            observed = row[0]
            if observed is None:
                if any(type(value) in {int, float} for value in row[1:]):
                    raise ValueError(f"{path.name} row {row_number}: measurements without a date")
                continue
            if isinstance(observed, str) and observed.strip().lower().startswith(("หมายเหตุ", "n/a")):
                continue
            if isinstance(observed, datetime):
                observed = observed.date()
            if not isinstance(observed, date) or observed.year != int(path.stem):
                raise ValueError(f"{path.name} row {row_number}: unexpected date {observed!r}")
            days[observed].append((row_number, row))
    finally:
        book.close()
    if not days:
        raise ValueError(f"{path.name}: no dated PM2.5 rows")
    return header, days


def workbook_daily(path: Path, metadata: list[dict], conflicts: list[dict]):
    sheet_names = {row["sheet"] for row in metadata}
    if len(sheet_names) != 1:
        raise ValueError(f"{path.name}: expected one PM2.5 sheet in station mapping")
    sheet = next(iter(sheet_names))
    header, days = read_workbook_days(path, sheet)
    records = {station_key(row["workbook_station_id"]): row for row in metadata}
    named_columns = [(station_key(str(value)), i) for i, value in enumerate(header[1:], 1) if value is not None]
    columns = dict(named_columns)
    if records.keys() != columns.keys() or len(records) != len(metadata) or len(columns) != len(named_columns):
        raise ValueError(f"{path.name}: workbook headers differ from station mapping")

    by_station = defaultdict(list)
    for key, row in records.items():
        by_station[row["station_id"]].append((columns[key], row))

    first = min(days)
    for offset in range((max(days) - first).days + 1):
        day = first + timedelta(days=offset)
        excel_rows = days.get(day, [])
        for station_id, station_columns in by_station.items():
            values_by_row = []
            for row_number, cells in excel_rows:
                values = []
                for col, meta in station_columns:
                    value = pm25_value(cells[col], path.name, row_number, meta["workbook_station_id"])
                    if value is not None:
                        values.append((meta["site_id"], value))
                if len(values) > 1:
                    raise ValueError(f"{path.name} row {row_number}: overlapping sites for {station_id}")
                values_by_row.append(values[0] if values else (None, None))

            candidate_sites = {meta["site_id"] for _, meta in station_columns}
            site_id = next(iter(candidate_sites)) if len(candidate_sites) == 1 else None
            target = None
            if not excel_rows:
                target_status = "date_missing_in_workbook"
            elif len(excel_rows) > 1:
                target_status = "date_duplicate_in_workbook"
                for row_number, cells in excel_rows:
                    for col, meta in station_columns:
                        conflicts.append({
                            "date": day, "station_id": station_id, "workbook": path.name,
                            "sheet": sheet, "excel_row": row_number,
                            "workbook_station_id": meta["workbook_station_id"], "pm25_raw": cells[col],
                        })
            elif values_by_row[0][1] is not None:
                site_id, target = values_by_row[0]
                target_status = "reported"
            else:
                target_status = "missing"

            matching = [meta for _, meta in station_columns if meta["site_id"] == site_id]
            location = matching[0] if matching else {}
            yield {
                "station_id": station_id, "site_id": site_id, "date": day,
                "pm25_target": target, "target_status": target_status,
                "latitude": location.get("latitude"), "longitude": location.get("longitude"),
                "coordinate_status": location.get("status"),
                "workbook": path.name, "sheet": sheet,
                "workbook_station_id": location.get("workbook_station_id"),
                "excel_rows": ",".join(str(n) for n, _ in excel_rows),
            }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workbooks", type=Path, default=DATA_DIR.parent / "Air4Thai")
    parser.add_argument("--mapping", type=Path, default=DATA_DIR / "derived/station_mapping_by_year.csv")
    parser.add_argument("--output-dir", type=Path, default=DATA_DIR / "derived")
    args = parser.parse_args()

    by_workbook = defaultdict(list)
    for row in read_csv(args.mapping):
        by_workbook[row["workbook"]].append(row)
    if not by_workbook:
        parser.error(f"No station mappings in {args.mapping}")
    actual = {path.name for path in args.workbooks.glob("*.xlsx") if path.stem.isdigit()}
    if actual != by_workbook.keys():
        parser.error("Annual workbooks differ from station mapping. Rebuild the mapping first.")

    conflicts = []
    daily = (
        row for name, metadata in sorted(by_workbook.items())
        for row in workbook_daily(args.workbooks / name, metadata, conflicts)
    )
    write_csv(args.output_dir / "pm25_station_daily.csv", DAILY_FIELDS, daily)
    write_csv(args.output_dir / "pm25_source_conflicts.csv", CONFLICT_FIELDS, conflicts)


if __name__ == "__main__":
    main()
