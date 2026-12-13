"""Collect, integrate and clean the Air4Thai station-day dataset."""

from __future__ import annotations

import argparse
from datetime import date, datetime, timedelta
import os
from pathlib import Path
from statistics import fmean

from dotenv import load_dotenv

from .core import KEY, ROOT, TZ, Stations, Store, batches, days, unique
from .dataset import build_dataset
from .eac4 import EAC4
from .firms import Firms
from .sources import HTTP, OpenMeteo, air4thai_hourly
from .tables import clean, integrate, partition

SOURCES = ("air4thai", "weather", "cams", "firms")


def collect(args, store: Store, requested: list[date]) -> None:
    station_book = Stations([s.strip().upper() for s in args.stations])
    http = HTTP()
    open_meteo = OpenMeteo(http, args.batch_size)
    cams = EAC4(args.cams_cache)
    firms = Firms(http, args.firms_cache)
    existing = {} if args.force else {
        (s, y): store.names(f"raw/{s}/{y}")
        for s in args.sources for y in {day.year for day in requested}
    }
    for batch in batches(requested, args.chunk_days):
        pending = {
            s: [d for d in batch if f"{d}.csv" not in existing.get((s, d.year), ())]
            for s in args.sources
        }
        active = sorted({d for values in pending.values() for d in values})
        if not active:
            continue
        calendar = {day: station_book.calendar(day) for day in active}
        membership = {day: station_book.sites(calendar[day], day) for day in active}
        for source, wanted in pending.items():
            if not wanted:
                continue
            subset = {day: membership[day] for day in wanted}
            print(f"{source}: {wanted[0]} to {wanted[-1]} ({len(wanted)} partitions)", flush=True)
            if source == "air4thai":
                needed = [day for day in wanted if day > station_book.last]
                live_sites = {s for day in needed for s in subset[day]}
                values = air4thai_hourly(http, needed[0], needed[-1], live_sites, args.batch_size) if live_sites else {}
                for day in wanted:
                    frame = calendar[day]
                    if day > station_book.last:
                        for site in subset[day]:
                            samples = values.get((site.api_station_id.lower(), day), [])
                            key = frame.station_id.eq(site.station_id)
                            frame.loc[key, "pm25_valid_hours"] = len(samples)
                            if len(samples) >= args.min_pm_hours:
                                frame.loc[key, "pm25_target"] = fmean(samples)
                                frame.loc[key, "target_status"] = "reported"
                            else:
                                frame.loc[key, "target_status"] = "api_insufficient_hours" if samples else "api_no_data"
                    unique(frame, ["station_id", "date"], source)
                    store.write(partition("raw", source, day), frame, args.force)
                continue
            if source == "firms":
                output = firms.fetch(wanted[0], wanted[-1], subset)
            elif source == "cams":
                output = cams.fetch(wanted[0], wanted[-1], subset)
            else:
                output = open_meteo.fetch(wanted[0], wanted[-1], subset)
            unique(output, KEY, source)
            for day in wanted:
                store.write(partition("raw", source, day), output[output.date.eq(str(day))], args.force)


def arguments():
    load_dotenv(ROOT / ".env")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", default=os.getenv("PIPELINE_STORE") or str(ROOT / "data"),
                        help="Local folder or gs://bucket/prefix")
    commands = parser.add_subparsers(dest="command", required=True)
    backfill = commands.add_parser("backfill", help="Download all sources for a historical date range")
    daily = commands.add_parser("daily", help="Refresh one Bangkok day, by default yesterday")
    for command in (backfill, daily):
        command.add_argument("--sources", nargs="+", choices=SOURCES, default=list(SOURCES))
        command.add_argument("--stations", nargs="+", default=[], help="Optional subset for a separate test store")
        command.add_argument("--chunk-days", type=int, default=14)
        command.add_argument("--batch-size", type=int, default=10)
        command.add_argument("--min-pm-hours", type=int, default=18)
        command.add_argument("--firms-cache", type=Path, default=ROOT / ".cache/firms")
        command.add_argument("--cams-cache", type=Path, default=ROOT / ".cache/cams-eac4")
        command.add_argument("--force", action="store_true")
    backfill.add_argument("--start", type=date.fromisoformat, required=True)
    backfill.add_argument("--end", type=date.fromisoformat, required=True)
    daily.add_argument("--date", type=date.fromisoformat)
    daily.add_argument("--skip-existing", action="store_true")
    for stage in ("integrate", "clean"):
        command = commands.add_parser(stage)
        command.add_argument("--start", type=date.fromisoformat, required=True)
        command.add_argument("--end", type=date.fromisoformat, required=True)
        command.add_argument("--skip-existing", action="store_true")
        if stage == "clean":
            command.add_argument("--min-co-observations", type=int, default=6)
    dataset = commands.add_parser("dataset", help="Build a forecasting CSV from cleaned partitions")
    dataset.add_argument("--start", type=date.fromisoformat, required=True)
    dataset.add_argument("--end", type=date.fromisoformat, required=True)
    dataset.add_argument("--output", type=Path, default=ROOT / "data" / "dataset" / "all_stations_daily.csv")
    dataset.add_argument("--workers", type=int, default=16, help="Parallel clean partition reads")
    args = parser.parse_args()
    if args.command == "daily":
        yesterday = datetime.now(TZ).date() - timedelta(days=1)
        args.start = args.end = args.date or yesterday
        args.force = args.force or not args.skip_existing
    if args.start > args.end:
        parser.error("--start must be on or before --end")
    if args.command in ("daily", "backfill"):
        if not 1 <= args.min_pm_hours <= 24 or args.chunk_days < 1 or args.batch_size < 1:
            parser.error("Use 1–24 min PM hours and positive chunk/batch sizes")
        if args.end >= datetime.now(TZ).date():
            parser.error("Ingestion expects completed calendar days in Asia/Bangkok")
    if args.command == "clean" and not 1 <= args.min_co_observations <= 8:
        parser.error("Use 1–8 minimum CAMS CO observations")
    if args.command == "dataset" and (args.workers < 1 or args.output.suffix.lower() != ".csv"):
        parser.error("Dataset requires positive workers and a .csv output path")
    return args


def main():
    args = arguments()
    store = Store(args.store)
    if args.command == "dataset":
        manifest = build_dataset(store, args.start, args.end, args.output, args.workers)
        print(f"dataset: wrote {manifest['rows']:,} rows from {manifest['stations']} stations to {args.output}")
        return
    requested = days(args.start, args.end)
    if args.command in ("backfill", "daily"):
        collect(args, store, requested)
        return
    for day in requested:
        destination = partition(args.command, "", day)
        if args.skip_existing and store.exists(destination):
            continue
        if args.command == "integrate":
            frame = integrate(store, day)
        else:
            frame = clean(store.read(partition("integrate", "", day)), args.min_co_observations)
        store.write(destination, frame, not args.skip_existing)
        print(f"{args.command}: {day} ({len(frame)} rows)", flush=True)


if __name__ == "__main__":
    main()
