from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd

from pipeline.core import Store
from pipeline.dataset import SOURCE_COLUMNS, build_dataset, build_features
from pipeline.tables import partition


def row(day, pm25, site="05T", **overrides):
    return {**dict.fromkeys(SOURCE_COLUMNS.values(), 10.0),
            "station_id": "05T", "site_id": site, "date": day,
            "pm25_target": pm25, **overrides}


class DatasetTests(unittest.TestCase):
    def test_features_use_calendar_days_and_reset_at_site_changes(self):
        frame, features = build_features(pd.DataFrame([
            row("2024-03-04", 40),
            row("2024-02-28", 10, temperature_2m_mean=20),
            row("2024-02-29", 20, temperature_2m_mean=np.nan, hotspot_count_2km=0),
            row("2024-03-01", 30, "05T_NEW", temperature_2m_mean=999),
            row("2024-03-02", 31),
        ]))
        self.assertEqual(frame.pm25.tolist(), [10, 20, 30, 31, 40])
        self.assertEqual(frame.segment_id.tolist(), [1, 1, 2, 3, 4])
        leap_day = frame.iloc[1]
        self.assertEqual(leap_day.pm25_lag_1, 10)
        self.assertEqual(leap_day.pm25_roll_mean_3d, 15)
        self.assertEqual(leap_day.temperature_avg, 20)
        self.assertTrue(leap_day.temperature_avg_imputed)
        self.assertEqual(leap_day.hotspot_present_2km, 0)
        self.assertTrue(np.isnan(leap_day.target_pm25_t1))
        self.assertEqual(frame.iloc[0].target_pm25_t1, 20)
        self.assertTrue(frame.iloc[2:].pm25_lag_1.isna().all())
        self.assertIn("aod550_mean_lag_7", features)
        self.assertNotIn("target_pm25_t1", features)

    def test_missing_pm25_is_never_imputed_and_long_gaps_reset_history(self):
        rows = [row(f"2024-01-0{i}", pm, co_mean_kgkg=co) for i, (pm, co) in enumerate(
            [(10, 1e-7), (np.nan, np.nan), (np.nan, np.nan), (np.nan, np.nan), (20, 2e-7)], 1
        )]
        frame, _ = build_features(pd.DataFrame(rows))
        self.assertEqual(frame.segment_id.tolist(), [1, 1, 1, 1, 2])
        self.assertTrue(frame.pm25.iloc[1:4].isna().all())
        self.assertTrue(frame.target_pm25_t1.isna().all())
        self.assertEqual(frame.iloc[1].co_mean_kgkg, 1e-7)
        self.assertTrue(pd.isna(frame.iloc[2].co_mean_kgkg))

    def test_dataset_reads_local_partitions_across_year_boundary(self):
        start, end = date(2024, 12, 31), date(2025, 1, 1)
        with TemporaryDirectory() as folder:
            store = Store(folder)
            for day, pm25 in ((start, 10), (end, 20)):
                store.write(partition("clean", "", day), pd.DataFrame([row(day.isoformat(), pm25)]), False)
            output = Path(folder) / "dataset.csv"
            manifest = build_dataset(store, start, end, output, workers=2)
            self.assertEqual(manifest["target_counts"]["target_pm25_t1"], 1)
            self.assertTrue(output.with_suffix(".manifest.json").is_file())
            frame = pd.read_csv(output)
            self.assertEqual(frame.date.tolist(), [str(start), str(end)])
            self.assertEqual(frame.station_id.tolist(), ["05T", "05T"])
            self.assertEqual(frame.iloc[0].target_pm25_t1, 20)

    def test_history_flags_match_previous_export(self):
        frame, _ = build_features(pd.DataFrame([row(f"2024-01-{i:02}", 10) for i in range(1, 16)]))
        self.assertEqual(frame.xgboost_history_valid.sum(), 1)
        self.assertEqual(frame.tft_history_valid.sum(), 2)
