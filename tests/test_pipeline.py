from datetime import date
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from google.api_core.exceptions import PreconditionFailed
import pandas as pd

from pipeline.core import KEY, Site, Stations, Store
from pipeline.firms import FIELDS, Firms, read_points
from pipeline.sources import air4thai_hourly
from pipeline.tables import clean, integrate, partition


class PipelineTests(unittest.TestCase):
    def test_both_unreliable_workbook_dates_are_blank(self):
        stations = Stations([])
        for day, status in ((date(2021, 6, 29), "date_missing_in_workbook"),
                            (date(2021, 6, 30), "date_duplicate_in_workbook")):
            frame = stations.calendar(day)
            self.assertEqual(len(frame), 77)
            self.assertTrue(frame["pm25_target"].eq("").all())
            self.assertTrue(frame["target_status"].eq(status).all())

    def test_air4thai_day_uses_hour_ending_at_next_midnight(self):
        day = date(2026, 12, 7)
        site = Site("05T", "05T", 13.66, 100.60, "05T")
        http = MagicMock()
        http.json.return_value = {"result": "OK", "stations": [{"stationID": "05t", "data": [
            {"DATETIMEDATA": "2026-12-07 00:00:00", "PM25": 40},
            {"DATETIMEDATA": "2026-12-07 01:00:00", "PM25": 15},
            {"DATETIMEDATA": "2026-12-07 02:00:00", "PM25": -999},
            {"DATETIMEDATA": "2026-12-08 00:00:00", "PM25": 25},
        ]}]}
        self.assertEqual(air4thai_hourly(http, day, day, {site}, 2), {("05t", day): [15, 25]})

    def test_integration_respects_site_and_clean_keeps_measured_zero(self):
        day = date(2025, 3, 15)
        anchor = pd.DataFrame([
            dict(station_id="05T", site_id="05T", date=str(day), latitude=13.66, longitude=100.60,
                 pm25_target=10, pm25_valid_hours=None),
            dict(station_id="71T", site_id="71T", date=str(day), latitude=13.69, longitude=102.51,
                 pm25_target=15, pm25_valid_hours=None),
        ])
        fires = pd.DataFrame([
            ["05T", "05T", str(day), "firms", "SNPP_SP", 2, 0, 0],
            ["71T", "old", str(day), "firms", "SNPP_SP", 2, 9, 10],
        ], columns=FIELDS)
        with tempfile.TemporaryDirectory() as folder:
            store = Store(folder)
            self.assertTrue(store.write(partition("raw", "air4thai", day), anchor, False))
            self.assertFalse(store.write(partition("raw", "air4thai", day), anchor, False))
            store.write(partition("raw", "firms", day), fires, False)
            result = clean(integrate(store, day)).set_index("station_id")
        self.assertEqual(result.loc["05T", "hotspot_count_20km"], 0)
        self.assertTrue(pd.isna(result.loc["71T", "hotspot_count_20km"]))
        self.assertTrue(result["target_available"].all())

    @patch("google.cloud.storage.Client")
    def test_gcs_upload_checks_object_generation(self, client):
        bucket = client.return_value.bucket.return_value
        blob = bucket.blob.return_value
        blob.generation = "19"
        store = Store("gs://test-bucket/test-prefix")
        day_table = pd.DataFrame([["05T", "05T", "2026-12-07"]], columns=KEY)
        self.assertTrue(store.write("raw/air4thai/2026/test.csv", day_table, False))
        bucket.blob.assert_called_with("test-prefix/raw/air4thai/2026/test.csv")
        self.assertEqual(blob.upload_from_string.call_args.kwargs["if_generation_match"], 0)
        self.assertTrue(store.write("raw/air4thai/2026/test.csv", day_table, True))
        self.assertEqual(blob.upload_from_string.call_args.kwargs["if_generation_match"], 19)
        blob.upload_from_string.side_effect = PreconditionFailed("concurrent upload")
        self.assertFalse(store.write("raw/air4thai/2026/test.csv", day_table, False))
        with self.assertRaises(PreconditionFailed):
            store.write("raw/air4thai/2026/test.csv", day_table, True)

    def test_firms_fetch_handles_mixed_empty_and_nonempty_api_csvs(self):
        day = date(2026, 4, 2)
        site = Site("05T", "05T", 13.66, 100.60, "05T")
        empty_csv = "latitude,longitude,acq_date,acq_time\n"
        nonempty_csv = "latitude,longitude,acq_date,acq_time\n13.66,100.60,2026-04-02,0630\n"
        firms = Firms(MagicMock(), Path("/tmp/unused-firms-cache"))
        firms.archive_year = MagicMock(return_value=(read_points(io.StringIO(empty_csv)), set()))
        firms.recent = MagicMock(return_value=(
            [read_points(io.StringIO(empty_csv)), read_points(io.StringIO(nonempty_csv))],
            {date(2026, 4, 1): {"SNPP_NRT"}, date(2026, 4, 2): {"SNPP_NRT"}},
        ))
        result = firms.fetch(day, day, {day: {site}})
        self.assertEqual(result.loc[0, "hotspot_count_2km"], 1)
        self.assertEqual(result.loc[0, "hotspot_count_20km"], 1)


if __name__ == "__main__":
    unittest.main()
