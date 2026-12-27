import json

import numpy as np
import pandas as pd
import pytest

from feature_relationships.src.fourier import (
    FOURIER_NAMES,
    NEW_NAMES,
    SPECTRAL_NAMES,
    ValidationError,
    artifact_uris,
    destination_matches_intent,
    make_fourier_features,
    make_manifest,
    make_spectral_features,
    upload_verified_bundle,
    validate_preservation,
    validate_source_destination,
    write_create_only,
)


def panel(dates, station="s1", segment="g1", values=None):
    values = values or {}
    frame = pd.DataFrame({
        "station_id": station,
        "site_id": "site-1",
        "segment_id": segment,
        "date": pd.to_datetime(dates).strftime("%Y-%m-%d"),
    })
    for name in ("pm25", "wind_speed_avg", "rainfall", "hotspot_count_20km", "co_mean_kgkg", "aod550_mean"):
        frame[name] = values.get(name, np.arange(len(frame), dtype=float))
    return frame


def test_generates_ten_fourier_features_using_source_phase_conventions():
    frame = panel(["2020-01-06", "2021-01-01", "2021-01-05"])
    got = make_fourier_features(frame)
    assert len(FOURIER_NAMES) == 10
    assert list(got.columns) == list(FOURIER_NAMES)
    # Monday is phase zero; annual day-of-year begins at zero, leap year length=366.
    assert got.loc[0, "fourier_weekly_sin_2"] == pytest.approx(0.0, abs=1e-14)
    assert got.loc[0, "fourier_weekly_cos_2"] == pytest.approx(1.0)
    assert got.loc[1, "fourier_annual_cos_2"] == pytest.approx(1.0)
    assert got.loc[2, "fourier_weekly_sin_2"] == pytest.approx(np.sin(2 * 2 * np.pi / 7))


def test_spectral_features_cover_six_variables_two_windows_and_six_metrics():
    frame = panel(pd.date_range("2020-01-01", periods=60))
    got, coverage = make_spectral_features(frame)
    assert len(SPECTRAL_NAMES) == 72
    assert list(got.columns) == list(SPECTRAL_NAMES)
    assert len(coverage) == 72
    assert got.filter(like="fft_28d").notna().sum().sum() > 0


def test_constant_signal_has_only_zero_total_power():
    values = {name: np.full(40, 4.0) for name in ("pm25", "wind_speed_avg", "rainfall", "hotspot_count_20km", "co_mean_kgkg", "aod550_mean")}
    got, _ = make_spectral_features(panel(pd.date_range("2020-01-01", periods=40), values=values))
    for variable in values:
        assert got.loc[27, f"{variable}_fft_28d_total_power"] == 0
        for metric in ("dominant_period", "high_freq_power_ratio", "mid_freq_power_ratio", "low_freq_power_ratio", "spectral_entropy"):
            assert pd.isna(got.loc[27, f"{variable}_fft_28d_{metric}"])


def test_spectral_peak_band_normalization_and_power_are_finite():
    n = 56
    signal = np.sin(2 * np.pi * np.arange(n) / 7)
    values = {name: signal for name in ("pm25", "wind_speed_avg", "rainfall", "hotspot_count_20km", "co_mean_kgkg", "aod550_mean")}
    got, _ = make_spectral_features(panel(pd.date_range("2022-01-01", periods=n), values=values))
    row = got.iloc[-1]
    assert row.pm25_fft_56d_dominant_period == pytest.approx(7.0)
    assert row.pm25_fft_56d_total_power > 0
    assert row.pm25_fft_56d_mid_freq_power_ratio > 0
    assert row[[f"pm25_fft_56d_{m}" for m in ("high_freq_power_ratio", "mid_freq_power_ratio", "low_freq_power_ratio")]].sum() == pytest.approx(1.0)
    assert 0 <= row.pm25_fft_56d_spectral_entropy <= 1


def test_windows_do_not_cross_station_segment_or_missing_calendar_dates():
    dates = pd.date_range("2020-01-01", periods=70)
    left = panel(dates, station="s1", segment="a")
    right = panel(dates, station="s2", segment="b", values={name: np.full(70, 2.) for name in ("pm25", "wind_speed_avg", "rainfall", "hotspot_count_20km", "co_mean_kgkg", "aod550_mean")})
    merged = pd.concat([left, right], ignore_index=True)
    got, _ = make_spectral_features(merged)
    assert got.iloc[55].pm25_fft_56d_total_power > 0
    assert got.iloc[70 + 55].pm25_fft_56d_total_power == 0
    assert pd.isna(got.iloc[70 + 55].pm25_fft_56d_dominant_period)

    gap = panel(list(dates[:35]) + list(dates[36:]))
    gap_got, _ = make_spectral_features(gap)
    # No 28-day window ending on the first day after the gap may bridge the missing date.
    assert pd.isna(gap_got.iloc[35].pm25_fft_28d_total_power)


def test_spectral_features_are_causally_prefix_invariant():
    dates = pd.date_range("2021-01-01", periods=80)
    base = panel(dates)
    prefix_features, _ = make_spectral_features(base.iloc[:60].copy())
    changed = base.copy()
    changed.loc[60:, list(base.columns[4:])] = 1e9
    changed_features, _ = make_spectral_features(changed)
    pd.testing.assert_frame_equal(prefix_features, changed_features.iloc[:60].reset_index(drop=True), check_exact=True)


def test_preservation_checks_exact_original_string_values_and_feature_count():
    original = pd.DataFrame({"station_id": ["001", "002"], "date": ["2020-01-01", "2020-01-02"], "pm25": ["1.2300", ""]})
    extended = original.copy()
    extended[list(NEW_NAMES)] = ""
    result = validate_preservation(original, extended)
    assert result["original_values_changed"] == 0
    bad = extended.copy()
    bad.loc[0, "pm25"] = "1.23"
    with pytest.raises(ValidationError):
        validate_preservation(original, bad)


def test_manifest_keeps_baseline_subset_and_adds_82_features():
    original = {"features": ["a", "b"], "rows": 9, "nested": {"safe": True}}
    manifest = make_manifest(original, "src", 7, "abc", "dst", None, "def", "cfg")
    assert manifest["features"] == ["a", "b"] + list(NEW_NAMES)
    assert manifest["original_feature_subset"] == ["a", "b"]
    assert manifest["added_feature_count"] == 82
    assert original == {"features": ["a", "b"], "rows": 9, "nested": {"safe": True}}


def test_source_destination_isolation_rejects_identical_and_v1_prefix_paths():
    with pytest.raises(ValueError):
        validate_source_destination("gs://bucket/air4thai-v1/dataset/data.csv", "gs://bucket/air4thai-v1/dataset/data.csv")
    with pytest.raises(ValueError):
        validate_source_destination("gs://bucket/air4thai-v1/dataset/data.csv", "gs://bucket/air4thai-v1/other/data.csv")
    validate_source_destination("gs://bucket/air4thai-v1/dataset/data.csv", "gs://bucket/air4thai-v1/dataset/data_v2.csv", allow_source_prefix_write=True)
    validate_source_destination("gs://bucket/air4thai-v1/dataset/data.csv", "gs://bucket/air4thai-v2-fourier/dataset/data.csv")


def test_v2_artifact_names_do_not_collide_with_original_manifest_or_markers():
    uris = artifact_uris("gs://bucket/air4thai-v1/dataset/all_stations_daily_v2.csv")
    assert uris["manifest"] == "gs://bucket/air4thai-v1/dataset/manifest_v2.json"
    assert uris["calendar"].endswith("fourier_calendar_v2.parquet")
    assert uris["success"].endswith("_SUCCESS_v2")


def test_gcs_upload_uses_create_only_generation_precondition(monkeypatch, tmp_path):
    import google.cloud.storage

    credential_file = tmp_path / "credentials.json"
    credential_file.write_text("{}", encoding="utf-8")
    monkeypatch.setenv("GOOGLE_APPLICATION_CREDENTIALS", str(credential_file))
    calls = {}

    class Blob:
        generation = 11

        def upload_from_string(self, data, content_type, if_generation_match):
            calls.update(data=data, content_type=content_type, precondition=if_generation_match)

    class Bucket:
        def blob(self, name):
            calls["object"] = name
            return Blob()

    class Client:
        def bucket(self, name):
            calls["bucket"] = name
            return Bucket()

    monkeypatch.setattr(google.cloud.storage, "Client", Client)
    generation = write_create_only("gs://bucket/dest/data.csv", b"csv", "text/csv")
    assert generation == 11
    assert calls == {"bucket": "bucket", "object": "dest/data.csv", "data": b"csv", "content_type": "text/csv", "precondition": 0}


def test_partial_publish_never_writes_success_marker_and_collision_aborts():
    written = []

    def fail_second(uri, data, content_type, generations):
        if uri.endswith("second"):
            raise FileExistsError(uri)
        written.append(uri)

    objects = {"gs://bucket/features/first": (b"1", "application/octet-stream"),
               "gs://bucket/features/second": (b"2", "application/octet-stream")}
    with pytest.raises(FileExistsError):
        upload_verified_bundle(objects, "gs://bucket/_SUCCESS", lambda: b"verified", uploader=fail_second)
    assert written == ["gs://bucket/features/first"]
    assert "gs://bucket/_SUCCESS" not in written


def test_verified_publish_bundle_writes_success_only_after_verification():
    written = []

    def fake_upload(uri, data, content_type, generations):
        written.append((uri, data, content_type))

    upload_verified_bundle({"dataset": (b"csv", "text/csv")}, "_SUCCESS", lambda: b"verified", uploader=fake_upload)
    assert written[-1] == ("_SUCCESS", b"verified", "application/json")


def test_matching_destination_snapshot_is_idempotent_but_conflicts_are_not():
    from feature_relationships.src.fourier import sha256

    csv = b"expected dataset"
    manifest = {"source_dataset_fingerprint": "source", "configuration_hash": "cfg",
                "destination_dataset_fingerprint": sha256(csv), "features": ["a", "new"]}
    assert destination_matches_intent(csv, manifest, "source", "cfg", sha256(csv), ["a", "new"])
    assert not destination_matches_intent(csv, manifest, "different source", "cfg", sha256(csv), ["a", "new"])
    assert not destination_matches_intent(csv, manifest, "source", "changed cfg", sha256(csv), ["a", "new"])
