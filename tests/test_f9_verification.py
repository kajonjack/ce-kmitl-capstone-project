import hashlib
import io
import json
from unittest.mock import Mock

import pytest

from pm25_relationship import loader


def sha(data):
    return hashlib.sha256(data).hexdigest()


@pytest.fixture
def publication(monkeypatch):
    csv = b"date,station_id\n2024-01-01,001\n"
    manifest = json.dumps({"destination_dataset_uri": "gs://bucket/data",
                           "destination_dataset_generation": 112,
                           "destination_dataset_fingerprint": sha(csv)}).encode()
    marker = {"destination_generation": 112, "dataset_fingerprint": sha(csv),
              "manifest_fingerprint": sha(manifest)}
    objects = {}
    for name, generation, data in [("data", 112, csv), ("manifest", 223, manifest),
                                   ("_SUCCESS_v2", 334, json.dumps(marker).encode())]:
        obj = Mock(spec=["generation", "size", "open", "download_as_bytes"])
        obj.generation = generation
        obj.size = len(data)
        obj.download_as_bytes.return_value = data
        obj.open.return_value = io.BytesIO(data)
        objects[name] = obj
    client = Mock(spec=["bucket"])
    client.bucket.return_value.get_blob.side_effect = objects.get
    monkeypatch.setattr(loader, "_storage_client", lambda: client)
    return marker, objects


def inspect(pin="223", verify=True):
    return loader.source_metadata("gs://bucket/data", "gs://bucket/manifest",
                                  "gs://bucket/_SUCCESS_v2", pin, verify_checksum=verify)


def test_f9_pinned_manifest_and_csv(publication):
    marker, objects = publication
    assert inspect(verify=False)["status"] == "VERIFIED_METADATA_ONLY"
    objects["data"].open.assert_not_called()
    result = inspect()
    assert result["status"] == "VERIFIED_SOURCE"
    assert result["sha256"] == marker["dataset_fingerprint"]
    assert objects["data"].open.call_args.kwargs["if_generation_match"] == 112
    assert objects["manifest"].download_as_bytes.call_args.kwargs["if_generation_match"] == 223


@pytest.mark.parametrize("pin,changes", [
    (None, {}), ("224", {}), ("223", {"manifest_generation": 224}),
    ("223", {"destination_generation": 1112, "unrelated": 112}),
    ("223", {"manifest_fingerprint": "0" * 64}),
    ("223", {"dataset_fingerprint": "0" * 64}),
])
def test_block_before_csv_if_evidence_conflicts(publication, pin, changes):
    marker, objects = publication
    objects["_SUCCESS_v2"].download_as_bytes.return_value = json.dumps(marker | changes).encode()
    assert inspect(pin)["status"] == "BLOCKED_UNVERIFIED_SOURCE"
    objects["data"].open.assert_not_called()


def test_corrupt_csv_is_blocked_before_parsing(publication):
    _, objects = publication
    objects["data"].open.return_value = io.BytesIO(b"x" * objects["data"].size)
    assert inspect()["status"] == "BLOCKED_UNVERIFIED_SOURCE"


def test_analysis_cache_revalidates_marker_and_recovers_from_corruption(publication, tmp_path):
    marker, objects = publication
    args = ("gs://bucket/data", "gs://bucket/manifest", "gs://bucket/_SUCCESS_v2", "223")
    first = loader.load_analysis_view(*args, cache_dir=tmp_path)
    assert first.metadata["cache"] == "miss"
    second = loader.load_analysis_view(*args, cache_dir=tmp_path)
    assert second.metadata["cache"] == "hit"
    assert first.frame.equals(second.frame)
    objects["data"].open.assert_called_once()
    next(tmp_path.glob("*.parquet")).write_bytes(b"corrupt")
    objects["data"].open.return_value = io.BytesIO(objects["data"].download_as_bytes.return_value)
    assert loader.load_analysis_view(*args, cache_dir=tmp_path).metadata["cache"] == "miss"
    objects["_SUCCESS_v2"].download_as_bytes.return_value = json.dumps(marker | {"destination_generation": 115}).encode()
    assert loader.load_analysis_view(*args, cache_dir=tmp_path).status == "BLOCKED_UNVERIFIED_SOURCE"


def test_generation_change_during_read_is_blocked(publication):
    _, objects = publication

    def replace_manifest(*args, **kwargs):
        objects["manifest"].generation = 224
        return io.BytesIO(objects["data"].download_as_bytes.return_value)

    objects["data"].open.side_effect = replace_manifest
    assert inspect()["status"] == "BLOCKED_UNVERIFIED_SOURCE"
