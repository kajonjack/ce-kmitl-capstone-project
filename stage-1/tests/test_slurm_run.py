"""Exercise the real Stage 1 registry, partitions and reports with tiny CPU stand-ins."""
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from stage1 import cli, workflow
from stage1.checkpoint import StopRequested
from pm25_relationship import loader


class FakeModel:
    def __init__(self, outputs=1, **kwargs):
        self.outputs = outputs

    def fit(self, x, y, **kwargs):
        self.outputs = y.shape[1]

    def predict(self, x):
        return np.ones(len(x)) if self.outputs == 1 else np.ones((len(x), self.outputs))


@pytest.fixture
def study(monkeypatch):
    config = cli.load_config(str(HERE / "stage1_config.json"))
    config["minimum_partition_train_samples"] = 4
    config["regional_policy"]["regions"] = 2
    config["uncertainty"]["replicates"] = 1
    config["folds"] = {f: ["2020-01-01", "2020-02-14", "2020-02-15", "2020-02-26"]
                       for f in config["folds"]}
    data = pd.concat([pd.DataFrame({
        "station_id": station, "site_id": "a", "segment_id": "s", "lat": lat, "long": 100.,
        "date": pd.date_range("2020-01-01", periods=57), "pm25": 10.,
        **{f"target_pm25_t{h}": float(h) for h in range(1, 8)},
    }) for station, lat in [("sta", 13.), ("stb", 13.1)]], ignore_index=True)
    source = SimpleNamespace(frame=data, status="VERIFIED_SOURCE", manifest={},
                             metadata={}, fingerprint="synthetic")
    monkeypatch.setattr(loader, "load_analysis_view", lambda *a, **kw: source)
    monkeypatch.setattr(workflow, "_features", lambda *a: ["pm25"])
    monkeypatch.setattr(workflow, "sys_platform_windows", lambda: False)
    monkeypatch.setattr(workflow, "fit_tree", lambda *a, **kw: (FakeModel(), None, {}))
    monkeypatch.setattr(workflow, "fit_sequence", lambda *a, **kw:
                        (FakeModel(1 if a[2].ndim == 1 or kw.get("selected_horizon") is not None else 7),
                         None, {"epochs_ran": 1}))
    monkeypatch.setattr(workflow, "predict_sequence", lambda model, x, **kw: model.predict(x))
    monkeypatch.setitem(sys.modules, "xgboost", SimpleNamespace(XGBRegressor=FakeModel))
    return config


def test_full_study(study, tmp_path, monkeypatch):
    monkeypatch.setattr(workflow, "CONTRASTS", {"dataset_scope": [("A01", "D03")]})
    result = workflow.run(study, str(tmp_path))
    assert result["status"] == "COMPLETE", (tmp_path / "failures.json").read_text()
    assert result["canonical_fold_pairs_completed"] == 92
    assert result["canonical_fit_partitions_completed"] == (23 + 6) * 4
    assert pd.read_csv(tmp_path / "run_index.csv").status.value_counts().to_dict() == {
        "COMPLETED": 92, "REUSED": 48}
    assert len(pd.read_csv(tmp_path / "paired_contrasts.csv")) == 4 * 7
    assert len(pd.read_csv(tmp_path / "metrics_fold_horizon.csv")) == 92 * 7
    assert pd.read_csv(tmp_path / "fit_index.csv").fit_count.sum() == (26 * 7 + 3) * 4


def test_stop_resume_and_repair(study, tmp_path, monkeypatch):
    monkeypatch.setattr("stage1.checkpoint.metadata.version", lambda name: "1.0")
    marker = tmp_path / ".stop"
    monkeypatch.setenv("STAGE1_STOP_FILE", str(marker))
    calls = []

    def fit(*args, **kwargs):
        calls.append(1)
        if len(calls) == 3:
            marker.touch()
        return FakeModel(), None, {}

    monkeypatch.setattr(workflow, "fit_tree", fit)
    def train():
        return workflow.run(study, str(tmp_path), experiments=["D03"], folds=["F1"], resume=True)

    with pytest.raises(StopRequested):
        train()
    assert len(calls) == 3
    marker.unlink()
    assert train()["status"] == "COMPLETE"
    assert len(calls) == 14
    assert train()["status"] == "COMPLETE"
    assert len(calls) == 14
    next(tmp_path.rglob("h2.bin")).write_bytes(b"corrupted")
    assert train()["status"] == "COMPLETE"
    assert len(calls) == 15
    study["seed"] += 1
    with pytest.raises(RuntimeError, match="identity changed"):
        train()
    monkeypatch.delenv("STAGE1_STOP_FILE")
    assert train()["status"] == "COMPLETE"
    assert len(calls) == 29


def test_stop_status(monkeypatch):
    monkeypatch.setattr(cli, "model_capabilities", lambda: {})
    monkeypatch.setattr(cli, "gcs_preflight", lambda _: {"status": "OBJECTS_PRESENT"})
    def stop(*args, **kwargs):
        raise StopRequested
    monkeypatch.setattr(workflow, "run", stop)
    assert cli.main(["run", "--config", str(HERE / "stage1_config.json"), "--resume"]) == 75
