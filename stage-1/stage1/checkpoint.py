"""Durable predictions for individual direct fits. Never deserialize a model to resume."""
from __future__ import annotations

import hashlib
from importlib import metadata
import json
import os
from pathlib import Path

import numpy as np


class StopRequested(Exception):
    pass


def check_stop():
    marker = os.environ.get("STAGE1_STOP_FILE")
    if marker and Path(marker).exists():
        raise StopRequested


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path: Path, payload: dict):
    temp = path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    temp.replace(path)


def verify_slurm_run(output: Path, source: str, config: dict, code: dict):
    """Fail before overwriting results if a successor picked up another environment."""
    if not os.environ.get("STAGE1_STOP_FILE"):
        return
    packages = ("numpy", "pandas", "scikit-learn", "torch", "xgboost", "lightgbm", "pytorch-forecasting")
    identity = {"source": source, "config": config, "code": code,
                "versions": {name: metadata.version(name) for name in packages}}
    marker = output / "slurm_identity.json"
    if marker.is_file():
        if json.loads(marker.read_text(encoding="utf-8")) != identity:
            raise RuntimeError("Slurm run identity changed. Restore the original environment or use a new run directory.")
    else:
        if (output / "predictions").exists() or (output / "models").exists():
            raise RuntimeError("Existing artifacts without a Slurm identity. Use a new run directory.")
        write_json(marker, identity)


def save_horizon(model: Path, fingerprint: str, prediction: np.ndarray, seconds: float):
    values = model.with_suffix(".npy")
    with values.open("wb") as stream:
        np.save(stream, prediction, allow_pickle=False)
    # Publish the marker last. A torn model or prediction fails verification.
    write_json(model.with_suffix(".json"), {
        "fingerprint": fingerprint, "model": digest(model),
        "prediction": digest(values), "seconds": seconds,
    })


def load_horizon(model: Path, fingerprint: str, rows: int):
    values = model.with_suffix(".npy")
    try:
        meta = json.loads(model.with_suffix(".json").read_text(encoding="utf-8"))
        if (meta["fingerprint"] != fingerprint or meta["model"] != digest(model)
                or meta["prediction"] != digest(values)):
            return None
        prediction = np.load(values, allow_pickle=False)
        if prediction.shape == (rows,) and np.isfinite(prediction).all():
            return prediction, float(meta["seconds"])
    except (OSError, KeyError, TypeError, ValueError, EOFError):
        pass
    return None
