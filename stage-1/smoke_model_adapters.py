"""Small synthetic smoke run for CUDA model adapters; never uses research data."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

from stage1.torch_models import fit_sequence, predict_sequence
from stage1.tree_models import fit_tree


def _dataset(seed: int = 42):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(32, 28, 4)).astype(np.float32)
    signal = (0.8 * x[:, -1, 0] - 0.4 * x[:, -2, 1] + 0.2 * x[:, :, 2].mean(axis=1))
    y = np.stack([signal + 0.08 * h + rng.normal(0, 0.03, len(x)) for h in range(7)], axis=1).astype(np.float32)
    return x[:24], y[:24], x[24:], y[24:]


def _record(name: str, model, prediction, details: dict, started: float):
    prediction = np.asarray(prediction)
    if not np.isfinite(prediction).all():
        raise RuntimeError(f"{name}: predictions contain non-finite values")
    return {"adapter": name, "status": "PASS", "prediction_shape": list(prediction.shape),
            "device": details.get("device", details.get("device_used", "cuda")),
            "fit_seconds": round(time.perf_counter() - started, 3),
            "audit": {k: v for k, v in details.items() if isinstance(v, (str, int, float, bool, type(None)))}}


def run_torch_adapters():
    xtr, ytr, xva, yva = _dataset()
    results = []
    for kind in ("lstm", "gru"):
        for mode in ("direct", "joint"):
            started = time.perf_counter()
            train_y = ytr[:, 0] if mode == "direct" else ytr
            valid_y = yva[:, 0] if mode == "direct" else yva
            model, _, audit = fit_sequence(kind, xtr, train_y, xva, valid_y,
                device="cuda", hidden_size=8, layers=1, dropout=0.0,
                epochs=2, patience=1, batch_size=8, learning_rate=0.001)
            prediction = predict_sequence(model, xva, device="cuda", batch_size=8)
            if mode == "direct": prediction = prediction[:, :1]
            results.append(_record(f"{kind}_{mode}", model, prediction, audit, started))

    feature_names = ["pm25", "feature_a", "feature_b", "feature_c"]
    for mode in ("direct", "joint"):
        started = time.perf_counter()
        model, prediction, audit = fit_sequence("tft", xtr, ytr, xva, yva,
            device="cuda", hidden_size=8, layers=1, dropout=0.0, heads=2,
            epochs=2, patience=1, batch_size=8, learning_rate=0.001,
            optimizer_name="adam", feature_names=feature_names,
            target_feature_index=0, target_mean=20.0, target_scale=5.0,
            selected_horizon=3 if mode == "direct" else None)
        expected = (len(xva), 1) if mode == "direct" else (len(xva), 7)
        if tuple(prediction.shape) != expected:
            raise RuntimeError(f"tft_{mode}: expected {expected}, got {prediction.shape}")
        results.append(_record(f"tft_{mode}", model, prediction, audit, started))
    return results


def run_tree_adapters():
    xtr, ytr, xva, yva = _dataset()
    xtr = xtr.reshape(len(xtr), -1)
    xva = xva.reshape(len(xva), -1)
    results = []
    profile = {"objective": "reg:absoluteerror", "max_depth": 2,
               "learning_rate": 0.1, "n_estimators": 8,
               "tree_method": "hist", "device": "cuda", "reg_lambda": 1.0}
    started = time.perf_counter()
    model, prediction, audit = fit_tree("xgboost", xtr, ytr[:, 0], xva, yva[:, 0],
                                       profile=profile, seed=42)
    results.append(_record("xgboost_direct", model, prediction, audit, started))

    from xgboost import XGBRegressor
    started = time.perf_counter()
    joint = XGBRegressor(objective="reg:absoluteerror", max_depth=2, learning_rate=0.1,
        n_estimators=8, tree_method="hist", device="cuda", multi_strategy="multi_output_tree",
        reg_lambda=1.0, random_state=42, n_jobs=1, verbosity=0)
    joint.fit(xtr, ytr)
    prediction = joint.predict(xva)
    results.append(_record("xgboost_joint", joint, prediction,
                           {"device": "cuda", "fit_count": 1}, started))
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--group", choices=("trees", "torch"), required=True)
    parser.add_argument("--output", default="artifacts/stage1/smoke")
    args = parser.parse_args()
    if args.group == "trees":
        results = run_tree_adapters()
    else:
        results = run_torch_adapters()
    output = Path(args.output)
    if not output.is_absolute():
        output = ROOT / output
    output.mkdir(parents=True, exist_ok=True)
    path = output / f"{args.group}_results.json"
    path.write_text(json.dumps({"status": "PASS", "group": args.group,
                                "results": results}, indent=2), encoding="utf-8")
    print(json.dumps({"status": "PASS", "group": args.group,
                      "results": results, "report": str(path)}, indent=2))


if __name__ == "__main__":
    main()
