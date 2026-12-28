import json
import lightgbm
import numpy as np
from pathlib import Path
import time

from stage1.tree_models import fit_tree

x = np.arange(256, dtype=np.float32).reshape(128, 2) / 17
y = (0.3 * x[:, 0] - 0.7 * x[:, 1] + np.sin(x[:, 0])).astype(np.float32)
started = time.perf_counter()
model, prediction, audit = fit_tree(
    "lightgbm",
    x[:96], y[:96], x[96:], y[96:],
    profile={
        "objective": "regression_l1",
        "num_leaves": 7,
        "max_depth": -1,
        "learning_rate": 0.1,
        "n_estimators": 8,
        "device_type": "cuda",
        "max_bin": 63,
        "min_data_in_leaf": 2,
        "min_data_in_bin": 1,
    },
    seed=42,
)
assert np.isfinite(prediction).all()
assert model.booster_.params.get("device_type") == "cuda"
result = {
    "adapter": "lightgbm_direct",
    "status": "PASS",
    "prediction_shape": list(np.asarray(prediction).shape),
    "device": audit["device_used"],
    "fit_seconds": round(time.perf_counter() - started, 3),
    "audit": {key: value for key, value in audit.items()
              if isinstance(value, (str, int, float, bool, type(None)))},
    "lightgbm_version": lightgbm.__version__,
}
report = Path(__file__).resolve().parents[1] / "artifacts" / "stage1" / "smoke" / "lightgbm_results.json"
report.parent.mkdir(parents=True, exist_ok=True)
report.write_text(json.dumps({"status": "PASS", "group": "lightgbm", "results": [result]}, indent=2), encoding="utf-8")
print(json.dumps({"status": "PASS", "result": result, "report": str(report)}, indent=2))
