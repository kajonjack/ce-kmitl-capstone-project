from __future__ import annotations

import time
import numpy as np


def fit_tree(kind: str, x_train: np.ndarray, y_train: np.ndarray,
             x_valid: np.ndarray, y_valid: np.ndarray, *, profile: dict,
             seed: int = 42, allow_lightgbm_cpu_fallback: bool = False):
    """Fit a point regressor using the predeclared chronological inner split."""
    started = time.perf_counter()
    params = dict(profile)
    if kind == "xgboost":
        from xgboost import XGBRegressor
        model = XGBRegressor(**params, random_state=seed, n_jobs=1,
                             eval_metric="mae", early_stopping_rounds=20,
                             verbosity=0)
        model.fit(x_train, y_train, eval_set=[(x_valid, y_valid)], verbose=False)
        prediction = model.predict(x_valid)
        best_iteration = getattr(model, "best_iteration", None)
    elif kind == "lightgbm":
        import lightgbm as lgb
        model = lgb.LGBMRegressor(**params, random_state=seed, n_jobs=1,
                                  verbosity=-1)
        try:
            model.fit(x_train, y_train, eval_set=[(x_valid, y_valid)],
                      eval_metric="l1", callbacks=[lgb.early_stopping(20, verbose=False)])
        except lgb.basic.LightGBMError as exc:
            if not allow_lightgbm_cpu_fallback or "GPU Tree Learner was not enabled" not in str(exc):
                raise
            params["device_type"] = "cpu"
            model = lgb.LGBMRegressor(**params, random_state=seed, n_jobs=1, verbosity=-1)
            model.fit(x_train, y_train, eval_set=[(x_valid, y_valid)],
                      eval_metric="l1", callbacks=[lgb.early_stopping(20, verbose=False)])
        prediction = model.predict(x_valid)
        best_iteration = getattr(model, "best_iteration_", None)
    else:
        raise ValueError(f"Unsupported tree adapter: {kind}")
    return model, np.asarray(prediction), {
        "model": kind, "device_requested": profile.get("device", profile.get("device_type", "cpu")),
        "device_used": getattr(model, "device", None) or params.get("device_type", params.get("device", "cpu")),
        "best_iteration": best_iteration,
        "training_seconds": time.perf_counter() - started,
    }
