"""Select hardware once per run. Array and tree backends are independent."""
import json
import os
import subprocess
import sys
import numpy as np


def resolve_compute(device, workers, predictive=True):
    if device not in {"auto", "cpu", "cuda"}:
        raise ValueError("device must be auto, cpu or cuda")
    if workers < 0:
        raise ValueError("workers must be nonnegative")
    threads = min(workers or 6, os.cpu_count() or 1)
    info = dict(requested=device, arrays="cpu", lightgbm="cpu", workers=threads)
    xp = np
    if device != "cpu":
        try:
            import cupy as cp
            # Force both a compiled elementwise kernel and a cuBLAS operation.
            a = cp.arange(64, dtype=cp.float64).reshape(8, 8)
            if float((a @ a.T)[0, 0]) != 140:
                raise RuntimeError("CUDA matrix check failed")
            info.update(arrays="cuda", cupy=cp.__version__,
                        gpu=cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)["name"].decode(),
                        runtime=cp.cuda.runtime.runtimeGetVersion())
            xp = cp
        except Exception as exc:
            info["array_fallback"] = str(exc)[:500]
        if predictive:
            # Some builds abort on unsupported CUDA. Isolate the probe from the main run.
            probe = """import lightgbm as lgb, numpy as np
x=np.random.default_rng(42).normal(size=(1024,8))
m=lgb.LGBMRegressor(device_type='cuda',objective='regression_l1',n_estimators=2,
                    n_jobs=2,verbosity=-1,force_col_wise=True).fit(x,x[:,0])
assert m.booster_.params['device_type']=='cuda'
"""
            try:
                result = subprocess.run([sys.executable, "-c", probe], capture_output=True,
                                        text=True, timeout=45, errors="replace")
                if result.returncode == 0:
                    info["lightgbm"] = "cuda"
                else:
                    info["lightgbm_fallback"] = result.stderr.strip().split("LightGBMError: ")[-1][-350:]
            except (OSError, subprocess.TimeoutExpired) as exc:
                info["lightgbm_fallback"] = str(exc)
        if device == "cuda" and info["arrays"] == info["lightgbm"] == "cpu":
            raise RuntimeError("CUDA unavailable: " + json.dumps(info))
    return xp, info


def host(x):
    return x if isinstance(x, np.ndarray) else x.get()


def cross_pearson(left, right, xp=np):
    """Pairwise-complete correlations for every column pair, including gaps."""
    def blocks(x):
        x = xp.asarray(x, dtype=xp.float64)
        mask = xp.isfinite(x)
        count = mask.sum(axis=0)
        center = xp.where(mask, x, 0.).sum(axis=0)/xp.maximum(count, 1)
        return xp.where(mask, x-center, 0.), mask.astype(xp.float64)

    x, mx = blocks(left)
    y, my = (x, mx) if left is right else blocks(right)
    counts = mx.T @ my
    n = xp.maximum(counts, 1)
    sx, sy = x.T @ my, mx.T @ y
    xx, yy = (x*x).T @ my, mx.T @ (y*y)
    vx, vy = xx - sx*sx/n, yy - sy*sy/n
    valid = (counts > 1) & (vx > 1e-12*xx) & (vy > 1e-12*yy)
    denom = xp.sqrt(xp.where(valid, vx * vy, 1.))
    r = xp.where(valid, xp.clip((x.T @ y - sx*sy/n)/denom, -1., 1.), xp.nan)
    return host(r), host(counts).astype(np.int64)
