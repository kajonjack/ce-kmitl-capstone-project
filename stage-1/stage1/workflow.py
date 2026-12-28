from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timezone
import gc
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import pairwise_distances_argmin

from .registry import build_registry, validate_registry
from .checkpoint import check_stop, digest, load_horizon, save_horizon, StopRequested, verify_slurm_run, write_json
from .tree_models import fit_tree
from .torch_models import fit_sequence, predict_sequence

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


FAMILIES = {
    "FS1": ["Daily base", "Calendar/cyclic"],
    "FS2": ["Daily base", "Calendar/cyclic", "Ranges", "PM2.5 history", "Weather history", "Rainfall", "Hotspot", "CAMS"],
    "FS3": ["Daily base", "Calendar/cyclic", "Ranges", "PM2.5 history", "Weather history", "Rainfall", "Hotspot", "CAMS", "Spectral"],
}
GROUP = ["station_id", "site_id", "segment_id"]
HORIZONS = list(range(1, 8))


def _features(manifest: dict, name: str) -> list[str]:
    from pm25_relationship.registry import build_registry as build_feature_registry, validate_registry_counts
    names = manifest.get("features", [])
    registry = build_feature_registry(names)
    validate_registry_counts(registry)
    features = registry.loc[registry.family.isin(FAMILIES[name]), "name"].tolist()
    expected = {"FS1": 38, "FS2": 125, "FS3": 197}[name]
    if len(features) != expected:
        raise ValueError(f"{name}: expected {expected} manifest features, got {len(features)}")
    return features


def _neighbor_frame(frame: pd.DataFrame, policy: dict) -> pd.DataFrame:
    sites = frame.groupby(["station_id", "site_id"], dropna=False).agg(
        lat=("lat", "median"), long=("long", "median")).reset_index()
    sites = sites.dropna(subset=["lat", "long"]).reset_index(drop=True)
    keys = list(zip(sites.station_id.astype(str), sites.site_id.astype(str)))
    from sklearn.metrics.pairwise import haversine_distances
    coords = np.radians(sites[["lat", "long"]].to_numpy())
    distances = haversine_distances(coords) * 6371.0088
    neighbors = {}
    k, radius = int(policy["k"]), float(policy["radius_km"])
    for i, key in enumerate(keys):
        candidates = [j for j in np.argsort(distances[i]) if j != i and distances[i, j] <= radius]
        neighbors[key] = [keys[j] for j in candidates[:k]]
    frame = frame.copy()
    by_site_date = {(str(s), str(site), pd.Timestamp(d)): value
                    for s, site, d, value in frame[["station_id", "site_id", "date", "pm25"]].itertuples(index=False, name=None)}
    means = np.zeros(len(frame), dtype=np.float32); counts = np.zeros(len(frame), dtype=np.float32)
    for pos, (s, site, day) in enumerate(frame[["station_id", "site_id", "date"]].itertuples(index=False, name=None)):
        vals = [by_site_date[(ns, nsite, pd.Timestamp(day))] for ns, nsite in neighbors.get((str(s), str(site)), [])
                if (ns, nsite, pd.Timestamp(day)) in by_site_date and pd.notna(by_site_date[(ns, nsite, pd.Timestamp(day))])]
        if vals: means[pos] = float(np.mean(vals)); counts[pos] = len(vals)
    frame["neighbor_pm25_mean"] = means
    frame["neighbor_available_count"] = counts
    return frame


def _windows(frame: pd.DataFrame, features: list[str], fold: dict, lookback: int):
    cutoff = pd.Timestamp(fold[1]); val_start = pd.Timestamp(fold[2]); val_end = pd.Timestamp(fold[3])
    for label in [f"target_pm25_t{h}" for h in HORIZONS]:
        if label not in frame: raise ValueError(f"Missing target column {label}")
    date = pd.to_datetime(frame.date)
    eligible = np.ones(len(frame), dtype=bool)
    for h in HORIZONS:
        y = pd.to_numeric(frame[f"target_pm25_t{h}"], errors="coerce").to_numpy()
        ok = np.isfinite(y)
        mask = f"target_pm25_t{h}_available"
        if mask in frame:
            from pm25_relationship.splits import parse_mask
            ok &= parse_mask(frame[mask]).to_numpy()
        eligible &= ok
    x_chunks, y_chunks, meta = [], [], []
    numeric = frame[features].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    numeric_values=numeric.to_numpy(dtype=np.float32)
    target = np.column_stack([pd.to_numeric(frame[f"target_pm25_t{h}"], errors="coerce").to_numpy() for h in HORIZONS])
    # Grouped exact-calendar windows prevent row-offset leakage across gaps/sites.
    for _, group in frame.groupby(GROUP, sort=False, dropna=False):
        ix = group.index.to_numpy(); days = date.loc[ix].to_numpy(dtype="datetime64[ns]")
        if len(ix) < lookback: continue
        local_days=days.astype("datetime64[D]")
        breaks=np.r_[False,np.diff(local_days)!=np.timedelta64(1,"D")]
        broken_prefix=np.r_[0,np.cumsum(breaks)]
        w=lookback
        valid_window=(broken_prefix[w:]-broken_prefix[1:len(days)-w+2])==0
        window_view=np.lib.stride_tricks.sliding_window_view(numeric_values[ix],w,axis=0).transpose(0,2,1)
        end_positions=np.arange(w-1,len(ix))
        start_positions=np.arange(len(window_view))
        target_ok=eligible[ix[end_positions]]
        origins=pd.to_datetime(days[end_positions])
        target_dates=origins+pd.Timedelta(days=7)
        train_sel=valid_window & target_ok & (target_dates<=cutoff)
        valid_sel=valid_window & target_ok & (origins>=val_start) & (target_dates<=val_end)
        selected=np.flatnonzero(train_sel|valid_sel)
        if not len(selected): continue
        local_split=np.where(train_sel[selected],"train","validation")
        selected_ends=end_positions[selected]
        x_chunks.append(np.asarray(window_view[selected],dtype=np.float32))
        y_chunks.append(target[ix[selected_ends]])
        meta.extend((int(ix[j]),str(split),pd.Timestamp(days[j]),pd.Timestamp(days[j])+pd.Timedelta(days=7))
                    for j,split in zip(selected_ends,local_split))
    if not x_chunks: raise ValueError(f"No complete-seven windows for fold {fold}")
    x = np.concatenate(x_chunks,axis=0); y = np.concatenate(y_chunks,axis=0)
    m = pd.DataFrame(meta, columns=["row", "split", "origin_date", "target_date"])
    info = frame.iloc[m.row.to_numpy()][["station_id", "site_id", "segment_id"]].reset_index(drop=True)
    return x, y, m, info


def _window_metadata(frame: pd.DataFrame, fold: dict, lookback: int):
    """Plan eligible windows without allocating the large feature tensor."""
    cutoff = pd.Timestamp(fold[1]); val_start = pd.Timestamp(fold[2]); val_end = pd.Timestamp(fold[3])
    date = pd.to_datetime(frame.date)
    eligible = np.ones(len(frame), dtype=bool)
    for h in HORIZONS:
        label = f"target_pm25_t{h}"
        if label not in frame:
            raise ValueError(f"Missing target column {label}")
        observed = np.isfinite(pd.to_numeric(frame[label], errors="coerce").to_numpy())
        mask = f"{label}_available"
        if mask in frame:
            from pm25_relationship.splits import parse_mask
            observed &= parse_mask(frame[mask]).to_numpy()
        eligible &= observed

    entries = []
    for _, group in frame.groupby(GROUP, sort=False, dropna=False):
        ix = group.index.to_numpy()
        days = date.loc[ix].to_numpy(dtype="datetime64[ns]")
        if len(ix) < lookback:
            continue
        local_days = days.astype("datetime64[D]")
        breaks = np.r_[False, np.diff(local_days) != np.timedelta64(1, "D")]
        broken_prefix = np.r_[0, np.cumsum(breaks)]
        valid_window = (broken_prefix[lookback:] -
                        broken_prefix[1:len(days) - lookback + 2]) == 0
        end_positions = np.arange(lookback - 1, len(ix))
        target_ok = eligible[ix[end_positions]]
        origins = pd.to_datetime(days[end_positions])
        last_target = origins + pd.Timedelta(days=7)
        train_sel = valid_window & target_ok & (last_target <= cutoff)
        valid_sel = valid_window & target_ok & (origins >= val_start) & (last_target <= val_end)
        for selected, split in ((np.flatnonzero(train_sel), "train"),
                                (np.flatnonzero(valid_sel), "validation")):
            for end_idx in selected:
                row = int(ix[end_positions[end_idx]])
                origin = pd.Timestamp(days[end_positions[end_idx]])
                entries.append((row, split, origin, origin + pd.Timedelta(days=7)))
    if not entries:
        raise ValueError(f"No complete-seven windows for fold {fold}")
    meta = pd.DataFrame(entries, columns=["row", "split", "origin_date", "target_date"])
    info = frame.iloc[meta.row.to_numpy()][["station_id", "site_id", "segment_id"]].reset_index(drop=True)
    return meta, info


def _partition_labels(info: pd.DataFrame, frame: pd.DataFrame, train_mask: np.ndarray,
                      valid_mask: np.ndarray, scope: str, config: dict, cutoff=None):
    n = len(info)
    if scope == "global": return np.array(["GLOBAL"] * n)
    site = info.station_id.astype(str) + "::" + info.site_id.astype(str)
    if scope == "station_local": return site.to_numpy()
    coordinate_rows = frame
    if cutoff is not None:
        coordinate_rows = frame.loc[pd.to_datetime(frame.date) <= pd.Timestamp(cutoff)]
    train_sites = np.unique(site.to_numpy()[train_mask])
    train_site_pairs = {tuple(value.split("::", 1)) for value in train_sites}
    site_keys = list(zip(coordinate_rows.station_id.astype(str), coordinate_rows.site_id.astype(str)))
    coordinate_rows = coordinate_rows.loc[[key in train_site_pairs for key in site_keys]]
    loc = coordinate_rows.groupby(["station_id", "site_id"], dropna=False)[["lat", "long"]].median().reset_index()
    lookup = {(str(r.station_id), str(r.site_id)): (r.lat, r.long) for r in loc.itertuples()}
    points = np.array([lookup.get((str(r.station_id), str(r.site_id)), (np.nan, np.nan)) for r in info.itertuples()], dtype=float)
    site_points = np.array([lookup.get(tuple(s.split("::", 1)), (np.nan, np.nan)) for s in train_sites], dtype=float)
    good = np.isfinite(site_points).all(axis=1)
    if good.sum() < int(config["regional_policy"]["regions"]):
        raise ValueError("Insufficient coordinate-supported train sites for regional clustering")
    k = int(config["regional_policy"]["regions"])
    km = KMeans(n_clusters=k, random_state=int(config["regional_policy"]["random_state"]), n_init=10)
    centers = km.fit(site_points[good]).cluster_centers_
    labels = np.full(n, "REGION_UNKNOWN", dtype=object)
    valid = np.isfinite(points).all(axis=1)
    labels[valid] = [f"R{int(i):02d}" for i in pairwise_distances_argmin(points[valid], centers)]
    return labels


def _transform(x: np.ndarray, train: np.ndarray, neural: bool):
    # Per-source-feature imputation/scaling is fitted only on this fit's train samples.
    flat_train = x[train].reshape(-1, x.shape[-1])
    imputer = SimpleImputer(strategy="median", keep_empty_features=True).fit(flat_train)
    xt = imputer.transform(x.reshape(-1, x.shape[-1])).reshape(x.shape).astype(np.float32)
    scaler = None
    if neural:
        scaler = StandardScaler().fit(xt[train].reshape(-1, xt.shape[-1]))
        xt = scaler.transform(xt.reshape(-1, xt.shape[-1])).reshape(xt.shape).astype(np.float32)
    return xt, imputer, scaler


def _model_path(output: Path, exp_id: str, fold: str, partition: str, horizon: str) -> Path:
    safe=hashlib.sha1(str(partition).encode()).hexdigest()[:10]
    folder=output/"models"/exp_id/fold/safe; folder.mkdir(parents=True,exist_ok=True)
    return folder/f"h{horizon}.bin"


def _save_model(model, output: Path, exp_id: str, fold: str, partition: str, horizon: str) -> str:
    path = _model_path(output, exp_id, fold, partition, horizon)
    if hasattr(model,"state_dict"):
        import torch
        payload={"state_dict":model.state_dict(),
                 "model_class":getattr(model,"model_class",type(model).__name__)}
        for name in ("dataset_parameters", "feature_names", "target_feature_index", "target_mean",
                     "target_scale", "selected_horizon"):
            if hasattr(model,name): payload[name]=getattr(model,name)
        torch.save(payload,path)
    else:
        import joblib
        joblib.dump(model,path,compress=3)
    return str(path)


def _save_preprocessor(imputer, scaler, output: Path, exp_id: str, fold: str, partition: str) -> str:
    import joblib
    safe=hashlib.sha1(str(partition).encode()).hexdigest()[:10]
    folder=output/"preprocessing"/exp_id/fold; folder.mkdir(parents=True,exist_ok=True)
    path=folder/f"{safe}.joblib"
    joblib.dump({"imputer":imputer,"scaler":scaler},path,compress=3)
    return str(path)


def _macro_station(pred: pd.DataFrame) -> dict:
    if pred.empty: return {"n_keys": 0, "n_stations": 0, "mae_micro": None, "mae_macro_station": None,
                           "rmse": None, "bias": None, "r2": None}
    residual=pred.y_pred-pred.y_true
    e = residual.abs()
    variance=float(((pred.y_true-pred.y_true.mean())**2).sum())
    return {"n_keys": len(pred), "n_stations": int(pred.station_id.nunique()),
            "mae_micro": float(e.mean()),
            "mae_macro_station": float(e.groupby(pred.station_id).mean().mean()),
            "rmse":float(np.sqrt(np.mean(np.square(residual)))),"bias":float(residual.mean()),
            "r2":float(1-float(np.square(residual).sum())/variance) if variance>0 else None}


CONTRASTS = {
    "architecture": [("A01", "A02"), ("A01", "A03"), ("A01", "A04"), ("A01", "A05"),
                     ("A02", "A03"), ("A02", "A04"), ("A02", "A05"), ("A03", "A04"),
                     ("A03", "A05"), ("A04", "A05")],
    "feature_representation": [("A01", "F02"), ("F02", "F03"), ("A01", "F03"),
        ("A04", "F05"), ("F05", "F06"), ("A04", "F06"),
        ("A05", "F08"), ("F08", "F09"), ("A05", "F09")],
    "forecast_strategy": [("A01", "S02"), ("A04", "S04"), ("A05", "S06")],
    "neighbor_data": [("A01", "N02"), ("A04", "N04"), ("A05", "N06")],
    "dataset_scope": [("A01", "D02"), ("A01", "D03"), ("A04", "D05"),
                      ("A04", "D06"), ("A05", "D08"), ("A05", "D09")],
}


def _paired_summary(output: Path, config: dict, paths: list[Path]) -> list[dict]:
    by_id_fold = {}
    for path in paths:
        bits=path.stem.split("_")
        by_id_fold.setdefault((bits[0], bits[1]), []).append(path)
    keycols = ["station_id", "site_id", "segment_id", "origin_date", "horizon", "target_date"]
    results=[]
    available_folds=sorted({fold for _,fold in by_id_fold})
    expected_counts={}
    for fold in available_folds:
        key_path=output / f"evaluation_keys_{fold}.csv"
        expected_counts[fold]=pd.read_csv(key_path,usecols=["horizon"]).horizon.value_counts().to_dict() if key_path.is_file() else {}
    for rq, pairs in CONTRASTS.items():
        for reference, candidate in pairs:
            for fold in available_folds:
                left_paths=by_id_fold.get((reference,fold),[]); right_paths=by_id_fold.get((candidate,fold),[])
                if not left_paths or not right_paths: continue
                left=pd.concat([pd.read_csv(p,parse_dates=["origin_date","target_date"]) for p in left_paths],ignore_index=True)
                right=pd.concat([pd.read_csv(p,parse_dates=["origin_date","target_date"]) for p in right_paths],ignore_index=True)
                joined=left.merge(right,on=keycols,suffixes=("_reference","_candidate"),validate="one_to_one")
                if joined.empty: continue
                truth_equal=np.isclose(joined.y_true_reference,joined.y_true_candidate,rtol=0,atol=0,equal_nan=True)
                if not truth_equal.all(): raise ValueError(f"Paired truth mismatch for {reference}/{candidate}/{fold}")
                gain=(joined.y_pred_reference-joined.y_true_reference).abs()-(joined.y_pred_candidate-joined.y_true_candidate).abs()
                station_gain=gain.groupby(joined.station_id).mean()
                mae_ref=float((joined.y_pred_reference-joined.y_true_reference).abs().groupby(joined.station_id).mean().mean())
                mae_cand=float((joined.y_pred_candidate-joined.y_true_candidate).abs().groupby(joined.station_id).mean().mean())
                for horizon, hgroup in joined.groupby("horizon"):
                    hgain=(hgroup.y_pred_reference-hgroup.y_true_reference).abs()-(hgroup.y_pred_candidate-hgroup.y_true_candidate).abs()
                    hstation_gain=hgain.groupby(hgroup.station_id).mean()
                    hmae_ref=float((hgroup.y_pred_reference-hgroup.y_true_reference).abs().groupby(hgroup.station_id).mean().mean())
                    hmae_cand=float((hgroup.y_pred_candidate-hgroup.y_true_candidate).abs().groupby(hgroup.station_id).mean().mean())
                    dates=pd.DatetimeIndex(sorted(hgroup.origin_date.unique()))
                    block=int(config.get("uncertainty",{}).get("block_days",28))
                    n_boot=int(config.get("uncertainty",{}).get("replicates",500))
                    rng=np.random.default_rng(int(config["seed"])+int(horizon)+sum(map(ord,reference+candidate+fold)))
                    delta=hgain.to_numpy(); row_date=pd.DatetimeIndex(hgroup.origin_date)
                    date_ix=dates.get_indexer(row_date); width=min(block,len(dates))
                    nblocks=max(1,int(np.ceil(len(dates)/width)))
                    draws=[]
                    for _ in range(n_boot):
                        starts=rng.integers(0,max(1,len(dates)-width+1),size=nblocks)
                        sampled=np.concatenate([np.arange(s,s+width) for s in starts])[:len(dates)]
                        date_counts=np.bincount(sampled,minlength=len(dates))
                        weights=date_counts[date_ix]
                        weighted=pd.DataFrame({"station":hgroup.station_id.to_numpy(),"delta":delta,"weight":weights})
                        weighted=weighted.loc[weighted.weight.gt(0)]
                        if weighted.empty: continue
                        by_station=(weighted.delta*weighted.weight).groupby(weighted.station).sum()/weighted.weight.groupby(weighted.station).sum()
                        draws.append(float(by_station.mean()))
                    ci=np.percentile(draws,[2.5,97.5]) if draws else [np.nan,np.nan]
                    expected=int(expected_counts.get(fold,{}).get(horizon,0))
                    results.append({"research_question":rq,"reference_id":reference,"candidate_id":candidate,
                        "fold":fold,"horizon":int(horizon),"n_keys":len(hgroup),
                        "n_stations":int(hgroup.station_id.nunique()),"mae_reference":hmae_ref,
                        "mae_candidate":hmae_cand,"gain":float(hstation_gain.mean()),
                        "expected_keys":expected,
                        "paired_coverage":float(len(hgroup)/expected) if expected else None,
                        "relative_gain_pct":float(100*hstation_gain.mean()/hmae_ref) if hmae_ref>0 else None,
                        "ci_low":float(ci[0]) if np.isfinite(ci[0]) else None,
                        "ci_high":float(ci[1]) if np.isfinite(ci[1]) else None,
                        "uncertainty_status":"DATE_BLOCK_BOOTSTRAP_28D" if draws else "CI_UNAVAILABLE"})
    return results


def run(config: dict, output_dir: str, *, experiments: list[str] | None = None,
        folds: list[str] | None = None, resume: bool = True) -> dict:
    from pm25_relationship.loader import load_analysis_view
    source = load_analysis_view(config["data"], config["manifest"], config["success_marker"],
                                config.get("manifest_generation"), cache_dir=str(Path(output_dir) / "cache"))
    if source.frame is None or source.status != "VERIFIED_SOURCE":
        raise RuntimeError(f"Dataset source blocked: {source.status}: {source.reason}")
    frame = source.frame.reset_index(drop=True)
    features_by_set = {name: _features(source.manifest, name) for name in ("FS1", "FS2", "FS3")}
    rows = build_registry()
    validate_registry(rows)
    rows_by_id = {r.id: r for r in rows}
    canonical = [r for r in rows if not r.reuse_of]
    if experiments:
        requested = set(experiments)
        canonical = [r for r in canonical if r.id in requested or any(a in requested and rows_by_id[ a ].reuse_of == r.id for a in requested if a in rows_by_id)]
    selected_folds = folds or ["F1", "F2", "F3", "F4"]
    selected_ids={r.id for r in canonical}
    output = Path(output_dir)
    if not output.is_absolute(): output=ROOT/output
    output.mkdir(parents=True, exist_ok=True)
    code = {name: digest(Path(__file__).parent / name)
            for name in ("workflow.py", "tree_models.py", "torch_models.py", "registry.py", "checkpoint.py")}
    code["loader.py"] = digest(ROOT / "pm25_relationship" / "loader.py")
    verify_slurm_run(output, source.fingerprint, config, code)
    (output / "resolved_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    pd.DataFrame([{**asdict(r), "canonical_id": r.canonical_id} for r in rows]).to_csv(output / "experiment_registry.csv", index=False)
    (output / "source_metadata.json").write_text(json.dumps(source.metadata or {}, indent=2, default=str), encoding="utf-8")
    fit_rows, failures = [], []
    verified_shards = []
    prediction_rows = 0
    keys_written=set()
    seed = int(config["seed"])
    for fold_name in selected_folds:
        if fold_name not in config["folds"]: raise ValueError(f"Unknown fold {fold_name}")
        fold = config["folds"][fold_name]
        for exp in canonical:
            check_stop()
            print(f"[{fold_name}/{exp.id}] {exp.model} {exp.dataset_scope}", file=sys.stderr, flush=True)
            feature_names = features_by_set[exp.feature_set]
            active = frame
            if exp.neighbor_policy != "none":
                active = _neighbor_frame(frame, config["neighbor_policy"])
                feature_names = feature_names + ["neighbor_pm25_mean", "neighbor_available_count"]
            try:
                x, y, meta, info = _windows(active, feature_names, fold, int(config["lookback_days"]))
                is_train = meta.split.eq("train").to_numpy(); is_valid = meta.split.eq("validation").to_numpy()
                if fold_name not in keys_written:
                    valid_keys = meta.loc[is_valid, ["origin_date", "target_date"]].reset_index(drop=True)
                    valid_ids = info.loc[is_valid, ["station_id", "site_id", "segment_id"]].reset_index(drop=True)
                    key_rows=[]
                    for h in HORIZONS:
                        key_rows.append(pd.DataFrame({**{c:valid_ids[c] for c in valid_ids},
                            "origin_date":valid_keys.origin_date,"horizon":h,
                            "target_date":valid_keys.origin_date+pd.to_timedelta(h,unit="D"),
                            "y_true":y[is_valid,h-1]}))
                    pd.concat(key_rows,ignore_index=True).to_csv(output / f"evaluation_keys_{fold_name}.csv",index=False)
                    keys_written.add(fold_name)
                partitions = _partition_labels(info, active, is_train, is_valid,
                                               exp.dataset_scope, config, cutoff=fold[1])
                for partition in sorted(set(partitions[is_train])):
                    check_stop()
                    tr = is_train & (partitions == partition); va = is_valid & (partitions == partition)
                    minimum = int(config["minimum_partition_train_samples"])
                    if tr.sum() < minimum or not va.any():
                        failures.append({"id": exp.id, "fold": fold_name, "partition": partition,
                                         "status": "INCOMPLETE_COVERAGE", "train_rows": int(tr.sum()), "validation_rows": int(va.sum())})
                        continue
                    safe_partition = hashlib.sha1(str(partition).encode()).hexdigest()[:10]
                    pred_dir = output / "predictions"; pred_dir.mkdir(exist_ok=True)
                    shard_path = pred_dir / f"{exp.id}_{fold_name}_{safe_partition}.csv"
                    meta_path = shard_path.with_suffix(".json")
                    fit_spec = {"source": source.fingerprint, "experiment": asdict(exp), "fold": fold_name,
                                "partition": str(partition), "features": feature_names, "seed": seed,
                                "config": config, "code": code}
                    fit_fingerprint = hashlib.sha256(json.dumps(fit_spec, sort_keys=True, default=str).encode()).hexdigest()
                    if resume and shard_path.is_file() and meta_path.is_file():
                        try:
                            cached_meta = json.loads(meta_path.read_text(encoding="utf-8"))
                            cached_digest = hashlib.sha256(shard_path.read_bytes()).hexdigest()
                            saved_models=cached_meta.get("model_paths",[])
                            expected_models = 1 if exp.strategy == "joint" else 7
                            models_ok = len(set(saved_models)) == expected_models and all(
                                digest(Path(p)) == cached_meta["model_checksums"][p] for p in saved_models)
                            pp=cached_meta.get("preprocessing_path")
                            prep_ok=bool(pp and Path(pp).is_file() and hashlib.sha256(Path(pp).read_bytes()).hexdigest()==cached_meta.get("preprocessing_sha256"))
                            if cached_meta.get("fit_fingerprint") == fit_fingerprint and cached_meta.get("sha256") == cached_digest and models_ok and prep_ok:
                                shard = pd.read_csv(shard_path, parse_dates=["origin_date", "target_date"])
                                verified_shards.append(shard_path)
                                prediction_rows += len(shard)
                                fit_rows.append({"canonical_id": exp.id, "fold": fold_name,
                                    "partition_id": partition, "model": exp.model, "strategy": exp.strategy,
                                    "train_rows": int(tr.sum()), "validation_rows": int(va.sum()),
                                    "fit_count": int(cached_meta.get("fit_count", 0)),
                                    "fit_seconds": cached_meta.get("fit_seconds", 0),
                                    "model_paths": json.dumps(saved_models),"preprocessing_path":pp,"status": "RESUMED"})
                                continue
                        except (OSError, ValueError, KeyError, TypeError, AttributeError):
                            pass
                    neural = exp.model in {"lstm", "gru", "tft"}
                    xt, imputer, scaler = _transform(x, tr, neural)
                    preprocessing_path=_save_preprocessor(imputer,scaler,output,exp.id,fold_name,partition)
                    xtr, xva = xt[tr], xt[va]
                    ytr, yva = y[tr], y[va]
                    if exp.model in {"xgboost", "lightgbm"}:
                        xtr = xtr.reshape(len(xtr), -1); xva = xva.reshape(len(xva), -1)
                    profile = dict(config["model_profiles"][exp.model])
                    if exp.model == "lightgbm" and sys_platform_windows():
                        if profile.get("device_type") == "cuda":
                            raise RuntimeError("LightGBM CUDA is not supported by the native Windows build; run under the WSL CUDA environment")
                    started = time.perf_counter()
                    resumed_seconds = 0.0
                    model_paths=[]
                    if exp.strategy == "joint":
                        check_stop()
                        if exp.model == "xgboost":
                            from xgboost import XGBRegressor
                            profile["multi_strategy"] = "multi_output_tree"
                            order=np.argsort(meta.loc[tr,"origin_date"].to_numpy())
                            split_at=max(1,int(len(order)*.9))
                            if split_at>=len(order): split_at=len(order)-1
                            if split_at<1: raise ValueError("Insufficient rows for joint XGBoost chronological early stopping")
                            model = XGBRegressor(**profile, random_state=seed, n_jobs=1, verbosity=0,
                                                 eval_metric="mae",early_stopping_rounds=20)
                            model.fit(xtr[order[:split_at]],ytr[order[:split_at]],
                                      eval_set=[(xtr[order[split_at:]],ytr[order[split_at:]])],verbose=False)
                            pred_y = model.predict(xva)
                            audit = {"fit_count": 1, "device": profile.get("device", "cuda")}
                        else:
                            order = np.argsort(meta.loc[tr, "origin_date"].to_numpy())
                            split_at = max(1, int(len(order) * .9)); tridx = np.flatnonzero(tr)[order[:split_at]]; evidx = np.flatnonzero(tr)[order[split_at:]]
                            if len(evidx) == 0: evidx = tridx[-1:]; tridx = tridx[:-1]
                            model, _, audit = fit_sequence(exp.model, xt[tridx], y[tridx], xt[evidx], y[evidx],
                                seed=seed, device="cuda", hidden_size=profile["hidden_size"],
                                layers=profile.get("layers", profile.get("recurrent_layers", 1)),
                                dropout=profile["dropout"], heads=profile.get("attention_heads", 4),
                                epochs=profile["epochs"], patience=profile["patience"],
                                batch_size=profile["batch_size"], learning_rate=profile["learning_rate"],
                                optimizer_name=profile.get("optimizer", "adam"),
                                feature_names=feature_names if exp.model == "tft" else None,
                                target_feature_index=feature_names.index("pm25") if exp.model == "tft" else 0,
                                target_mean=float(scaler.mean_[feature_names.index("pm25")]) if exp.model == "tft" else 0.0,
                                target_scale=float(scaler.scale_[feature_names.index("pm25")]) if exp.model == "tft" else 1.0)
                            pred_y = predict_sequence(model, xva, device="cuda")
                            audit["fit_count"] = 1
                        if pred_y.shape != yva.shape or not np.isfinite(pred_y).all():
                            raise ValueError("Invalid joint prediction shape or values")
                        model_paths.append(_save_model(model,output,exp.id,fold_name,partition,"joint"))
                        del model
                    else:
                        pred_y = np.zeros((len(xva), 7), dtype=np.float32); audit = {"fit_count": 7}
                        order = np.argsort(meta.loc[tr, "origin_date"].to_numpy())
                        split_at = min(len(order) - 1, max(1, int(len(order) * .9)))
                        tridx = np.flatnonzero(tr)[order[:split_at]]
                        evidx = np.flatnonzero(tr)[order[split_at:]]
                        if neural:
                            if len(tridx) < minimum:
                                failures.append({"id": exp.id, "fold": fold_name, "partition": partition,
                                                 "status": "INCOMPLETE_COVERAGE", "train_rows": len(tridx),
                                                 "reason": "Insufficient rows after chronological split"})
                                continue
                            xfit, xearly = xt[tridx], xt[evidx]
                        for h in range(7):
                            check_stop()
                            path = _model_path(output, exp.id, fold_name, partition, str(h + 1))
                            cached = load_horizon(path, fit_fingerprint, len(xva)) if resume else None
                            model_paths.append(str(path))
                            label = f"[{fold_name}/{exp.id}/{partition}] h{h + 1}"
                            if cached is not None:
                                pred_y[:, h], seconds = cached
                                resumed_seconds += seconds
                                print(f"{label} resumed", file=sys.stderr, flush=True)
                                continue
                            print(f"{label} training", file=sys.stderr, flush=True)
                            fit_start = time.perf_counter()
                            if neural:
                                train_target = y[tridx] if exp.model == "tft" else y[tridx, h]
                                early_target = y[evidx] if exp.model == "tft" else y[evidx, h]
                                model, _, ha = fit_sequence(exp.model, xfit, train_target, xearly, early_target,
                                    seed=seed, device="cuda", hidden_size=profile["hidden_size"],
                                    layers=profile.get("layers", profile.get("recurrent_layers", 1)),
                                    dropout=profile["dropout"], heads=profile.get("attention_heads", 4),
                                    epochs=profile["epochs"], patience=profile["patience"],
                                    batch_size=profile["batch_size"], learning_rate=profile["learning_rate"],
                                    optimizer_name=profile.get("optimizer", "adam"),
                                    feature_names=feature_names if exp.model == "tft" else None,
                                    target_feature_index=feature_names.index("pm25") if exp.model == "tft" else 0,
                                    target_mean=float(scaler.mean_[feature_names.index("pm25")]) if exp.model == "tft" else 0.0,
                                    target_scale=float(scaler.scale_[feature_names.index("pm25")]) if exp.model == "tft" else 1.0,
                                    selected_horizon=h if exp.model == "tft" else None)
                                pred_y[:, h] = predict_sequence(model, xva, device="cuda").reshape(len(xva), -1)[:, 0]
                                audit[f"h{h+1}_epochs"] = ha["epochs_ran"]
                            else:
                                model, p, ha = fit_tree(exp.model, xtr[order[:split_at]], y[tr, h][order[:split_at]],
                                    xtr[order[split_at:]] if len(order[split_at:]) else xtr[order[-1:]],
                                    y[tr, h][order[split_at:]] if len(order[split_at:]) else y[tr, h][order[-1:]],
                                    profile=profile, seed=seed)
                                pred_y[:, h] = model.predict(xva)
                                audit[f"h{h+1}_best_iteration"] = ha.get("best_iteration")
                            if not np.isfinite(pred_y[:, h]).all():
                                raise ValueError(f"{label} produced non-finite predictions")
                            _save_model(model, output, exp.id, fold_name, partition, str(h + 1))
                            del model
                            if resume:
                                save_horizon(path, fit_fingerprint, pred_y[:, h], time.perf_counter() - fit_start)
                        if neural:
                            del xfit, xearly
                    valid_meta = meta.loc[va].reset_index(drop=True)
                    valid_info = info.loc[va].reset_index(drop=True)
                    pred_parts = []
                    for h in range(7):
                        part = pd.DataFrame({"canonical_id": exp.id, "fold": fold_name,
                            "station_id": valid_info.station_id, "site_id": valid_info.site_id,
                            "segment_id": valid_info.segment_id, "origin_date": valid_meta.origin_date,
                            "horizon": h + 1, "target_date": valid_meta.origin_date + pd.to_timedelta(h+1, unit="D"),
                            "y_true": yva[:, h], "y_pred": pred_y[:, h], "partition_id": partition})
                        pred_parts.append(part)
                    shard = pd.concat(pred_parts, ignore_index=True)
                    shard.to_csv(shard_path, index=False)
                    model_checksums={p:digest(Path(p)) for p in model_paths}
                    write_json(meta_path, {"fit_fingerprint": fit_fingerprint,
                        "sha256": hashlib.sha256(shard_path.read_bytes()).hexdigest(),
                        "model_paths":model_paths,"model_checksums":model_checksums,
                        "preprocessing_path":preprocessing_path,
                        "preprocessing_sha256":hashlib.sha256(Path(preprocessing_path).read_bytes()).hexdigest(),
                        "fit_count": audit["fit_count"], "fit_seconds": resumed_seconds + time.perf_counter()-started})
                    prediction_rows += len(shard)
                    verified_shards.append(shard_path)
                    fit_rows.append({"canonical_id": exp.id, "fold": fold_name, "partition_id": partition,
                        "model": exp.model, "strategy": exp.strategy, "train_rows": int(tr.sum()),
                        "validation_rows": int(va.sum()), "fit_count": audit["fit_count"],
                        "fit_seconds": resumed_seconds + time.perf_counter()-started, "model_paths": json.dumps(model_paths),
                        "preprocessing_path": preprocessing_path,
                        "audit": json.dumps(audit)})
                    del xt, xtr, xva
                del x, y, meta, info
                gc.collect()
            except StopRequested:
                raise
            except Exception as exc:
                print(f"[{fold_name}/{exp.id}] {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
                status = "BLOCKED_UNSUPPORTED" if exp.strategy == "joint" and exp.model == "xgboost" else "FAILED"
                failures.append({"id": exp.id, "fold": fold_name, "status": status,
                                 "reason": f"{type(exc).__name__}: {exc}"})
    check_stop()
    metric_acc={}
    for path in verified_shards:
        shard=pd.read_csv(path,parse_dates=["origin_date","target_date"])
        if shard.empty: continue
        cid=str(shard.canonical_id.iloc[0]); fold_name=str(shard.fold.iloc[0])
        for h in HORIZONS:
            group=shard.loc[shard.horizon.eq(h)]
            if not group.empty:
                key=(cid,fold_name,h); acc=metric_acc.setdefault(key,{"sum":{},"count":{},"abs_sum":0.0,"sq_sum":0.0,"signed_sum":0.0,"y_sum":0.0,"y_sq_sum":0.0,"n":0})
                residual=group.y_pred-group.y_true; err=residual.abs()
                acc["abs_sum"]+=float(err.sum()); acc["sq_sum"]+=float(np.square(residual).sum())
                acc["signed_sum"]+=float(residual.sum()); acc["y_sum"]+=float(group.y_true.sum())
                acc["y_sq_sum"]+=float(np.square(group.y_true).sum()); acc["n"]+=len(group)
                station_stats=pd.DataFrame({"station":group.station_id.astype(str),"err":err}).groupby("station").err.agg(["sum","count"])
                for station,row in station_stats.iterrows():
                    acc["sum"][station]=acc["sum"].get(station,0.0)+float(row["sum"])
                    acc["count"][station]=acc["count"].get(station,0)+int(row["count"])
    metric_rows=[]
    for (cid,fold_name,h),acc in metric_acc.items():
        station_mae=[acc["sum"][s]/acc["count"][s] for s in acc["sum"]]
        metric_rows.append({"canonical_id":cid,"fold":fold_name,"horizon":h,
            "n_keys":acc["n"],"n_stations":len(station_mae),
            "mae_micro":acc["abs_sum"]/acc["n"] if acc["n"] else None,
            "mae_macro_station":float(np.mean(station_mae)) if station_mae else None,
            "rmse":float(np.sqrt(acc["sq_sum"]/acc["n"])) if acc["n"] else None,
            "bias":acc["signed_sum"]/acc["n"] if acc["n"] else None,
            "r2":(1-acc["sq_sum"]/(acc["y_sq_sum"]-acc["y_sum"]**2/acc["n"]))
                if acc["n"] and (acc["y_sq_sum"]-acc["y_sum"]**2/acc["n"])>0 else None})
    if metric_rows:
        metric_frame=pd.DataFrame(metric_rows)
        metric_frame.to_csv(output / "metrics_fold_horizon.csv", index=False)
        summaries=[]
        for cid, group in metric_frame.groupby("canonical_id"):
            complete=len(group)==len(selected_folds)*7
            summaries.append({"canonical_id":cid,"completed_fold_horizons":len(group),
                "primary_macro_station_mae":float(group.mae_macro_station.mean()) if complete else None,
                "status":"COMPLETE" if complete else "INCOMPLETE"})
        pd.DataFrame(summaries).to_csv(output / "summary.csv",index=False)
    paired = _paired_summary(output, config, verified_shards)
    if paired: pd.DataFrame(paired).to_csv(output / "paired_contrasts.csv", index=False)
    pd.DataFrame(fit_rows).to_csv(output / "fit_index.csv", index=False)
    (output / "failures.json").write_text(json.dumps(failures, indent=2, default=str), encoding="utf-8")
    expected_pairs = {(r.id, f) for r in canonical for f in selected_folds}
    completed_pairs = {(r["canonical_id"], r["fold"]) for r in fit_rows}
    run_index=[]
    failed_pairs={(f.get("id"),f.get("fold")) for f in failures}
    for logical in rows:
        canonical_id=logical.canonical_id
        for fold_name in selected_folds:
            complete=(canonical_id,fold_name) in completed_pairs and (canonical_id,fold_name) not in failed_pairs
            run_index.append({"logical_id":logical.id,"canonical_id":canonical_id,
                "fold":fold_name,"model":logical.model,"status":
                    ("NOT_SELECTED" if canonical_id not in selected_ids else "REUSED" if logical.reuse_of and complete else "COMPLETED" if complete else "FAILED_OR_INCOMPLETE"),
                "reused_from":logical.reuse_of})
    pd.DataFrame(run_index).to_csv(output / "run_index.csv",index=False)
    summary = {"status": "PARTIAL" if failures or not expected_pairs.issubset(completed_pairs) else "COMPLETE",
               "source_fingerprint": source.fingerprint, "folds": selected_folds,
               "canonical_fit_partitions_completed": len(fit_rows), "canonical_fold_pairs_completed": len(completed_pairs),
               "failures": len(failures), "prediction_rows": prediction_rows,
               "aliases": {r.id: r.canonical_id for r in rows if r.reuse_of},
               "created_at": datetime.now(timezone.utc).isoformat()}
    (output / "run_manifest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def sys_platform_windows() -> bool:
    import sys
    return sys.platform == "win32"


def plan_data(config: dict) -> dict:
    """Return exact fold and partition fit counts without fitting model weights."""
    from pm25_relationship.loader import load_analysis_view

    source = load_analysis_view(
        config["data"], config["manifest"], config["success_marker"],
        config.get("manifest_generation"),
        cache_dir=str(ROOT / "artifacts" / "stage1" / "plan_cache"),
    )
    if source.frame is None or source.status != "VERIFIED_SOURCE":
        raise RuntimeError(f"Dataset source blocked: {source.status}: {source.reason}")
    frame = source.frame.reset_index(drop=True)
    rows = build_registry()
    canonical = [row for row in rows if not row.reuse_of]
    min_samples = int(config["minimum_partition_train_samples"])
    fit_rows = []
    fold_info = {}
    scope_cache = {}

    for fold_name, fold in config["folds"].items():
        meta, info = _window_metadata(frame, fold, int(config["lookback_days"]))
        train_mask = meta.split.eq("train").to_numpy()
        valid_mask = meta.split.eq("validation").to_numpy()
        fold_info[fold_name] = {
            "train_windows": int(train_mask.sum()),
            "validation_windows": int(valid_mask.sum()),
            "train_origin_min": str(meta.loc[train_mask, "origin_date"].min().date()),
            "train_origin_max": str(meta.loc[train_mask, "origin_date"].max().date()),
            "validation_origin_min": str(meta.loc[valid_mask, "origin_date"].min().date()),
            "validation_origin_max": str(meta.loc[valid_mask, "origin_date"].max().date()),
        }
        for scope in ("global", "regional", "station_local"):
            try:
                labels = _partition_labels(info, frame, train_mask, valid_mask,
                                           scope, config, cutoff=fold[1])
                scope_cache[(fold_name, scope)] = (labels, None)
            except Exception as exc:
                scope_cache[(fold_name, scope)] = (None, f"{type(exc).__name__}: {exc}")

        for exp in canonical:
            labels, scope_error = scope_cache[(fold_name, exp.dataset_scope)]
            fit_per_partition = 7 if exp.strategy == "direct" else 1
            job = {"canonical_id": exp.id, "model": exp.model, "strategy": exp.strategy,
                   "dataset_scope": exp.dataset_scope, "fold": fold_name,
                   "fit_per_eligible_partition": fit_per_partition,
                   "train_windows": int(train_mask.sum()),
                   "validation_windows": int(valid_mask.sum()),
                   "partitions": [], "status": "PLANNED"}
            if scope_error:
                job.update(status="BLOCKED_PARTITIONING", reason=scope_error)
                fit_rows.append(job)
                continue
            train_parts = sorted(set(labels[train_mask].astype(str)))
            train_partition_labels = set(train_parts)
            assigned_validation = valid_mask & np.isin(labels.astype(str), list(train_partition_labels))
            job["unassigned_validation_windows"] = int(valid_mask.sum() - assigned_validation.sum())
            for partition in train_parts:
                in_partition = labels.astype(str) == partition
                train_n = int(np.sum(train_mask & in_partition))
                valid_n = int(np.sum(valid_mask & in_partition))
                eligible = train_n >= min_samples and valid_n > 0
                item = {"partition": partition, "train_windows": train_n,
                        "validation_windows": valid_n, "eligible": eligible,
                        "fit_count": fit_per_partition if eligible else 0}
                if train_n < min_samples:
                    item["blocked_reason"] = f"train_windows<{min_samples}"
                elif valid_n == 0:
                    item["blocked_reason"] = "no_validation_windows"
                job["partitions"].append(item)
            job["train_partition_count"] = len(train_parts)
            job["eligible_partition_count"] = sum(part["eligible"] for part in job["partitions"])
            job["fit_count"] = sum(part["fit_count"] for part in job["partitions"])
            if job["eligible_partition_count"] == 0:
                job["status"] = "BLOCKED_NO_ELIGIBLE_PARTITIONS"
            fit_rows.append(job)

    windows_blocked = [job for job in fit_rows if job["status"] != "PLANNED"]
    runtime_blockers = []
    if sys_platform_windows():
        for job in fit_rows:
            if job["model"] == "lightgbm" and job["status"] == "PLANNED":
                runtime_blockers.append({"canonical_id": job["canonical_id"], "fold": job["fold"],
                    "partition_fits": job["fit_count"],
                    "reason": "LightGBM CUDA build is Linux-only; run this job in the WSL CUDA environment"})
    total_fits = sum(job.get("fit_count", 0) for job in fit_rows)
    blocked_fit_count = sum(job["partition_fits"] for job in runtime_blockers)
    metadata = source.metadata or {}
    return {
        "status": "PLAN_COMPLETE_WITH_BLOCKERS" if windows_blocked or runtime_blockers else "PLAN_COMPLETE",
        "source": {"fingerprint": source.fingerprint, "data_uri": source.data_uri,
                   "csv_sha256": metadata.get("expected_csv_sha256"),
                   "csv_generation": metadata.get("generations", {}).get("csv"),
                   "verified_status": source.status},
        "data_rows": len(frame),
        "stations": int(frame.station_id.nunique()),
        "station_sites": int(frame[["station_id", "site_id"]].drop_duplicates().shape[0]),
        "date_min": str(pd.to_datetime(frame.date).min().date()),
        "date_max": str(pd.to_datetime(frame.date).max().date()),
        "folds": fold_info,
        "minimum_partition_train_samples": min_samples,
        "canonical_fold_jobs": len(fit_rows),
        "planned_fit_count": int(total_fits),
        "runtime_blocked_fit_count": int(blocked_fit_count),
        "runnable_fit_count_in_current_environment": int(total_fits - blocked_fit_count),
        "runtime_blockers": runtime_blockers,
        "partition_blocked_jobs": windows_blocked,
        "jobs": fit_rows,
    }
