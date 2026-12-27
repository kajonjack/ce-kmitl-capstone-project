from __future__ import annotations
from time import perf_counter
import numpy as np
import pandas as pd

KEY=("fold","model","experiment","series_id","origin_date","horizon","target_date")
PARAMETERS={"objective":"regression_l1","n_estimators":300,"learning_rate":0.05,"num_leaves":31,"max_depth":-1,"verbosity":-1,"n_jobs":1,"random_state":42,"deterministic":True,"force_col_wise":True}

def _series_id(frame: pd.DataFrame) -> pd.Series:
    return frame.station_id.astype("string")+"::"+frame.site_id.astype("string")+"::"+frame.segment_id.astype("string")

def persistence_predictions(frame: pd.DataFrame, horizon: int, fold: str, eligible: pd.Series) -> pd.DataFrame:
    dates=pd.to_datetime(frame.date); target_date=dates+pd.to_timedelta(horizon,unit="D")
    valid=eligible & frame[f"target_pm25_t{horizon}"].notna()
    prediction=pd.to_numeric(frame.loc[valid,"pm25"],errors="coerce")
    reason=pd.Series(index=prediction.index,dtype="string"); reason.loc[prediction.isna()]="MISSING_PM25_AT_ORIGIN"
    return pd.DataFrame({"fold":fold,"model":"persistence","experiment":"P00","series_id":_series_id(frame)[valid],"station_id":frame.station_id[valid],"segment_id":frame.segment_id[valid],"origin_date":dates[valid],"horizon":horizon,"target_date":target_date[valid],"y_true":pd.to_numeric(frame.loc[valid,f"target_pm25_t{horizon}"],errors="coerce"),"y_pred":prediction,"eligible":True,"reason":reason})

def fit_predict_lightgbm(frame: pd.DataFrame, features: list[str], horizon: int, fold: str, experiment: str, train_mask: pd.Series, valid_mask: pd.Series, seed: int=42, *, compute=None, numeric=None) -> tuple[pd.DataFrame,dict]:
    try: from lightgbm import LGBMRegressor
    except ImportError as exc: raise RuntimeError("Install lightgbm to run predictive experiments") from exc
    if not features or len(features)!=len(set(features)): raise ValueError("Feature list must be nonempty and duplicate-free")
    missing=sorted(set(features)-set(frame.columns))
    if missing: raise ValueError(f"Experiment {experiment} features absent from input: {missing}")
    dates=pd.to_datetime(frame.date); target_date=dates+pd.to_timedelta(horizon,unit="D")
    target=f"target_pm25_t{horizon}"
    y_all=pd.to_numeric(frame[target],errors="coerce")
    y_finite=np.isfinite(y_all)
    tr=train_mask & y_finite
    va=valid_mask & y_finite
    if (target_date[tr].dt.year>2024).any() or (target_date[va].dt.year>2024).any(): raise ValueError("2025+ labels are forbidden in model training and validation")
    X=numeric[features] if numeric is not None else frame[features].apply(pd.to_numeric,errors="coerce").replace([np.inf,-np.inf],np.nan)
    if not tr.any(): raise ValueError(f"No eligible training rows for {fold}/{experiment}/h{horizon}")
    params={**PARAMETERS,"random_state":seed}
    if compute:
        params.update(device_type=compute["lightgbm"], n_jobs=compute["workers"],
                      deterministic=compute["lightgbm"]=="cpu")
    model=LGBMRegressor(**params)
    start=perf_counter(); model.fit(X.loc[tr],y_all.loc[tr]); fit_seconds=perf_counter()-start
    start=perf_counter(); prediction=model.predict(X.loc[va]) if va.any() else np.array([]); predict_seconds=perf_counter()-start
    result=pd.DataFrame({"fold":fold,"model":"LightGBM","experiment":experiment,"series_id":_series_id(frame)[va],"station_id":frame.station_id[va],"segment_id":frame.segment_id[va],"origin_date":dates[va],"horizon":horizon,"target_date":target_date[va],"y_true":y_all[va],"y_pred":prediction,"eligible":True,"reason":None})
    audit={"fold":fold,"horizon":horizon,"experiment":experiment,"feature_count":len(features),"train_rows":int(tr.sum()),"validation_rows":int(va.sum()),"train_stations":int(frame.loc[tr,"station_id"].nunique()),"validation_stations":int(frame.loc[va,"station_id"].nunique()),"fit_seconds":fit_seconds,"predict_seconds":predict_seconds,"parameters":params}
    if experiment == "A05" and va.any():
        # LightGBM's native pred_contrib returns TreeSHAP values plus the base
        # value. Sample validation rows deterministically and retain two distinct
        # group summaries: mean(sum(abs(phi))) and mean(abs(sum(phi))).
        from .registry import source_group
        valid_positions=np.flatnonzero(va.to_numpy())
        rng=np.random.default_rng(seed)
        if len(valid_positions)>1000:
            valid_positions=np.sort(rng.choice(valid_positions,1000,replace=False))
        contributions=model.booster_.predict(X.iloc[valid_positions],pred_contrib=True,num_threads=params["n_jobs"])
        phi=np.asarray(contributions)[:,:len(features)]
        baseline=np.asarray(contributions)[:,-1]
        pred_sample=np.asarray(prediction)[np.searchsorted(np.flatnonzero(va.to_numpy()),valid_positions)]
        groups={}
        for i,name in enumerate(features): groups.setdefault(source_group(name),[]).append(i)
        summaries=[]
        for group,indices in groups.items():
            values=phi[:,indices]
            summaries.append({"fold":fold,"horizon":horizon,"experiment":experiment,"source_group":group,
                "n_features":len(indices),"n_rows":len(valid_positions),
                "mean_sum_abs_phi":float(np.abs(values).sum(axis=1).mean()),
                "mean_abs_sum_phi":float(np.abs(values.sum(axis=1)).mean()),
                "mean_signed_sum_phi":float(values.sum(axis=1).mean()),
                "additivity_max_abs_error":float(np.max(np.abs(phi.sum(axis=1)+baseline-pred_sample)))})
        audit["attribution_status"]="TREE_SHAP_NATIVE"
        audit["attribution_mode"]="LightGBM pred_contrib; deterministic validation sample <=1000"
        audit["shap_group_summary"]=summaries
    else:
        audit["attribution_status"]="NOT_APPLICABLE"
    return result,audit

def validate_predictions(predictions: pd.DataFrame) -> dict:
    key=["fold","model","experiment","series_id","origin_date","horizon","target_date"]
    duplicated=predictions.duplicated(key,keep=False)
    if duplicated.any(): raise ValueError(f"Duplicate prediction keys: {predictions.loc[duplicated,key].head(10).to_dict('records')}")
    if predictions.empty: return {"rows":0,"status":"EMPTY"}
    target_dates=pd.to_datetime(predictions.origin_date)+pd.to_timedelta(predictions.horizon,unit="D")
    if not target_dates.eq(pd.to_datetime(predictions.target_date)).all(): raise ValueError("Prediction target_date does not equal origin_date + horizon")
    if (target_dates.dt.year>2024).any(): raise ValueError("Prediction table includes target dates in holdout year 2025+")
    return {"rows":len(predictions),"unique_keys":True,"horizons":sorted(predictions.horizon.unique().tolist()),"status":"OK"}
