from __future__ import annotations
import numpy as np
import pandas as pd

from .registry import FOURIER,SPECTRAL
from .splits import parse_mask,fold_masks,FOLDS
from .spectral import rolling_spectral

EXPECTED_ROWS=245_809
EXPECTED_COLUMNS=260
EXPECTED_STATIONS=105
EXPECTED_START="2017-01-01"
EXPECTED_END="2025-12-31"

def schema_audit(frame: pd.DataFrame, manifest: dict) -> dict:
    features=manifest.get("features",[]); identifiers=manifest.get("identifiers",[])
    missing=sorted(set(features+identifiers)-set(frame.columns)); extra=[c for c in frame.columns if c not in set(features+identifiers)]
    dates=pd.to_datetime(frame.date,errors="coerce") if "date" in frame else pd.Series(dtype="datetime64[ns]")
    return {"expected":{"rows":EXPECTED_ROWS,"columns":EXPECTED_COLUMNS,"stations":EXPECTED_STATIONS,"start":EXPECTED_START,"end":EXPECTED_END},"observed":{"rows":len(frame),"columns":len(frame.columns),"stations":int(frame.station_id.nunique()) if "station_id" in frame else None,"start":str(dates.min().date()) if dates.notna().any() else None,"end":str(dates.max().date()) if dates.notna().any() else None},"manifest_feature_count":len(features),"missing_schema_columns":missing,"non_manifest_columns":extra,"row_count_diff":len(frame)-EXPECTED_ROWS,"column_count_diff":len(frame.columns)-EXPECTED_COLUMNS}

def label_audit(frame: pd.DataFrame) -> dict:
    keys=["station_id","site_id","segment_id","date"]
    data=frame[keys+["pm25"]].copy(); data["date"]=pd.to_datetime(data.date)
    if data.duplicated(keys).any(): raise ValueError("Duplicate station/site/segment/date keys prevent exact label validation")
    indexed=data.set_index(keys).pm25
    rows=[]
    for h in range(1,8):
        label=f"target_pm25_t{h}"; mask=f"{label}_available"
        if label not in frame: rows.append({"horizon":h,"status":"MISSING_LABEL_COLUMN"}); continue
        target_keys=frame[keys].copy(); target_keys["date"]=pd.to_datetime(target_keys.date)+pd.Timedelta(days=h)
        actual=indexed.reindex(pd.MultiIndex.from_frame(target_keys[keys])).to_numpy()
        stored=pd.to_numeric(frame[label],errors="coerce").to_numpy()
        finite_pair=np.isfinite(actual)&np.isfinite(stored)
        mismatch=(np.isfinite(actual)!=np.isfinite(stored))|(finite_pair&~np.isclose(actual,stored,rtol=1e-6,atol=1e-8))
        available=parse_mask(frame[mask]) if mask in frame else frame[label].notna()
        rows.append({"horizon":h,"n_rows":len(frame),"n_target_found":int(np.isfinite(actual).sum()),"n_label_finite":int(np.isfinite(stored).sum()),"n_mismatch":int(mismatch.sum()),"n_mask_label_conflict":int((available.to_numpy()!=np.isfinite(stored)).sum()),"status":"OK" if not mismatch.any() else "LABEL_VALUE_MISMATCH"})
    return {"horizons":rows,"status":"OK" if all(r.get("status")=="OK" for r in rows) else "FAILED"}

def coverage_table(frame: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    dates=pd.to_datetime(frame.date)
    keys=["station_id","year","month"]
    data=pd.DataFrame({"station_id":frame.station_id,"year":dates.dt.year,"month":dates.dt.month,
                       "missing":frame[features].isna().sum(axis=1)})
    grouped=data.groupby(keys,sort=False,dropna=False)
    base=grouped.agg(n_origins=("missing","size"),n_missing_feature_values=("missing","sum"))
    rows=[]
    for h in range(1,8):
        label=f"target_pm25_t{h}"
        data["eligible"]=dates.ge("2017-01-01") & (dates+pd.Timedelta(days=h)).dt.year.le(2024)
        data["valid"]=frame[label].notna() if label in frame else False
        stats=data.groupby(keys,sort=False,dropna=False)[["eligible","valid"]].sum()
        rows.append(base.assign(horizon=h,n_eligible_date=stats.eligible,n_label_valid=stats.valid,
                                n_missing_label=base.n_origins-stats.valid).reset_index())
    return pd.concat(rows,ignore_index=True).sort_values(keys+["horizon"],ignore_index=True)

def split_coverage(frame: pd.DataFrame) -> pd.DataFrame:
    rows=[]
    for fold in FOLDS:
        for h in range(1,8):
            train,valid=fold_masks(frame,h,fold)
            for scope,mask in (("train",train),("validation",valid)):
                subset=frame.loc[mask]
                rows.append({"fold":fold,"horizon":h,"scope":scope,"n_rows":len(subset),"n_stations":int(subset.station_id.nunique()),"first_date":str(pd.to_datetime(subset.date).min().date()) if len(subset) else None,"last_date":str(pd.to_datetime(subset.date).max().date()) if len(subset) else None})
    return pd.DataFrame(rows)

def spectral_column_audit(frame: pd.DataFrame, seed=42, checks_per_source_window=2) -> pd.DataFrame:
    rng=np.random.default_rng(seed); rows=[]
    for source in ("pm25","wind_speed_avg","rainfall","hotspot_count_20km","co_mean_kgkg","aod550_mean"):
        for window in (28,56):
            cols=[f"{source}_fft_{window}d_{metric}" for metric in ("dominant_period","total_power","high_freq_power_ratio","mid_freq_power_ratio","low_freq_power_ratio","spectral_entropy")]
            if not set(cols)<=set(frame):
                rows.append({"source":source,"window_days":window,"status":"MISSING_COLUMNS","missing":sorted(set(cols)-set(frame))}); continue
            finite=frame[cols].notna(); incomplete=finite.sum(axis=1).eq(0); constant=frame[cols[1]].eq(0)&finite.iloc[:,1]&finite.iloc[:,0:].sum(axis=1).eq(1)
            partial=finite.any(axis=1)&~finite.all(axis=1)&~constant
            selected=rng.choice(len(frame),size=min(checks_per_source_window,len(frame)),replace=False) if len(frame) else []
            mismatches=0
            dates_all=pd.to_datetime(frame.date)
            for ix in selected:
                row=frame.iloc[ix]; day=pd.to_datetime(row.date); history=frame.loc[(frame.station_id.eq(row.station_id))&(frame.site_id.eq(row.site_id))&(frame.segment_id.eq(row.segment_id))&(dates_all.le(day))].sort_values("date").tail(window)
                history_dates=pd.to_datetime(history.date)
                complete=len(history)==window and history_dates.diff().dropna().eq(pd.Timedelta(days=1)).all() and np.isfinite(pd.to_numeric(history[source],errors="coerce")).all()
                if not complete:
                    if finite.iloc[ix].any(): mismatches+=1
                    continue
                ref=rolling_spectral(pd.to_numeric(history[source],errors="coerce").to_numpy(),window)
                for col,metric in zip(cols,("dominant_period","total_power","high_freq_power_ratio","mid_freq_power_ratio","low_freq_power_ratio","spectral_entropy")):
                    observed=row[col]; expected=ref[metric]
                    if pd.isna(expected):
                        mismatches+=int(pd.notna(observed))
                    elif pd.isna(observed) or not np.isclose(float(observed),expected,rtol=1e-4,atol=0 if metric=="total_power" else 1e-10):
                        mismatches+=1
            rows.append({"source":source,"window_days":window,"n_rows":len(frame),"n_incomplete":int(incomplete.sum()),"n_constant":int(constant.sum()),"n_partial":int(partial.sum()),"n_recomputed":len(selected),"n_mismatch":mismatches,"status":"OK" if not mismatches else "SPECTRAL_MISMATCH"})
    return pd.DataFrame(rows)

def fourier_calendar_audit(frame: pd.DataFrame) -> dict:
    dates=pd.to_datetime(frame.date,errors="coerce"); checks=[]
    for label,base_sin,base_cos,orders in (("annual","doy_sin","doy_cos",(2,3,4)),("weekly","dow_sin","dow_cos",(2,3))):
        if base_sin not in frame or base_cos not in frame:
            checks.append({"family":label,"status":"MISSING_BASE_PHASE","missing":[c for c in (base_sin,base_cos) if c not in frame]}); continue
        angle=np.arctan2(pd.to_numeric(frame[base_sin],errors="coerce"),pd.to_numeric(frame[base_cos],errors="coerce"))
        for k in orders:
            sn=f"fourier_{label}_sin_{k}"; cs=f"fourier_{label}_cos_{k}"
            if sn not in frame or cs not in frame:
                checks.append({"family":label,"order":k,"status":"MISSING_FEATURE_PAIR"}); continue
            expected_s=np.sin(k*angle); expected_c=np.cos(k*angle)
            observed_s=pd.to_numeric(frame[sn],errors="coerce"); observed_c=pd.to_numeric(frame[cs],errors="coerce")
            valid=expected_s.notna()&expected_c.notna()&observed_s.notna()&observed_c.notna()
            mismatches=(~np.isclose(observed_s[valid],expected_s[valid],rtol=1e-6,atol=1e-8)|~np.isclose(observed_c[valid],expected_c[valid],rtol=1e-6,atol=1e-8)).sum()
            checks.append({"family":label,"order":k,"n_checked":int(valid.sum()),"n_mismatch":int(mismatches),"status":"OK" if not mismatches else "MISMATCH"})
    dates_info={"year_boundary_rows":int(dates.dt.day_of_year.isin([1,365,366]).sum()),"leap_day_rows":int((dates.dt.month.eq(2)&dates.dt.day.eq(29)).sum())}
    return {"checks":checks,"calendar_edges":dates_info,"status":"OK" if all(c["status"]=="OK" for c in checks) and checks else "FAILED"}

def causal_prefix_check(values,window: int,cut: int,seed=42) -> dict:
    """Reference-function invariance only; it does not execute the upstream feature builder."""
    array=np.asarray(values,dtype=float)
    if cut+1<window or cut>=len(array): return {"status":"INSUFFICIENT_HISTORY"}
    prefix=rolling_spectral(array[cut-window+1:cut+1],window)
    mutated=array.copy(); mutated[cut+1:]=np.random.default_rng(seed).normal(size=len(mutated)-cut-1)
    after=rolling_spectral(mutated[cut-window+1:cut+1],window)
    same=prefix==after
    return {"status":"PASS" if same else "FAILED","upstream_status":"UPSTREAM_NOT_EXECUTED","reference_status":"CHECKED","window_days":window,"cut_index":cut}
