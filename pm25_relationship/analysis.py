from __future__ import annotations
import numpy as np
import pandas as pd

from .statistics import feature_target_table, correlation_pairs
from .splits import split_audit

REQUIRED_IDS=("station_id","site_id","date","segment_id","station_name")

def validate_analysis_frame(frame: pd.DataFrame, features: list[str]) -> dict:
    required=set(REQUIRED_IDS)|set(features)|{f"target_pm25_t{h}" for h in range(1,8)}
    missing=sorted(required-set(frame.columns))
    if missing: raise ValueError(f"Dataset columns missing from schema: {missing}")
    dates=pd.to_datetime(frame.date,errors="raise")
    if dates.dt.year.max()>2024: raise ValueError("Analysis view contains 2025 or later rows")
    keys=["station_id","site_id","date"]
    dup=frame.duplicated(keys,keep=False)
    if dup.any(): raise ValueError(f"Duplicate observation keys: {frame.loc[dup,keys].head(10).to_dict('records')}")
    station_site=frame.groupby("station_id",dropna=False).site_id.nunique(dropna=False)
    return {"rows":len(frame),"stations":int(frame.station_id.nunique()),"duplicate_keys":0,"station_site_changes":station_site[station_site.gt(1)].to_dict(),"date_start":str(dates.min().date()),"date_end":str(dates.max().date())}

def run_eda(frame: pd.DataFrame, features: list[str], min_corr_pairs=100) -> dict:
    """Pooled exploratory statistics on 2017–2023 with target dates capped at 2023."""
    dates=pd.to_datetime(frame.date)
    eda=frame.loc[dates.dt.year.between(2017,2023)].copy()
    for h in range(1,8):
        target_dates=pd.to_datetime(eda.date)+pd.to_timedelta(h,unit="D")
        eda.loc[target_dates.dt.year.gt(2023),f"target_pm25_t{h}"]=np.nan
    return {"feature_target":feature_target_table(eda,features,min_n=min_corr_pairs),"feature_pairs":correlation_pairs(eda,features,min_n=min_corr_pairs),"split_audit":split_audit(frame),"eda_rows":len(eda)}
