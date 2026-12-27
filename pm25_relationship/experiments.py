from __future__ import annotations
import numpy as np
import pandas as pd

from .registry import FOURIER,SPECTRAL
from .registry import source_group

ORIGINAL=["pm25","lat","long","temperature_avg","temperature_min","temperature_max","humidity_avg","humidity_min","humidity_max","pressure_avg","pressure_min","pressure_max","wind_speed_avg","wind_speed_max","rainfall","sunshine_duration","wind_direction_10m_dominant","hotspot_count_2km","hotspot_count_20km","co_mean_kgkg","co_9h_max_kgkg","aod550_mean"]
# This list is resolved by name against manifest.features; no positional column slicing is used.
def resolve_experiments(features: list[str]) -> dict[str,list[str]]:
    original=[n for n in features if n not in FOURIER and n not in SPECTRAL]
    sets={"A00":original,"A01":original+FOURIER,"A02":original+[n for n in SPECTRAL if n.startswith("pm25_fft_")],"A03":original+FOURIER+[n for n in SPECTRAL if n.startswith("pm25_fft_")],"A04":original+SPECTRAL,"A05":original+FOURIER+SPECTRAL}
    for key,names in sets.items():
        missing=set(names)-set(features)
        if missing: raise ValueError(f"Experiment {key} contains names absent from manifest: {sorted(missing)}")
    return sets

def resolve_all_experiments(features: list[str]) -> dict[str,list[str]]:
    """Resolve the predefined A/B/C/D input sets strictly by manifest names."""
    sets=resolve_experiments(features)
    original=sets["A00"]
    fft_sources={"PM25":"pm25","Wind":"wind_speed_avg","Rain":"rainfall","Hotspot20":"hotspot_count_20km","CO":"co_mean_kgkg","AOD":"aod550_mean"}
    sets["B00"]=sets["A01"]
    for i,(label,source) in enumerate(fft_sources.items(),1):
        sets[f"B{i:02d}"]=sets["A01"]+[n for n in SPECTRAL if n.startswith(source+"_fft_")]
    sets["B07"]=sets["A05"]
    sets["C00"]=sets["A01"]
    sets["C01"]=sets["A01"]+[n for n in SPECTRAL if "_28d_" in n]
    sets["C02"]=sets["A01"]+[n for n in SPECTRAL if "_56d_" in n]
    sets["C03"]=sets["A05"]
    for group in (f"G{i:02d}" for i in range(1,14)):
        excluded={n for n in sets["A05"] if source_group(n)==group}
        sets[f"D_{group}"]=[n for n in sets["A05"] if n not in excluded]
    for name,members in sets.items():
        if len(members)!=len(set(members)): raise ValueError(f"Experiment {name} has duplicate feature names")
        missing=set(members)-set(features)
        if missing: raise ValueError(f"Experiment {name} contains names absent from manifest: {sorted(missing)}")
    # Alias equality checks required by the analysis contract.
    for left,right in (("B00","C00"),("B01","A03"),("B07","C03")):
        if sets[left]!=sets[right]: raise ValueError(f"Experiment alias mismatch: {left} != {right}")
    return sets

def add_history_controls(frame: pd.DataFrame) -> pd.DataFrame:
    """Temporary H/M control features, causal and constrained to complete windows."""
    sources=("pm25","wind_speed_avg","rainfall","hotspot_count_20km","co_mean_kgkg","aod550_mean")
    keys=["station_id","site_id","segment_id"]
    order=frame[keys+["date"]].copy()
    order["date"]=pd.to_datetime(order.date)
    order=order.sort_values(keys+["date"])
    starts=order[keys].ne(order[keys].shift()).any(axis=1) | order.date.diff().ne(pd.Timedelta(days=1))
    run=starts.astype("int64").cumsum()
    controls={}
    for src in sources:
        if src not in frame: continue
        numeric=pd.to_numeric(frame.loc[order.index,src],errors="coerce").replace([np.inf,-np.inf],np.nan)
        for window in (28,56):
            roll=numeric.groupby(run,sort=False).rolling(window,min_periods=window)
            stats={"mean":roll.mean().droplevel(0),"std":roll.std(ddof=0).droplevel(0),
                   "min":roll.min().droplevel(0),"max":roll.max().droplevel(0)}
            days=np.arange(window,dtype=float)-(window-1)/2
            weights=days/np.dot(days,days)
            stats["slope"]=roll.apply(lambda values: np.dot(values-values[0],weights),raw=True).droplevel(0)
            complete=stats["mean"].notna()
            constant=stats["min"].eq(stats["max"])&complete
            for metric,values in stats.items(): controls[f"{src}_history_{window}d_{metric}"]=values
            controls[f"{src}_history_{window}d_valid"]=complete.astype("int8")
            controls[f"{src}_history_{window}d_constant"]=constant.astype("int8")
    return pd.concat([frame,pd.DataFrame(controls,index=frame.index)],axis=1)

def resolve_history_experiments(features: list[str], temporary: list[str]) -> dict[str,list[str]]:
    sets=resolve_experiments(features); a01=sets["A01"]; a05=sets["A05"]
    stats=[n for n in temporary if n.endswith(("_mean","_std","_min","_max","_slope"))]
    flags=[n for n in temporary if n.endswith(("_valid","_constant"))]
    if len(stats)!=60 or len(flags)!=24: raise ValueError(f"Expected 60 history statistics and 24 window flags; got {len(stats)} and {len(flags)}")
    return {"H00":a01+stats,"H01":a05+stats,"M00":a01+flags,"M01":a05+flags}

def score_predictions(frame: pd.DataFrame, pred_col: str="y_pred") -> dict:
    d=frame.dropna(subset=["y_true",pred_col]).copy()
    if d.empty: return {"n_keys":0,"n_stations":0,"mae_micro":None,"mae_macro":None,"rmse":None,"bias":None}
    e=d[pred_col]-d.y_true
    return {"n_keys":len(d),"n_stations":d.station_id.nunique(),"mae_micro":float(e.abs().mean()),"mae_macro":float(e.abs().groupby(d.station_id).mean().mean()),"rmse":float(np.sqrt(np.mean(e**2))),"bias":float(e.mean())}

def paired_block_bootstrap(frame: pd.DataFrame, reference: str, candidate: str, block_days=28, n_boot=500, seed=42, calendar_dates=None, xp=np) -> dict:
    """Compute the same paired station macro gains via date multiplicities."""
    from .compute import host
    d=frame.dropna(subset=["y_true",reference,candidate,"origin_date","station_id","fold"])
    if d.empty: return {"gain":None,"ci_low":None,"ci_high":None,"status":"NO_COMMON_KEYS"}
    if block_days<1 or n_boot<1: raise ValueError("block_days and n_boot must be positive")
    rng=np.random.default_rng(seed)
    gains, replicates=[], []
    for _,g in d.groupby("fold",sort=True):
        origins=pd.DatetimeIndex(g.origin_date)
        days=pd.DatetimeIndex(calendar_dates) if calendar_dates is not None else pd.date_range(origins.min(),origins.max())
        date=days.get_indexer(origins)
        if (date<0).any(): raise ValueError("Bootstrap calendar omits prediction dates")
        station,names=pd.factorize(g.station_id)
        delta=(g[reference]-g.y_true).abs()-(g[candidate]-g.y_true).abs()
        index=date*len(names)+station
        shape=(len(days),len(names))
        sums=np.bincount(index,weights=delta,minlength=len(days)*len(names)).reshape(shape)
        counts=np.bincount(index,minlength=sums.size).reshape(shape)
        gains.append((sums.sum(axis=0)/counts.sum(axis=0)).mean())
        width=min(block_days,len(days))
        blocks=(len(days)+width-1)//width
        starts=rng.integers(0,len(days)-width+1,size=(n_boot,blocks))
        positions=(starts[:,:,None]+np.arange(width)).reshape(n_boot,-1)
        offsets=np.arange(n_boot)[:,None]*len(days)
        weights=np.bincount((positions+offsets).ravel(),minlength=n_boot*len(days)).reshape(n_boot,-1)
        w=xp.asarray(weights,dtype=xp.float64)
        n=w @ xp.asarray(counts,dtype=xp.float64)
        total=w @ xp.asarray(sums)
        active=(n>0).sum(axis=1)
        means=(total/xp.maximum(n,1)).sum(axis=1)/xp.maximum(active,1)
        replicates.append(host(xp.where(active>0,means,xp.nan)))
    draws=np.nanmean(replicates,axis=0)
    low,high=np.nanpercentile(draws,[2.5,97.5])
    return {"gain":float(np.mean(gains)),"ci_low":float(low),"ci_high":float(high),"status":"OK"}
