from __future__ import annotations
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from .spectral import contiguous_runs

def _acf_pacf(values,lag,pacf_method):
    try:
        from statsmodels.tsa.stattools import acf,pacf
        return acf(values,nlags=lag,fft=True,missing="raise"),pacf(values,nlags=lag,method=pacf_method),"statsmodels"
    except ImportError:
        centered=values-values.mean(); denom=float(np.dot(centered,centered))
        ac=np.array([1.0]+[float(np.dot(centered[k:],centered[:-k])/denom) for k in range(1,lag+1)])
        # Levinson–Durbin partial autocorrelation recursion (Yule–Walker form).
        pac=np.zeros(lag+1); pac[0]=1.0; phi=np.zeros((lag+1,lag+1)); error=1.0
        for k in range(1,lag+1):
            numerator=ac[k]-sum(phi[k-1,j]*ac[k-j] for j in range(1,k))
            reflection=numerator/max(error,np.finfo(float).eps); phi[k,k]=reflection
            for j in range(1,k): phi[k,j]=phi[k-1,j]-reflection*phi[k-1,k-j]
            error*=max(0.0,1-reflection**2); pac[k]=reflection
        return ac,pac,"numpy_yule_walker_fallback"

def acf_pacf_by_run(frame: pd.DataFrame, source: str, max_lag=90, min_run=30, pacf_method="ywm") -> pd.DataFrame:
    rows=[]
    for run_id,run in enumerate(contiguous_runs(frame,source),1):
        values=pd.to_numeric(run[source],errors="coerce").to_numpy(float)
        if len(values)<min_run: continue
        lag=min(max_lag,len(values)//2-1)
        if lag<1: continue
        if np.ptp(values)==0:
            av=pv=np.full(lag+1,np.nan)
            implementation="CONSTANT_SIGNAL"
        else:
            av,pv,implementation=_acf_pacf(values,lag,pacf_method)
        for k in range(lag+1): rows.append({"station_id":run.station_id.iloc[0],"site_id":run.site_id.iloc[0],"segment_id":run.segment_id.iloc[0],"run_id":run_id,"run_length":len(values),"source":source,"lag_days":k,"acf":float(av[k]),"pacf":float(pv[k]),"pacf_method":pacf_method,"implementation":implementation})
    return pd.DataFrame(rows)

def fit_monthly_anomalies(train: pd.DataFrame, apply: pd.DataFrame, columns: list[str], min_station_month=30) -> tuple[pd.DataFrame,pd.DataFrame]:
    """Fit monthly climatologies on train only, then apply to any later rows."""
    train=train.copy(); apply=apply.copy()
    train["_date"]=pd.to_datetime(train.date); apply["_date"]=pd.to_datetime(apply.date)
    train["_month"]=train._date.dt.month; apply["_month"]=apply._date.dt.month
    global_mean=train.groupby(["_month"],sort=False)[columns].mean()
    station_mean=train.groupby(["station_id","_month"],sort=False)[columns].mean()
    station_count=train.groupby(["station_id","_month"],sort=False)[columns].count()
    fallback_rows=[]
    for col in columns:
        key=pd.MultiIndex.from_arrays([apply.station_id,apply._month])
        mu=station_mean[col].reindex(key).to_numpy(copy=True)
        cnt=station_count[col].reindex(key).to_numpy(copy=True)
        fallback=~np.isfinite(mu)|(cnt<min_station_month)
        gmu=global_mean[col].reindex(apply._month).to_numpy()
        mu[fallback]=gmu[fallback]
        apply[f"{col}_monthly_anomaly"]=pd.to_numeric(apply[col],errors="coerce").to_numpy()-mu
        fallback_rows.append({"feature":col,"fallback_rows":int(fallback.sum()),"status":"TRAIN_FIT_ONLY"})
    return apply.drop(columns=["_date","_month"]),pd.DataFrame(fallback_rows)

def lag_horizon_table(frame: pd.DataFrame, source: str, horizons=range(1,8), max_lag=30, target_columns: dict[int,str]|None=None) -> pd.DataFrame:
    """Exact calendar joins within station/site/segment; no row-shift across gaps."""
    keys=["station_id","site_id","segment_id"]
    target_columns=target_columns or {h:f"target_pm25_t{h}" for h in horizons}
    dates = pd.to_datetime(frame.date).to_numpy(dtype="datetime64[D]").astype(np.int64)
    series = frame.groupby(keys,sort=False,dropna=False).ngroup().to_numpy()
    # Leave a gap wider than the largest lag between consecutive series.
    stride = int(np.ptp(dates))+max_lag+1 if dates.size else 1
    index = pd.Index(series*stride+dates)
    if not index.is_unique:
        raise ValueError("Duplicate series/date keys prevent calendar lag lookup")
    values = frame[source].to_numpy(dtype=float)
    targets = {h:frame[target_columns[h]].to_numpy(dtype=float) for h in horizons}
    rows=[]
    for k in range(max_lag+1):
        positions = index.get_indexer(index-k)
        x = values[positions]
        valid = (positions>=0)&np.isfinite(x)
        for h,y in targets.items():
            use = valid & np.isfinite(y)
            xv,yv=x[use],y[use]
            n=len(xv)
            if n>=3 and np.ptp(xv)>0 and np.ptp(yv)>0:
                pr=float(pearsonr(xv,yv).statistic)
                sr=float(spearmanr(xv,yv).statistic)
                status="OK"
            else:
                pr=sr=None
                status="INSUFFICIENT_DATA" if n<3 else "CONSTANT"
            rows.append({"source":source,"lag_days":k,"horizon":h,"separation_days":k+h,"n_pair_valid":n,"pearson":pr,"spearman":sr,"status":status})
    return pd.DataFrame(rows).sort_values(["horizon","lag_days"],ignore_index=True)

def add_target_monthly_anomalies(frame: pd.DataFrame, train_mask: pd.Series, columns: list[str], min_station_month=30) -> tuple[pd.DataFrame,pd.DataFrame]:
    train=frame.loc[train_mask]
    transformed,audit=fit_monthly_anomalies(train,frame,columns,min_station_month)
    out=transformed.copy(); keys=["station_id","site_id","segment_id"]
    source_index=out.assign(_date=pd.to_datetime(out.date)).set_index([*keys,"_date"])
    for h in range(1,8):
        label=f"target_pm25_t{h}"; target_col=label+"_anomaly"
        origin=pd.to_datetime(out.date); dates=origin+pd.Timedelta(days=h)
        target_keys=out[keys].copy(); target_keys["_date"]=dates
        idx=pd.MultiIndex.from_frame(target_keys[[*keys,"_date"]])
        out[target_col]=source_index.pm25_monthly_anomaly.reindex(idx).to_numpy()
        # Suppress anomalies where the upstream label is unavailable or crosses holdout.
        if label in out: out.loc[out[label].isna(),target_col]=np.nan
    return out,audit

def lookback_coverage(frame: pd.DataFrame, source: str, windows=(7,14,28,30,56,60,90,180)) -> pd.DataFrame:
    rows=[]
    for (station,site,segment),g in frame.sort_values("date").groupby(["station_id","site_id","segment_id"],sort=False):
        g=g.copy(); g["date"]=pd.to_datetime(g.date); g=g.drop_duplicates("date").set_index("date")
        calendar=pd.date_range(g.index.min(),g.index.max(),freq="D"); observed=pd.Series(0,index=calendar,dtype="int8"); observed.loc[g.index]=1
        values=pd.to_numeric(g[source],errors="coerce").reindex(calendar); strict=values.notna().astype("int8")
        actual_dates=pd.DatetimeIndex(g.index)
        for n in windows:
            date_valid=observed.rolling(n,min_periods=n).sum().eq(n)
            source_valid=strict.rolling(n,min_periods=n).sum().eq(n)
            date_valid=date_valid.reindex(actual_dates,fill_value=False); source_valid=source_valid.reindex(actual_dates,fill_value=False)
            rows.append({"station_id":station,"site_id":site,"segment_id":segment,"source":source,"window_days":n,"n_origins":len(g),"n_calendar_history_valid":int(date_valid.sum()),"n_strict_history_valid":int(source_valid.sum()),"calendar_history_coverage":float(date_valid.mean()) if len(date_valid) else None,"strict_history_coverage":float(source_valid.mean()) if len(source_valid) else None})
    return pd.DataFrame(rows)
