from __future__ import annotations
import numpy as np
import pandas as pd
from scipy.stats import rankdata

def _discrete_feature(name: str) -> bool:
    low=name.lower()
    if "_fft_" in low:
        return low.endswith("_dominant_period")
    if "_roll_mean_" in low or "_roll_std_" in low:
        return False
    return ("missing" in low or "imputed" in low or "_flag" in low or "_present" in low
            or "_event" in low or "count" in low or low in {"year","year_index","month","day","day_of_week","day_of_year","week_of_year","quarter"}
            or "dominant_period" in low)

def pair_association(x: pd.Series, y: pd.Series, min_n: int=100) -> dict:
    xv=pd.to_numeric(x,errors="coerce").to_numpy(dtype=float); yv=pd.to_numeric(y,errors="coerce").to_numpy(dtype=float)
    valid=np.isfinite(xv)&np.isfinite(yv); xv=xv[valid]; yv=yv[valid]
    n=len(xv); out={"n_pair_valid":n,"pearson":None,"spearman":None,"status":"OK"}
    if n<min_n: out["status"]="INSUFFICIENT_DATA"; return out
    if np.ptp(xv)==0 or np.ptp(yv)==0: out["status"]="CONSTANT"; return out
    def correlation(a,b):
        a=a-a.mean(); b=b-b.mean()
        return float(np.clip((a*b).sum()/np.sqrt((a*a).sum()*(b*b).sum()),-1.,1.))
    out["pearson"]=correlation(xv,yv)
    out["spearman"]=correlation(rankdata(xv),rankdata(yv))
    return out

def feature_target_table(frame: pd.DataFrame, features: list[str], horizons=range(1,8), min_n=100, min_mi=300, seed=42, mi_k=5, mi_max_samples=10000) -> pd.DataFrame:
    rows=[]
    years=pd.to_datetime(frame.date).dt.year
    for h in horizons:
        ycol=f"target_pm25_t{h}"
        for name in features:
            result=pair_association(frame[name],frame[ycol],min_n)
            x_values=pd.to_numeric(frame[name],errors="coerce"); y_values=pd.to_numeric(frame[ycol],errors="coerce")
            pair_mask=np.isfinite(x_values)&np.isfinite(y_values)
            valid=pd.DataFrame({"x":x_values[pair_mask],"y":y_values[pair_mask],"station_id":frame.loc[pair_mask,"station_id"],"year":years[pair_mask]})
            mi=None; mi_status="INSUFFICIENT_DATA"; duplicate_x=int(valid.x.duplicated().sum()); mi_sample=valid
            if len(valid)>mi_max_samples:
                strata=valid.groupby(["station_id","year"],dropna=False,sort=False).indices
                allocation=max(1,mi_max_samples//max(1,len(strata)))
                # Reuse the same seeded positions as GroupBy + per-group sample.
                choices={}
                for idx in strata.values():
                    if len(idx) not in choices:
                        choices[len(idx)]=np.random.RandomState(seed).choice(len(idx),min(allocation,len(idx)),replace=False)
                mi_sample=valid.iloc[np.concatenate([idx[choices[len(idx)]] for idx in strata.values()])].reset_index(drop=True)
                if len(mi_sample)>mi_max_samples: mi_sample=mi_sample.sample(n=mi_max_samples,random_state=seed)
            if len(valid)>=min_mi and valid.x.nunique()>1 and valid.y.nunique()>1:
                try:
                    from sklearn.feature_selection import mutual_info_regression
                    k=min(mi_k,len(mi_sample)-1)
                    mi=float(mutual_info_regression(mi_sample[["x"]],mi_sample.y,discrete_features=[_discrete_feature(name)],n_neighbors=k,random_state=seed)[0]); mi_status="OK"
                except ImportError: mi_status="DEPENDENCY_MISSING"
            elif valid.x.nunique()<2 or valid.y.nunique()<2: mi_status="CONSTANT"
            result.update(feature=name,horizon=h,n_origins=len(frame),n_label_valid=int(frame[ycol].notna().sum()),n_used=result["n_pair_valid"],n_stations=int(frame.loc[frame[name].notna() & frame[ycol].notna(),"station_id"].nunique()),coverage=result["n_pair_valid"]/frame[ycol].notna().sum() if frame[ycol].notna().sum() else None,mi_nats=mi,mi_status=mi_status,mi_k=mi_k,mi_discrete=_discrete_feature(name),mi_n_used=len(mi_sample),mi_sampled=len(mi_sample)<len(valid),mi_sample_station_year_keys=[f"{s}:{y}" for s,y in mi_sample[["station_id","year"]].drop_duplicates().itertuples(index=False,name=None)] if len(mi_sample)<len(valid) else None,n_duplicate_x=duplicate_x)
            rows.append(result)
    return pd.DataFrame(rows)

def correlation_pairs(frame: pd.DataFrame, features: list[str], min_n=100) -> pd.DataFrame:
    return correlation_matrices(frame,features,min_n)[3]

def station_feature_target(frame: pd.DataFrame, features: list[str], horizons=range(1,8), min_n=100) -> pd.DataFrame:
    rows=[]
    for station,group in frame.groupby("station_id",sort=False):
        for h in horizons:
            for name in features:
                result=pair_association(group[name],group[f"target_pm25_t{h}"],min_n)
                rows.append({"station_id":station,"feature":name,"horizon":h,**result})
    return pd.DataFrame(rows)

def within_station_association(frame: pd.DataFrame, features: list[str], horizons=range(1,8), min_n=100) -> pd.DataFrame:
    station,_=pd.factorize(frame.station_id)
    rows=[]
    for h in horizons:
        y=frame[f"target_pm25_t{h}"].to_numpy(dtype=float)
        available=(station>=0)&np.isfinite(y)
        for name in features:
            x=frame[name].to_numpy(dtype=float)
            valid=available & np.isfinite(x)
            ids=station[valid]
            counts=np.bincount(ids)
            def center(values):
                sample=values[valid]
                means=np.bincount(ids,weights=sample)/np.maximum(counts,1)
                return pd.Series(sample-means[ids])
            result=pair_association(center(x),center(y),min_n)
            rows.append({"feature":name,"horizon":h,"n_stations":int(np.count_nonzero(counts)),
                         "weighting":"row-weighted after within-station centering",**result})
    return pd.DataFrame(rows)

def correlation_matrices(frame, features, min_n=100, xp=np):
    from .compute import cross_pearson
    values=frame[features].apply(pd.to_numeric,errors="coerce").replace([np.inf,-np.inf],np.nan)
    matrix=values.to_numpy(dtype=float)
    pearson,count=cross_pearson(matrix,matrix,xp)
    # Rank each pair on its own nonmissing intersection, with average ties.
    spearman=values.corr(method="spearman",min_periods=min_n)
    rho=spearman.to_numpy()
    pearson=np.where((count>=min_n)&np.isfinite(rho),pearson,np.nan)
    pearson=(pearson+pearson.T)/2
    i,j=np.triu_indices(len(features),1)
    names=np.asarray(features)
    pairs=pd.DataFrame({"feature_a":names[i],"feature_b":names[j],"n_pair_valid":count[i,j],
                        "pearson":pearson[i,j],"spearman":rho[i,j],
                        "status":np.where(count[i,j]<min_n,"INSUFFICIENT_DATA",
                                  np.where(np.isfinite(pearson[i,j]),"OK","CONSTANT"))})
    return (pd.DataFrame(pearson,index=features,columns=features),spearman,
            pd.DataFrame(count,index=features,columns=features),pairs)

def correlation_clusters(matrix: pd.DataFrame, counts: pd.DataFrame, min_n=100, thresholds=(.10,.05)) -> tuple[pd.DataFrame,pd.DataFrame]:
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform
    usable=[c for c in matrix if pd.notna(matrix.loc[c,c]) and counts.loc[c,c]>=min_n]
    excluded=[{"feature":c,"reason":"CONSTANT_OR_INSUFFICIENT_SELF_SUPPORT"} for c in matrix if c not in usable]
    while len(usable)>1:
        invalid={c:sum(pd.isna(matrix.loc[c,o]) or counts.loc[c,o]<min_n for o in usable if o!=c) for c in usable}
        worst=max(invalid.values(),default=0)
        if not worst: break
        remove=next(c for c in usable if invalid[c]==worst)
        usable.remove(remove); excluded.append({"feature":remove,"reason":"INCOMPLETE_PAIRWISE_CORRELATION_OR_LOW_SUPPORT"})
    rows=[]
    if len(usable)>1:
        corr=matrix.loc[usable,usable].to_numpy(float); distance=np.clip(1-np.abs(corr),0,1); np.fill_diagonal(distance,0)
        tree=linkage(squareform(distance,checks=True),method="complete")
        for threshold in thresholds:
            labels=fcluster(tree,t=threshold,criterion="distance")
            for label in np.unique(labels):
                members=[usable[i] for i in np.where(labels==label)[0]]
                if len(members)<2: continue
                for i,a in enumerate(members):
                    for b in members[i+1:]: rows.append({"threshold":threshold,"cluster_id":int(label),"feature_a":a,"feature_b":b,"rho":float(matrix.loc[a,b]),"n_pair_valid":int(counts.loc[a,b]),"distance":float(1-abs(matrix.loc[a,b]))})
    return pd.DataFrame(rows),pd.DataFrame(excluded)

def out_of_fold_residual_association(frame: pd.DataFrame, feature: str, controls: list[str], horizon: int, train_end: str, n_inner=3, seed=42) -> dict:
    """Cross-fitted residual association on outer-train origins only; descriptive, not causal."""
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder,StandardScaler
    from sklearn.model_selection import TimeSeriesSplit
    cutoff=pd.Timestamp(train_end); origin=pd.to_datetime(frame.date); target_date=origin+pd.Timedelta(days=horizon)
    label=f"target_pm25_t{horizon}"
    keep=(origin.dt.year.le(2024)&target_date.le(cutoff)&frame[label].notna())
    chosen=[c for c in controls if c!=feature and c!=label and not c.endswith("_available")]
    if not chosen: return {"feature":feature,"horizon":horizon,"status":"NO_VALID_CONTROLS","n_inner_folds":0}
    data=frame.loc[keep].copy().sort_values("date").reset_index(drop=True)
    x=pd.to_numeric(data[feature],errors="coerce"); y=pd.to_numeric(data[label],errors="coerce")
    valid=x.notna()&y.notna(); data=data.loc[valid].reset_index(drop=True); x=x[valid].reset_index(drop=True); y=y[valid].reset_index(drop=True)
    unique_dates=np.array(sorted(pd.to_datetime(data.date).unique()))
    if len(unique_dates)<max(20,n_inner+1): return {"feature":feature,"horizon":horizon,"status":"INSUFFICIENT_INNER_SUPPORT","n_inner_folds":0,"n_used":len(data)}
    splitter=TimeSeriesSplit(n_splits=n_inner); residual_x=np.full(len(data),np.nan); residual_y=np.full(len(data),np.nan); folds=0
    date_values=pd.to_datetime(data.date).to_numpy()
    numeric=[c for c in chosen if pd.api.types.is_numeric_dtype(data[c]) or pd.to_numeric(data[c],errors="coerce").notna().mean()>.8]
    categorical=[c for c in chosen if c not in numeric]
    prep=ColumnTransformer([("num",make_pipeline(SimpleImputer(strategy="median"),StandardScaler()),numeric),("cat",make_pipeline(SimpleImputer(strategy="most_frequent"),OneHotEncoder(handle_unknown="ignore")),categorical)],remainder="drop")
    for train_dates,test_dates in splitter.split(unique_dates):
        tr_values=unique_dates[train_dates]; te_values=unique_dates[test_dates]
        tr=np.isin(date_values,tr_values); te=np.isin(date_values,te_values)
        if tr.sum()<20 or not te.any(): continue
        model_x=make_pipeline(prep,Ridge(alpha=1.0)); model_y=make_pipeline(prep,Ridge(alpha=1.0))
        model_x.fit(data.loc[tr,chosen],x[tr]); model_y.fit(data.loc[tr,chosen],y[tr])
        residual_x[te]=x[te]-model_x.predict(data.loc[te,chosen]); residual_y[te]=y[te]-model_y.predict(data.loc[te,chosen]); folds+=1
    valid_res=np.isfinite(residual_x)&np.isfinite(residual_y); raw=pair_association(x[valid_res],y[valid_res],min_n=30); residual=pair_association(pd.Series(residual_x[valid_res]),pd.Series(residual_y[valid_res]),min_n=30)
    return {"feature":feature,"horizon":horizon,"controls":chosen,"n_inner_folds":folds,"n_used":int(valid_res.sum()),"raw_pearson":raw["pearson"],"raw_spearman":raw["spearman"],"residual_pearson":residual["pearson"],"residual_spearman":residual["spearman"],"status":"OK" if folds else "NO_INNER_FOLDS","interpretation":"out_of_fold_residual_association_not_causal"}

def interaction_cells(frame: pd.DataFrame, x_name: str, y_name: str, target: str, train_mask: pd.Series, bins=5, zero_special=False) -> pd.DataFrame:
    train=frame.loc[train_mask].copy(); data=frame[[x_name,y_name,target,"station_id"]].copy()
    edges={}
    for name in (x_name,y_name):
        vals=pd.to_numeric(train[name],errors="coerce").dropna()
        if "wind_direction" in name.lower(): quant=np.linspace(0,360,9)
        else: quant=np.unique(np.quantile(vals,np.linspace(0,1,bins+1))) if len(vals) else np.array([])
        if len(quant)<2: edges[name]=None
        else:
            quant[0]=-np.inf; quant[-1]=np.inf; edges[name]=quant
    for name in (x_name,y_name):
        vals=pd.to_numeric(data[name],errors="coerce")
        if edges[name] is None: data[name+"_bin"]="UNBINNED"
        else:
            if "wind_direction" in name.lower(): vals=vals.mod(360)
            bucket=pd.cut(vals,edges[name],include_lowest=True,duplicates="drop").astype("string")
            if zero_special and any(token in name for token in ("rain","hotspot")): bucket=bucket.mask(vals.eq(0),"ZERO")
            data[name+"_bin"]=bucket
    rows=[]
    for (xb,yb),g in data.groupby([x_name+"_bin",y_name+"_bin"],dropna=False,observed=True):
        y=pd.to_numeric(g[target],errors="coerce").dropna()
        rows.append({"x_feature":x_name,"y_feature":y_name,"x_bin":str(xb),"y_bin":str(yb),"n_rows":len(y),"n_stations":int(g.loc[y.index,"station_id"].nunique()),"target_mean":float(y.mean()) if len(y) else None,"target_median":float(y.median()) if len(y) else None,"target_q25":float(y.quantile(.25)) if len(y) else None,"target_q75":float(y.quantile(.75)) if len(y) else None,"sparse_cell":len(y)<100 or g.loc[y.index,"station_id"].nunique()<3,"bin_edges_train":str(edges)})
    return pd.DataFrame(rows)
