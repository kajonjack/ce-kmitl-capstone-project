from __future__ import annotations
import json, time, hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from .analysis import validate_analysis_frame
from .statistics import feature_target_table
from .experiments import resolve_experiments,resolve_history_experiments,resolve_all_experiments,add_history_controls
from .frequency import welch_relationship,welch_psd
from .models import fit_predict_lightgbm,persistence_predictions,validate_predictions
from .registry import FOURIER,SPECTRAL
from .registry import build_registry
from .spatial import build_node_registry,distance_and_bearing,station_relationships,lagged_station_relationships,graph_candidates
from .splits import FOLDS,fold_masks
from .spectral import contiguous_runs
from .statistics import station_feature_target,within_station_association,correlation_matrices,correlation_clusters
from .statistics import out_of_fold_residual_association,interaction_cells,pair_association
from .temporal import acf_pacf_by_run,lag_horizon_table
from .temporal import fit_monthly_anomalies,add_target_monthly_anomalies,lookback_coverage
from .stability import ranking_stability
from .validation import schema_audit,label_audit,coverage_table,split_coverage,spectral_column_audit,fourier_calendar_audit,causal_prefix_check
from .evaluation import paired_metrics,horizon_summary

RAW_SERIES=("pm25","wind_speed_avg","rainfall","hotspot_count_20km","co_mean_kgkg","aod550_mean")

def _progress(message: str) -> None:
    """Emit timestamped progress that is visible in buffered consoles too."""
    from datetime import datetime
    print(f"[{datetime.now().astimezone().isoformat(timespec='seconds')}] {message}", flush=True)

def _write(frame: pd.DataFrame,path: Path):
    path.parent.mkdir(parents=True,exist_ok=True); frame.to_parquet(path,index=False)

def run_audit(frame: pd.DataFrame,manifest: dict,features: list[str],run_dir: Path,seed=42) -> dict:
    run_dir.mkdir(parents=True,exist_ok=True)
    basic=validate_analysis_frame(frame,features)
    schema=schema_audit(frame,manifest); labels=label_audit(frame)
    (run_dir/"validation.json").write_text(json.dumps({"status":"COMPLETED" if labels["status"]=="OK" else "FAILED","basic":basic,"schema":schema,"labels":labels},ensure_ascii=False,indent=2,default=str)+"\n",encoding="utf-8")
    (run_dir/"audit").mkdir(exist_ok=True)
    _write(split_coverage(frame),run_dir/"audit"/"split_audit.parquet")
    _write(coverage_table(frame,features),run_dir/"audit"/"coverage.parquet")
    _write(spectral_column_audit(frame,seed),run_dir/"audit"/"spectral_audit.parquet")
    (run_dir/"audit"/"fourier_calendar.json").write_text(json.dumps(fourier_calendar_audit(frame),ensure_ascii=False,indent=2,default=str)+"\n",encoding="utf-8")
    prefix={}
    for source in RAW_SERIES:
        if source in frame and len(frame)>=57:
            runs=contiguous_runs(frame[["station_id","site_id","segment_id","date",source]],source); run=max(runs,key=len) if runs else None
            values=pd.to_numeric(run[source],errors="coerce").to_numpy(float) if run is not None else np.array([])
            if len(values)>=57: prefix[source]={str(window):causal_prefix_check(values,window,len(values)-2,seed) for window in (28,56)}
    (run_dir/"audit"/"causal_prefix.json").write_text(json.dumps({"results":prefix,"upstream_status":"UPSTREAM_NOT_EXECUTED"},ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    return {"basic":basic,"schema":schema,"labels":labels}

def run_statistics(frame: pd.DataFrame,features: list[str],run_dir: Path,profile="standard",seed=42,xp=np) -> dict:
    dates=pd.to_datetime(frame.date)
    d=frame.loc[dates.dt.year.between(2017,2023)]
    for h in range(1,8):
        target_date=pd.to_datetime(d.date)+pd.Timedelta(days=h)
        d.loc[target_date.dt.year.gt(2023),f"target_pm25_t{h}"]=np.nan
    stat_dir=run_dir/"statistical"; stat_dir.mkdir(parents=True,exist_ok=True)
    if profile=="quick":
        sampled=d.groupby(["station_id",pd.to_datetime(d.date).dt.year],group_keys=False,sort=False).sample(frac=min(1,2000/max(1,len(d))),random_state=seed)
        d=sampled.sort_values(["station_id","date"])
    from threadpoolctl import threadpool_limits
    from sklearn.feature_selection import mutual_info_regression
    # Small nearest-neighbour fits pay more for a large thread pool than for the search.
    with threadpool_limits(limits=1):
        pooled={"feature_target":feature_target_table(d,features,seed=seed)}
    pearson,spearman,count,pairs=correlation_matrices(d,features,xp=xp)
    _write(pooled["feature_target"],stat_dir/"feature_target.parquet")
    _write(pairs,stat_dir/"feature_pairs.parquet")
    station=None
    if profile!="quick":
        station=station_feature_target(d,features)
        _write(station,stat_dir/"station_feature_target.parquet")
        _write(within_station_association(d,features),stat_dir/"within_station.parquet")
        pearson.to_parquet(stat_dir/"pearson_matrix.parquet"); spearman.to_parquet(stat_dir/"spearman_matrix.parquet"); count.to_parquet(stat_dir/"pair_counts.parquet"); _write(pairs,stat_dir/"correlation_pairs.parquet")
        clusters,excluded=correlation_clusters(pearson,count)
        _write(clusters,stat_dir/"correlation_clusters.parquet"); _write(excluded,stat_dir/"cluster_excluded.parquet")
    evidence=pooled["feature_target"].copy()
    if station is not None:
        summary=station.groupby(["feature","horizon"],sort=False).agg(station_median_pearson=("pearson","median"),station_q25_pearson=("pearson",lambda x:x.quantile(.25)),station_q75_pearson=("pearson",lambda x:x.quantile(.75)),station_median_spearman=("spearman","median"),station_q25_spearman=("spearman",lambda x:x.quantile(.25)),station_q75_spearman=("spearman",lambda x:x.quantile(.75)),n_stations_eligible=("n_pair_valid",lambda x:int(x.ge(100).sum()))).reset_index()
        evidence=evidence.merge(summary,on=["feature","horizon"],how="left")
    registry=build_registry(features)
    evidence=evidence.merge(registry[["name","family","source","source_group","parents","representation","available_at","source_delay"]],left_on="feature",right_on="name",how="left").drop(columns="name")
    evidence["redundancy_status"]="NOT_COMPUTED_QUICK" if profile=="quick" else "SEE_CORRELATION_CLUSTER_TABLE"
    evidence["attribution_status"]="NOT_TESTED"
    evidence["attribution_reason"]="TreeSHAP requires a fitted model and validation sample"
    evidence_dir=run_dir/"evidence"; evidence_dir.mkdir(parents=True,exist_ok=True)
    _write(evidence,evidence_dir/"feature_evidence_matrix.parquet")
    return {"eda_rows":len(d),"profile":profile}

def run_temporal_frequency(frame: pd.DataFrame,run_dir: Path,profile="standard") -> dict:
    temporal_dir=run_dir/"temporal"; frequency_dir=run_dir/"frequency"; temporal_dir.mkdir(parents=True,exist_ok=True); frequency_dir.mkdir(parents=True,exist_ok=True)
    sources=[c for c in RAW_SERIES if c in frame]
    frame=frame[["station_id","site_id","segment_id","date",*sources,*[f"target_pm25_t{h}" for h in range(1,8)]]]
    horizons=(1,7) if profile=="quick" else range(1,8)
    max_lag=7 if profile=="quick" else 30
    acf_frames=[]; lag_frames=[]
    for source in sources:
        a=acf_pacf_by_run(frame,source)
        if len(a): acf_frames.append(a)
        lag_frames.append(lag_horizon_table(frame,source,horizons=horizons,max_lag=max_lag))
    _write(pd.concat(acf_frames,ignore_index=True) if acf_frames else pd.DataFrame(),temporal_dir/"acf_pacf.parquet")
    _write(pd.concat(lag_frames,ignore_index=True) if lag_frames else pd.DataFrame(),temporal_dir/"lag_horizon.parquet")
    anomaly_lags=[]; anomaly_fallback=[]
    for fold,(cutoff,_,_) in FOLDS.items():
        if profile=="quick" and fold!="F1": continue
        train_mask=pd.to_datetime(frame.date).le(pd.Timestamp(cutoff))
        transformed,fallback=add_target_monthly_anomalies(frame,train_mask,[s for s in sources if s in frame],min_station_month=30)
        fallback["fold"]=fold; anomaly_fallback.append(fallback)
        target_cols={h:f"target_pm25_t{h}_anomaly" for h in range(1,8)}
        for source in sources:
            col=source+"_monthly_anomaly"
            if col in transformed:
                table=lag_horizon_table(transformed,col,horizons=horizons,max_lag=max_lag,target_columns=target_cols); table["fold"]=fold; anomaly_lags.append(table)
    _write(pd.concat(anomaly_lags,ignore_index=True) if anomaly_lags else pd.DataFrame(),temporal_dir/"anomaly_lag_horizon.parquet")
    _write(pd.concat(anomaly_fallback,ignore_index=True) if anomaly_fallback else pd.DataFrame(),temporal_dir/"anomaly_fallback.parquet")
    lookbacks=[lookback_coverage(frame,source) for source in sources]
    _write(pd.concat(lookbacks,ignore_index=True) if lookbacks else pd.DataFrame(),temporal_dir/"lookback_coverage.parquet")
    # Welch/coherence is computed per station and source pair, never across stations.
    results=[]; psd_rows=[]
    stations=frame.station_id.dropna().unique()
    for station in stations:
        group=frame.loc[frame.station_id.eq(station)].sort_values("date")
        for source in sources:
            for run_id,run in enumerate(contiguous_runs(group,source),1):
                values=pd.to_numeric(run[source],errors="coerce").to_numpy(float)
                for nperseg in (112,730):
                    summary=welch_psd(values,nperseg=nperseg)
                    psd_rows.append({"station_id":station,"site_id":run.site_id.iloc[0],"segment_id":run.segment_id.iloc[0],"run_id":run_id,"source":source,"nperseg":nperseg,"status":summary["status"],"n_days":summary["n_days"],"n_windows":summary["n_windows"],"delta_f":summary["delta_f"],"frequency":summary["frequency"],"power":summary["power"]})
            if source=="pm25": continue
            for segment,run in group.groupby(["site_id","segment_id"],sort=False):
                x=pd.to_numeric(run.pm25,errors="coerce").to_numpy(float); y=pd.to_numeric(run[source],errors="coerce").to_numpy(float)
                valid=np.isfinite(x)&np.isfinite(y)
                # Missing dates split the pair into separate contiguous runs.
                dates=pd.to_datetime(run.date).to_numpy(dtype="datetime64[D]"); contiguous=valid.copy()
                breaks=np.r_[True,np.diff(dates)!=np.timedelta64(1,"D")]; contiguous&=~breaks
                start=0
                while start<len(run):
                    end=start+1
                    while end<len(run) and valid[end] and valid[end-1] and dates[end]-dates[end-1]==np.timedelta64(1,"D"): end+=1
                    if valid[start] and end-start>=112:
                        summary=welch_relationship(x[start:end],y[start:end],nperseg=112,minimum_windows=4)
                        results.append({"station_id":station,"site_id":segment[0],"segment_id":segment[1],"source":source,"n_days":end-start,"status":summary["status"],"n_windows":summary["n_windows"],"delta_f":summary.get("delta_f"),"band_summary":json.dumps(summary.get("band_summary"),default=str)})
                    start=max(end,start+1)
    _write(pd.DataFrame(results),frequency_dir/"band_coherence.parquet")
    _write(pd.DataFrame(psd_rows),frequency_dir/"welch_psd.parquet")
    return {"series":len(sources),"coherence_pairs":len(results)}

def run_spatial(frame: pd.DataFrame,run_dir: Path,profile="standard",xp=np) -> dict:
    frame=frame[["station_id","site_id","segment_id","date","lat","long","pm25"]]
    out=run_dir/"spatial"; out.mkdir(parents=True,exist_ok=True); summaries=[]
    for fold,(cutoff,_,_) in FOLDS.items():
        if profile=="quick" and fold!="F1": continue
        train=pd.to_datetime(frame.date).le(pd.Timestamp(cutoff))
        nodes=build_node_registry(frame,train)
        if nodes.empty: continue
        distances,bearings=distance_and_bearing(nodes)
        train_frame=frame.loc[train].copy()
        rel=station_relationships(train_frame,nodes,min_overlap=365,xp=xp)
        edges,meta=graph_candidates(nodes,distances,rel,fold=fold)
        anomalous,fallback=fit_monthly_anomalies(train_frame,train_frame,["pm25"],min_station_month=30)
        train_frame=train_frame.copy(); train_frame["pm25_monthly_anomaly"]=anomalous.pm25_monthly_anomaly
        anomaly_rel=station_relationships(train_frame,nodes,min_overlap=365,anomaly_col="pm25_monthly_anomaly",xp=xp)
        anomaly_edges,anomaly_meta=graph_candidates(nodes,distances,anomaly_rel,fold=fold)
        node_index={node:i for i,node in enumerate(nodes.node_id)}
        for graph in (edges,anomaly_edges):
            graph["source_index"]=graph.source_node.map(node_index); graph["target_index"]=graph.target_node.map(node_index)
        _write(nodes,out/f"{fold}_node_registry.parquet"); distances.to_parquet(out/f"{fold}_distance.parquet"); bearings.to_parquet(out/f"{fold}_bearing.parquet")
        _write(rel,out/f"{fold}_station_relationships.parquet"); _write(anomaly_rel,out/f"{fold}_anomaly_relationships.parquet"); _write(edges,out/f"{fold}_graph_candidates.parquet"); _write(anomaly_edges,out/f"{fold}_anomaly_graph_candidates.parquet"); _write(fallback,out/f"{fold}_anomaly_fallback.parquet")
        _write(pd.DataFrame({"fold":fold,"node_index":range(len(nodes)),"node_id":nodes.node_id,"node_mask":True}),out/f"{fold}_node_mask.parquet")
        _write(edges[["fold","graph","source_index","target_index","weight"]].assign(edge_mask=True),out/f"{fold}_edge_index.parquet"); summaries.extend([meta,anomaly_meta])
        _write(lagged_station_relationships(train_frame,nodes,xp=xp),out/f"{fold}_lagged_relationships.parquet")
    (out/"graph_metadata.json").write_text(json.dumps(summaries,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    return {"folds":len({item["fold"] for item in summaries})}

def run_stability(frame: pd.DataFrame,features: list[str],run_dir: Path,seed=42) -> dict:
    out=run_dir/"stability"; out.mkdir(parents=True,exist_ok=True); yearly={}; yearly_tables={}
    d=frame.copy(); dates=pd.to_datetime(d.date); d["_year"]=dates.dt.year
    for year in range(2017,2024):
        part=d.loc[d._year.eq(year)]
        if part.empty: continue
        rows=[]
        for h in range(1,8):
            for feature in features:
                rows.append({"feature":feature,"horizon":h,**pair_association(part[feature],part[f"target_pm25_t{h}"],100)})
        result=pd.DataFrame(rows)
        _write(result,out/f"feature_target_{year}.parquet"); yearly_tables[str(year)]=result
    for h in range(1,8):
        items={year:tab.loc[tab.horizon.eq(h)] for year,tab in yearly_tables.items()}
        yearly[str(h)]=ranking_stability(items,score="pearson")
    (out/"ranking_stability.json").write_text(json.dumps(yearly,ensure_ascii=False,indent=2,default=str)+"\n",encoding="utf-8")
    # Train-only PM2.5 regime thresholds; target-defined strata are retrospective only.
    train_mask=pd.to_datetime(d.date).between("2017-01-01","2020-12-31")
    train_pm=pd.to_numeric(d.loc[train_mask,"pm25"],errors="coerce").dropna()
    quantiles=train_pm.quantile([.25,.75,.90]).to_dict() if len(train_pm) else {}
    if len(train_pm):
        bounds=[-np.inf,quantiles[.25],quantiles[.75],quantiles[.90],np.inf]
        bounds=sorted(set(bounds)); d["pm25_regime_train_quantile"]=pd.cut(pd.to_numeric(d.pm25,errors="coerce"),bounds,include_lowest=True,duplicates="drop").astype("string")
    (out/"pm25_regime_thresholds.json").write_text(json.dumps({"fit_period":"2017-01-01/2020-12-31","quantiles":quantiles,"support":len(train_pm)},indent=2,default=str)+"\n",encoding="utf-8")
    pairs=(("temperature_avg","humidity_avg"),("humidity_avg","rainfall"),("wind_speed_avg","hotspot_count_20km"),("wind_direction_10m_dominant","hotspot_count_20km"),("hotspot_count_2km","hotspot_count_20km"),("aod550_mean","humidity_avg"),("aod550_mean","co_mean_kgkg"),("pm25","rainfall"),("pm25","wind_speed_avg"),("pm25","wind_direction_10m_dominant"),("pm25","pm25_fft_28d_spectral_entropy"))
    interaction=[]
    for x,y in pairs:
        if x not in d or y not in d: continue
        for h in range(1,8):
            cells=interaction_cells(d,x,y,f"target_pm25_t{h}",train_mask,bins=5,zero_special=True); cells["horizon"]=h; interaction.append(cells)
    _write(pd.concat(interaction,ignore_index=True) if interaction else pd.DataFrame(),out/"interaction_cells.parquet")
    return {"years":len(yearly_tables),"interaction_pairs":len(interaction),"regime_thresholds":quantiles}

def run_predictive(frame: pd.DataFrame,features: list[str],run_dir: Path,profile="standard",seed=42,resume=True,input_fingerprint="UNKNOWN",fold_override=None,horizon_override=None,budget_minutes=0,*,xp=np,compute=None) -> dict:
    output=run_dir/"predictive"; output.mkdir(parents=True,exist_ok=True)
    if profile=="quick": experiments={k:v for k,v in resolve_experiments(features).items() if k in {"A00","A05"}}; folds=["F1"]; horizons=[1,7]
    else:
        temp=add_history_controls(frame)
        temporary=[c for c in temp if c not in frame.columns]
        frame=temp
        history=resolve_history_experiments(features,temporary)
        experiments=resolve_experiments(features); experiments.update(history); folds=list(FOLDS); horizons=list(range(1,8))
        if profile=="full": experiments.update(resolve_all_experiments(features)); folds=list(FOLDS)
    unique_sets={tuple(v) for v in experiments.values()}
    if fold_override: folds=list(fold_override)
    if horizon_override: horizons=list(horizon_override)
    estimate={"profile":profile,"named_experiments":len(experiments),"unique_feature_sets":len(unique_sets),"folds":len(folds),"horizons":len(horizons),"estimated_fits":len(unique_sets)*len(folds)*len(horizons),"estimated_peak_feature_matrix_bytes_per_100k_rows":max(map(len,experiments.values()))*100_000*8,"budget_minutes":budget_minutes,"runtime_estimate_status":"ROUGH_MEMORY_AND_FIT_COUNT; time calibration recorded from actual fits"}
    total_fits=estimate["estimated_fits"]
    _progress(f"predictive: {total_fits} fits planned ({len(folds)} folds × {len(horizons)} horizons × {len(unique_sets)} unique feature sets); resume cache will reduce work")
    (output/"runtime_estimate.json").write_text(json.dumps(estimate,indent=2)+"\n",encoding="utf-8")
    partitions={}; bounds={}; audits=[]; shap_summaries=[]; fit_started=time.perf_counter(); fits_executed=0; budget_exhausted=False
    from .models import PARAMETERS
    import lightgbm
    numeric=frame[list(dict.fromkeys(c for cols in experiments.values() for c in cols))].apply(pd.to_numeric,errors="coerce").replace([np.inf,-np.inf],np.nan)
    estimate.update(compute=compute,lightgbm_version=lightgbm.__version__)
    code_hash=hashlib.sha256(profile.encode()+b"".join((Path(__file__).parent/name).read_bytes() for name in ("runner.py","models.py","experiments.py","splits.py"))).hexdigest()
    for fold in folds:
        for h in horizons:
            train,valid=fold_masks(frame,h,fold)
            if (fold,h) in partitions: raise ValueError("Duplicate fold/horizon selection")
            paths=partitions[fold,h]=[]
            dates=pd.to_datetime(frame.loc[valid,"date"])
            if len(dates):
                bounds.setdefault(fold,[]).extend([dates.min(),dates.max()])
            fitted_sets={}
            for name,feature_set in experiments.items():
                if budget_minutes and time.perf_counter()-fit_started>=budget_minutes*60:
                    budget_exhausted=True; break
                path=output/f"predictions_{fold}_h{h}_{name}.parquet"
                checkpoint=path.with_suffix(".checkpoint.json")
                feature_key=tuple(feature_set)
                cache_key=hashlib.sha256(json.dumps({"input":input_fingerprint,"code":code_hash,"features":feature_set,"fold":fold,"horizon":h,"seed":seed,"parameters":PARAMETERS,"compute":compute,"version":lightgbm.__version__,"cutoff":FOLDS[fold]},sort_keys=True).encode()).hexdigest()
                if feature_key in fitted_sets:
                    pred=fitted_sets[feature_key].copy(); pred["experiment"]=name
                    audit={"fold":fold,"horizon":h,"experiment":name,"status":"REUSED_IDENTICAL_FEATURE_SET","cache_key":cache_key}
                    _write(pred,path)
                    checkpoint.write_text(json.dumps({"cache_key":cache_key,"input_fingerprint":input_fingerprint,"features":feature_set,"fold":fold,"horizon":h,"experiment":name,"seed":seed},indent=2)+"\n",encoding="utf-8")
                    paths.append(path); audits.append(audit); continue
                valid_checkpoint=False
                if resume and path.exists() and checkpoint.exists():
                    try: valid_checkpoint=json.loads(checkpoint.read_text(encoding="utf-8")).get("cache_key")==cache_key
                    except (OSError,json.JSONDecodeError): valid_checkpoint=False
                if valid_checkpoint:
                    pred=pd.read_parquet(path); checkpoint_data=json.loads(checkpoint.read_text(encoding="utf-8"))
                    audit={"fold":fold,"horizon":h,"experiment":name,"status":"RESUMED","cache_key":cache_key,"attribution_status":checkpoint_data.get("attribution_status","NOT_AVAILABLE")}
                    shap_summaries.extend(checkpoint_data.get("shap_group_summary",[]))
                    fits_executed+=1
                    elapsed=time.perf_counter()-fit_started; done=len(audits)+1
                    _progress(f"predictive {done}/{total_fits} ({100*done/total_fits:.1f}%): {fold} h{h} {name} resumed; elapsed {elapsed/60:.1f} min")
                else:
                    _progress(f"predictive {len(audits)+1}/{total_fits}: starting {fold} h{h} {name} ({len(feature_set)} features)")
                    one_fit_started=time.perf_counter()
                    pred,audit=fit_predict_lightgbm(frame,feature_set,h,fold,name,train,valid,seed,compute=compute,numeric=numeric)
                    fits_executed+=1
                    _write(pred,path)
                    shap_summaries.extend(audit.get("shap_group_summary",[]))
                    checkpoint.write_text(json.dumps({"cache_key":cache_key,"input_fingerprint":input_fingerprint,"features":feature_set,"fold":fold,"horizon":h,"experiment":name,"seed":seed,"attribution_status":audit.get("attribution_status"),"shap_group_summary":audit.get("shap_group_summary",[])},indent=2)+"\n",encoding="utf-8")
                fitted_sets[feature_key]=pred
                paths.append(path); audits.append(audit)
                if not valid_checkpoint:
                    elapsed=time.perf_counter()-fit_started; per_fit=elapsed/max(1,fits_executed); remaining=max(0,total_fits-fits_executed)
                    _progress(f"predictive {fits_executed}/{total_fits} ({100*fits_executed/total_fits:.1f}%): finished {fold} h{h} {name} in {(time.perf_counter()-one_fit_started)/60:.1f} min; elapsed {elapsed/60:.1f} min; ETA ~{remaining*per_fit/60:.1f} min")
            if budget_exhausted: break
        if budget_exhausted: break
    del numeric,fitted_sets
    import pyarrow as pa
    import pyarrow.parquet as pq
    from contextlib import ExitStack
    from .evaluation import fold_contrasts,summarize_contrasts
    _write(pd.DataFrame(audits),output/"runtime_audit.parquet")
    _write(pd.DataFrame(shap_summaries),output/"shap_group_summary.parquet")
    regime_rows=[]; contrasts_by_fold=[]; prediction_rows=0
    calendars={fold:pd.date_range(min(days),max(days)) for fold,days in bounds.items() if days}
    writer=None
    with ExitStack() as resources:
        for (fold,h),paths in partitions.items():
            train_mask,valid=fold_masks(frame,h,fold)
            baseline=persistence_predictions(frame,h,fold,valid)
            if baseline.empty: continue
            combined=pd.concat([baseline]+[pd.read_parquet(p) for p in paths],ignore_index=True)
            combined["reason"]=combined.reason.astype("string")
            validate_predictions(combined)
            prediction_rows+=len(combined)
            table=pa.Table.from_pandas(combined,preserve_index=False)
            if writer is None:
                writer=resources.enter_context(pq.ParquetWriter(output/"oof_predictions.parquet",table.schema))
            writer.write_table(table)
            contrasts_by_fold.append(fold_contrasts(combined,seed=seed,
                bootstrap_replicates=50 if profile=="quick" else 500,block_days=28,xp=xp,calendar=calendars[fold]))
            origin_values=baseline[["series_id","origin_date","y_pred"]].rename(columns={"y_pred":"pm25"})
            g=combined.merge(origin_values,on=["series_id","origin_date"],how="left",validate="many_to_one")
            t=f"target_pm25_t{h}"
            ptrain=pd.to_numeric(frame.loc[train_mask,"pm25"],errors="coerce").dropna(); ytrain=pd.to_numeric(frame.loc[train_mask,t],errors="coerce").dropna()
            for regime_source,series,threshold_data in (("origin_pm25","pm25",ptrain),("target_pm25_retrospective","y_true",ytrain)):
                if threshold_data.empty: continue
                quantiles=np.unique(threshold_data.quantile([.25,.75,.90]).to_numpy()); edges=np.unique(np.r_[-np.inf,quantiles,np.inf])
                if len(edges)<3: continue
                bins=pd.cut(pd.to_numeric(g[series],errors="coerce"),edges,include_lowest=True,duplicates="drop")
                annotated=g.assign(regime=bins)
                for (experiment,regime),cell in annotated.groupby(["experiment","regime"],dropna=False,observed=True):
                    error=pd.to_numeric(cell.y_pred,errors="coerce")-pd.to_numeric(cell.y_true,errors="coerce")
                    regime_rows.append({"fold":fold,"horizon":int(h),"experiment":experiment,"regime_source":regime_source,"regime":str(regime),"thresholds_train":json.dumps(quantiles.tolist()),"n_rows":int(error.notna().sum()),"n_stations":int(cell.loc[error.notna(),"station_id"].nunique()),"mae_micro":float(error.abs().mean()) if error.notna().any() else None,"bias":float(error.mean()) if error.notna().any() else None})
            del g,combined,table
    if not prediction_rows:
        raise ValueError("No eligible validation observations in selected folds and horizons")
    validation={"status":"OK","unique_keys":True,"rows":prediction_rows,"horizons":sorted({h for _,h in partitions})}
    (output/"prediction_validation.json").write_text(json.dumps(validation,indent=2),encoding="utf-8")
    _write(pd.DataFrame(regime_rows),output/"regime_metrics.parquet")
    summary,contrasts=summarize_contrasts(pd.concat(contrasts_by_fold,ignore_index=True))
    if profile=="quick":
        summary["scope"]="SMOKE_ONLY"
        summary.loc[summary.n_folds.gt(0),"status"]="SMOKE_ONLY"
        summary.loc[~summary.horizon.isin(horizons),"status"]="SKIPPED"
        contrasts["scope"]="SMOKE_ONLY"
    _write(summary,output/"horizon_summary.parquet"); _write(contrasts,output/"paired_contrasts.parquet")
    (run_dir/"reports").mkdir(parents=True,exist_ok=True)
    summary.to_csv(run_dir/"reports"/"horizon_summary.csv",index=False)
    contrasts.to_csv(run_dir/"reports"/"paired_contrasts.csv",index=False)
    group_evidence=contrasts.copy()
    if len(group_evidence):
        group_evidence=group_evidence.rename(columns={"reference":"reference_experiment","candidate":"candidate_experiment"})
        group_evidence["model"]="LightGBM"; group_evidence["scope"]="fold"
    _write(group_evidence,run_dir/"evidence"/"group_evidence.parquet")
    recommendation={"status":"PREDEFINED","evidence_scope":"LightGBM outer validation only","sets":{"A00":resolve_experiments(features)["A00"],"A01":resolve_experiments(features)["A01"],"A04":resolve_experiments(features)["A04"],"A05":resolve_experiments(features)["A05"]},"by_horizon":{str(h):{"tree_based":{"experiment":"A05","status":"PREDEFINED","model":"LightGBM","features":resolve_experiments(features)["A05"]},"GRU_LSTM_TCN_TFT_Transformer_Mamba":{"status":"NOT_TESTED","reason":"Sequence model training is not implemented in this profile"},"TSFM":{"status":"NOT_TESTED","reason":"Checkpoint capabilities and pretraining overlap have not been verified"},"GNN":{"status":"NOT_TESTED","reason":"Graph artifacts do not establish predictive utility"},"Aurora":{"status":"NOT_TESTED","reason":"No timely gridded forecast inputs were evaluated"}} for h in range(1,8)}}
    evidence_dir=run_dir/"evidence"; evidence_dir.mkdir(parents=True,exist_ok=True)
    (evidence_dir/"recommended_feature_sets.json").write_text(json.dumps(recommendation,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    elapsed=time.perf_counter()-fit_started
    estimate.update({"fits_executed":fits_executed,"elapsed_seconds":elapsed,"seconds_per_fit_observed":elapsed/fits_executed if fits_executed else None,"budget_exhausted":budget_exhausted})
    (output/"runtime_estimate.json").write_text(json.dumps(estimate,indent=2)+"\n",encoding="utf-8")
    return {"prediction_rows":prediction_rows,"fits":fits_executed,"reused_or_resumed":len(audits)-fits_executed,"estimated_fits":estimate["estimated_fits"],"budget_exhausted":budget_exhausted}

def run_profile(frame: pd.DataFrame,manifest: dict,features: list[str],run_dir: Path,profile="standard",seed=42,resume=True,input_fingerprint="UNKNOWN",phases=None,folds=None,horizons=None,budget_minutes=0,*,workers=6,device="auto") -> dict:
    # Windows defaults redirected console output to a local code page, which can
    # fail on Thai status messages even after the results have been saved.
    import sys
    if sys.platform=="win32" and hasattr(sys.stdout,"reconfigure") and not sys.stdout.isatty():
        sys.stdout.reconfigure(encoding="utf-8")
    started=time.perf_counter()
    selected=set(phases or ("audit","statistics","temporal_frequency","spatial","stability","predictive")); results={}
    _progress(f"analysis started: profile={profile}, rows={len(frame):,}, features={len(features)}, phases={','.join(sorted(selected))}")
    if profile=="quick":
        # Use training history alone to select stations. Keep whole series for lag and FFT checks.
        dates=pd.to_datetime(frame.date)
        train=frame.loc[dates.le(FOLDS["F1"][0]),["station_id","pm25"]]
        counts=train.groupby("station_id").pm25.count()
        pool=counts[counts.ge(365)].index.sort_values()
        if not len(pool): pool=counts[counts.gt(0)].index.sort_values()
        if not len(pool): raise ValueError("No station with F1 training observations")
        stations=sorted(np.random.default_rng(seed).choice(pool.to_numpy(),min(6,len(pool)),replace=False).tolist())
        end=pd.Timestamp(max(FOLDS[f][2] for f in (folds or ["F1"])))
        frame=frame.loc[frame.station_id.isin(stations)&dates.le(end)].copy().reset_index(drop=True)
        origin=pd.to_datetime(frame.date)
        for h in range(1,8):
            beyond=origin+pd.Timedelta(days=h)>end
            target=f"target_pm25_t{h}"
            frame.loc[beyond,target]=np.nan
            frame.loc[beyond,target+"_available"]=False
        sample={"scope":"SMOKE_ONLY","seed":seed,"stations":stations,"rows":len(frame),
                "selection":"up to 6 stations with >=365 observed PM2.5 days in F1 training, otherwise any history",
                "end":str(end.date()),"folds":folds or ["F1"],"horizons":horizons or [1,7]}
        (run_dir/"quick_sample.json").write_text(json.dumps(sample,indent=2,default=str),encoding="utf-8")
        print(sample,flush=True)
    if "audit" in selected:
        _progress("phase audit: started")
        results["audit"]=run_audit(frame,manifest,features,run_dir,seed)
        _progress("phase audit: completed")
        labels=results["audit"]["labels"]
        if labels["status"]!="OK" or any(item.get("n_mask_label_conflict") for item in labels["horizons"]):
            raise ValueError("Label or mask audit failed. See validation.json")
    from .compute import resolve_compute
    xp,compute=resolve_compute(device if selected & {"statistics","spatial","predictive"} else "cpu",workers,"predictive" in selected)
    results["compute"]=compute
    (run_dir/"compute.json").write_text(json.dumps(compute,indent=2),encoding="utf-8")
    print(f"Arrays: {compute['arrays']}, LightGBM: {compute['lightgbm']}, threads: {compute['workers']}",flush=True)
    for key, condition, function, args_for_phase in (
        ("statistics", "statistics" in selected, run_statistics, (frame,features,run_dir,profile,seed,xp)),
        ("temporal_frequency", bool(selected & {"temporal","frequency","temporal_frequency"}), run_temporal_frequency, (frame,run_dir,profile)),
        ("spatial", "spatial" in selected, run_spatial, (frame,run_dir,profile,xp)),
        ("stability", "stability" in selected, run_stability, (frame,features,run_dir,seed)),
        ("predictive", "predictive" in selected, run_predictive, (frame,features,run_dir,profile,seed,resume,input_fingerprint,folds,horizons,budget_minutes)),
    ):
        if condition:
            _progress(f"phase {key}: started")
            if key=="predictive": results[key]=function(*args_for_phase,xp=xp,compute=compute)
            else: results[key]=function(*args_for_phase)
            _progress(f"phase {key}: completed")
    results["elapsed_seconds"]=time.perf_counter()-started
    (run_dir/"phase_status.json").write_text(json.dumps({"profile":profile,"phases":results},ensure_ascii=False,indent=2,default=str)+"\n",encoding="utf-8")
    return results
