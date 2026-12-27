from __future__ import annotations
import numpy as np
import pandas as pd
from .experiments import paired_block_bootstrap

def paired_metrics(predictions: pd.DataFrame, reference: str, candidate: str) -> dict:
    keys=["fold","series_id","origin_date","horizon","target_date"]
    ref=predictions[predictions.experiment.eq(reference)][[*keys,"station_id","y_true","y_pred"]].rename(columns={"y_pred":"prediction_ref"})
    can=predictions[predictions.experiment.eq(candidate)][[*keys,"y_true","y_pred"]].rename(columns={"y_pred":"prediction_candidate","y_true":"y_true_candidate"})
    pair=ref.merge(can,on=keys,how="inner",validate="one_to_one",suffixes=("","_can"))
    if not np.allclose(pair.y_true,pair.y_true_candidate,rtol=0,atol=0,equal_nan=True): raise ValueError("Paired predictions disagree on y_true")
    pair=pair.dropna(subset=["prediction_ref","prediction_candidate","y_true"])
    if pair.empty: return {"reference":reference,"candidate":candidate,"n_keys":0,"gain":None,"status":"NO_COMMON_KEYS"}
    err_ref=(pair.prediction_ref-pair.y_true).abs(); err_can=(pair.prediction_candidate-pair.y_true).abs()
    macro_ref=err_ref.groupby(pair.station_id).mean().mean(); macro_can=err_can.groupby(pair.station_id).mean().mean()
    error_ref=pair.prediction_ref-pair.y_true; error_can=pair.prediction_candidate-pair.y_true
    return {"reference":reference,"candidate":candidate,"n_keys":len(pair),"n_stations":pair.station_id.nunique(),"mae_reference_macro":float(macro_ref),"mae_candidate_macro":float(macro_can),"rmse_reference":float(np.sqrt(np.mean(error_ref**2))),"rmse_candidate":float(np.sqrt(np.mean(error_can**2))),"bias_reference":float(error_ref.mean()),"bias_candidate":float(error_can.mean()),"gain":float(macro_ref-macro_can),"status":"OK"}

def horizon_summary(predictions: pd.DataFrame, status="PARTIAL") -> pd.DataFrame:
    rows=[]
    for h in range(1,8):
        row={"horizon":h,"status":status,"n_folds":0,"n_stations":None,"n_keys":None,"coverage":None,"mae_persistence":None,"mae_A00":None,"mae_A01":None,"mae_A04":None,"mae_A05":None,"gain_A00_A05":None,"ci_low":None,"ci_high":None,"gain_A01_A05":None,"gain_H00_H01":None,"gain_M00_M01":None}
        subset=predictions[predictions.horizon.eq(h)]
        if not subset.empty:
            row["n_folds"]=int(subset.fold.nunique()); row["n_stations"]=int(subset.station_id.nunique()); row["n_keys"]=int(subset[subset.experiment.eq("A00")].shape[0])
            row["status"]="PARTIAL"
        rows.append(row)
    return pd.DataFrame(rows)

CONTRASTS=(("A00","A05"),("A00","A01"),("A00","A04"),("A01","A05"),("A04","A05"),("H00","H01"),("M00","M01"))

def fold_contrasts(predictions: pd.DataFrame,seed=42,bootstrap_replicates=500,block_days=28,xp=np,calendar=None):
    rows=[]
    fold_calendars={}
    if not predictions.empty:
        for fold,g in predictions.groupby("fold",sort=False):
            first=pd.to_datetime(g.origin_date).min().normalize(); last=pd.to_datetime(g.origin_date).max().normalize()
            fold_calendars[fold]=calendar if calendar is not None else pd.date_range(first,last,freq="D").to_numpy(dtype="datetime64[ns]")
    for fold in sorted(predictions.fold.dropna().unique()):
        for h in sorted(predictions.horizon.dropna().unique()):
            subset=predictions.loc[predictions.fold.eq(fold)&predictions.horizon.eq(h)]
            available=set(subset.experiment.dropna())
            core=("A00","A01","A04","A05")
            common_core=None
            if set(core)<=available:
                keycols=["series_id","origin_date","target_date"]
                valid_core=subset.loc[subset.experiment.isin(core)&subset.y_pred.notna()]
                matched=valid_core.groupby(keycols,sort=False).experiment.transform("nunique").eq(len(core))
                common_core=valid_core.loc[matched]
            n_eligible=len(subset.drop_duplicates(["series_id","origin_date","target_date"]))
            pairs=list(CONTRASTS)
            pairs.extend((name,"A05") for name in available if name.startswith("D_G"))
            if "P00" in available:
                pairs.extend(("P00",name) for name in ("A00","A01","A04","A05","H00","H01","M00","M01") if name in available)
            for ref,candidate in pairs:
                if ref not in available or candidate not in available: continue
                comparison=subset
                if ref in core and candidate in core and common_core is not None:
                    comparison=common_core
                score=paired_metrics(comparison,ref,candidate)
                if ref=="P00":
                    native=subset.loc[subset.experiment.eq("P00")]
                    score["persistence_native_rows"]=len(native)
                    score["persistence_native_coverage"]=float(native.y_pred.notna().mean()) if len(native) else None
                ref_rows=comparison.loc[comparison.experiment.eq(ref),["fold","series_id","origin_date","horizon","target_date","station_id","y_true","y_pred"]].rename(columns={"y_pred":"reference"})
                can_rows=comparison.loc[comparison.experiment.eq(candidate),["fold","series_id","origin_date","horizon","target_date","y_true","y_pred"]].rename(columns={"y_pred":"candidate","y_true":"y_true_candidate"})
                paired=ref_rows.merge(can_rows,on=["fold","series_id","origin_date","horizon","target_date"],how="inner",validate="one_to_one")
                if not paired.empty:
                    if not np.allclose(paired.y_true,paired.y_true_candidate,rtol=0,atol=0,equal_nan=True): raise ValueError("Paired model keys have different y_true")
                    interval=paired_block_bootstrap(paired,"reference","candidate",block_days=block_days,n_boot=bootstrap_replicates,seed=seed,calendar_dates=fold_calendars.get(fold),xp=xp)
                else: interval={"ci_low":None,"ci_high":None,"status":"NO_COMMON_KEYS"}
                row={"fold":fold,"horizon":int(h),**score,"ci_low":interval.get("ci_low"),"ci_high":interval.get("ci_high"),"bootstrap_status":interval.get("status"),"sample_set":"common_four_way_A00_A01_A04_A05" if ref in core and candidate in core and common_core is not None else f"common:{ref}:{candidate}"}
                row["n_eligible"]=n_eligible
                if ref=="A00" and candidate=="A05":
                    row["_stations"]=paired.dropna(subset=["reference","candidate","y_true"]).station_id.unique().tolist()
                if ref.startswith("D_G") and candidate=="A05": row["experiment_group"]=ref
                rows.append(row)
    long=pd.DataFrame(rows) if rows else pd.DataFrame(columns=["fold","horizon","reference","candidate","gain","status"])
    if not long.empty:
        interaction=[]
        for (fold,h),part in long.groupby(["fold","horizon"],sort=False):
            lookup={(r.reference,r.candidate):r for r in part.itertuples(index=False)}
            required=[("A00","A01"),("A00","A04"),("A01","A05"),("A04","A05")]
            if all(pair in lookup for pair in required):
                a00a01=lookup[("A00","A01")].mae_reference_macro-lookup[("A00","A01")].mae_candidate_macro
                a00a04=lookup[("A00","A04")].mae_reference_macro-lookup[("A00","A04")].mae_candidate_macro
                a01a05=lookup[("A01","A05")].mae_reference_macro-lookup[("A01","A05")].mae_candidate_macro
                interaction.append({"fold":fold,"horizon":h,"fft_calendar_interaction_gain":float(a01a05-a00a04),"sample_set":"common_four_way_A00_A01_A04_A05"})
        interaction_frame=pd.DataFrame(interaction)
        if len(interaction_frame): long=long.merge(interaction_frame,on=["fold","horizon","sample_set"],how="left")
    return long

def evaluate_predictions(predictions: pd.DataFrame,seed=42,bootstrap_replicates=500,block_days=28,xp=np):
    return summarize_contrasts(fold_contrasts(predictions,seed,bootstrap_replicates,block_days,xp))

def summarize_contrasts(long):
    summary=[]
    for h in range(1,8):
        row={"horizon":h,"status":"BLOCKED_NO_PREDICTIONS","n_folds":0,"n_stations":None,"n_keys":None,"coverage":None,"persistence_native_coverage":None,"mae_persistence":None,"mae_A00":None,"mae_A01":None,"mae_A04":None,"mae_A05":None,"gain_A00_A05":None,"ci_low":None,"ci_high":None,"gain_A01_A05":None,"gain_H00_H01":None,"gain_M00_M01":None,"sample_set_A00_A05":None}
        part=long.loc[long.horizon.eq(h)]
        if len(part):
            main=part.loc[part.reference.eq("A00")&part.candidate.eq("A05")&part.status.eq("OK")]
            if len(main):
                row.update(status="PARTIAL",n_folds=int(main.fold.nunique()),gain_A00_A05=float(main.gain.mean()),ci_low=float(main.ci_low.mean()) if main.ci_low.notna().any() else None,ci_high=float(main.ci_high.mean()) if main.ci_high.notna().any() else None,sample_set_A00_A05="paired_common_keys")
                row["n_keys"]=int(main.n_keys.sum())
                row["n_eligible"]=int(main.n_eligible.sum())
                row["coverage"]=row["n_keys"]/row["n_eligible"] if row["n_eligible"] else None
                row["n_stations"]=len(set().union(*main["_stations"]))
                row["mae_A00"]=float(main.mae_reference_macro.mean()); row["mae_A05"]=float(main.mae_candidate_macro.mean())
                interactions=main.fft_calendar_interaction_gain.dropna() if "fft_calendar_interaction_gain" in main else pd.Series(dtype=float)
                if len(interactions): row["fft_calendar_interaction_gain"]=float(interactions.mean())
            for ref,candidate,ref_col,can_col in (("A00","A01","mae_A00_ref_A01","mae_A01"),("A00","A04","mae_A00_ref_A04","mae_A04")):
                rows_pair=part.loc[part.reference.eq(ref)&part.candidate.eq(candidate)]
                if len(rows_pair): row[can_col]=float(rows_pair.mae_candidate_macro.mean())
            p00=part.loc[part.reference.eq("P00")&part.candidate.eq("A00")]
            if len(p00):
                row["mae_persistence"]=float(p00.mae_reference_macro.mean())
                if p00.persistence_native_coverage.notna().any(): row["persistence_native_coverage"]=float(p00.persistence_native_coverage.mean())
            for ref,candidate,key in (("A00","A01","gain_A00_A01"),("A00","A04","gain_A00_A04"),("A01","A05","gain_A01_A05"),("A04","A05","gain_A04_A05"),("H00","H01","gain_H00_H01"),("M00","M01","gain_M00_M01")):
                gain=part.loc[part.reference.eq(ref)&part.candidate.eq(candidate),"gain"]
                if len(gain): row[key]=float(gain.mean())
        summary.append(row)
    return pd.DataFrame(summary),long.drop(columns="_stations",errors="ignore")
