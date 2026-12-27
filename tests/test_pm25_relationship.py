import unittest
import numpy as np
import pandas as pd
import json, tempfile
from pathlib import Path

from pm25_relationship.registry import FOURIER,SPECTRAL,build_registry,validate_v2_features
from pm25_relationship.splits import fold_masks,parse_mask
from pm25_relationship.statistics import pair_association
from pm25_relationship.spectral import contiguous_runs, rolling_spectral
from pm25_relationship.spatial import haversine_km,bearing_degrees,wind_edge_weight
from pm25_relationship.frequency import welch_relationship
from pm25_relationship.temporal import lag_horizon_table
from pm25_relationship.experiments import resolve_all_experiments
from pm25_relationship.experiments import resolve_history_experiments,paired_block_bootstrap
from pm25_relationship.evaluation import paired_metrics
from pm25_relationship.loader import load_analysis_view
from pm25_relationship.validation import label_audit
from pm25_relationship.spatial import build_node_registry,distance_and_bearing,graph_candidates
from pm25_relationship.statistics import correlation_matrices,correlation_clusters
from pm25_relationship.temporal import fit_monthly_anomalies,lookback_coverage
from pm25_relationship.validation import fourier_calendar_audit,causal_prefix_check

class RelationshipTests(unittest.TestCase):
    def test_registry_rejects_non_input_and_duplicate_names(self):
        with self.assertRaisesRegex(ValueError,"Duplicate"):
            build_registry(["pm25","pm25"])
        with self.assertRaisesRegex(ValueError,"Non-input"):
            build_registry(["target_pm25_t1"])
        self.assertEqual(len(FOURIER),10)
        self.assertEqual(len(SPECTRAL),72)

    def test_masks_are_strict_and_parse_false_as_false(self):
        self.assertEqual(parse_mask(pd.Series(["False","true",0,1])).tolist(),[False,True,False,True])
        with self.assertRaisesRegex(ValueError,"Ambiguous"):
            parse_mask(pd.Series(["nope"]))

    def test_fold_uses_target_date_per_horizon(self):
        f=pd.DataFrame({"date":["2023-12-28","2023-12-31","2024-12-28"],"target_pm25_t3":[1,2,3],"target_pm25_t3_available":["True"]*3})
        train,valid=fold_masks(f,3,"F4")
        self.assertEqual(train.tolist(),[True,False,False])
        self.assertEqual(valid.tolist(),[False,True,True])

    def test_pairwise_missing_and_constant_status(self):
        y=pd.Series(np.arange(150,dtype=float)); x=y.copy(); x.iloc[0:10]=np.nan
        result=pair_association(x,y,min_n=100)
        self.assertEqual(result["n_pair_valid"],140)
        self.assertAlmostEqual(result["pearson"],1.0)
        self.assertEqual(pair_association(pd.Series([1.]*110),pd.Series(range(110)),100)["status"],"CONSTANT")

    def test_spectral_status_and_period(self):
        self.assertEqual(rolling_spectral(np.ones(28),28)["status"],"CONSTANT_SIGNAL")
        self.assertEqual(rolling_spectral([1.]*27,28)["status"],"INCOMPLETE_WINDOW")
        period=7; t=np.arange(56); out=rolling_spectral(np.sin(2*np.pi*t/period),56)
        self.assertAlmostEqual(out["dominant_period"],7,delta=1.0)
        self.assertAlmostEqual(out["high_freq_power_ratio"]+out["mid_freq_power_ratio"]+out["low_freq_power_ratio"],1.0,places=6)

    def test_f9_symmetric_hann_and_arrow_series_boundaries(self):
        from feature_relationships.src.fourier import _metrics
        values=np.arange(28,dtype=float)**2
        self.assertAlmostEqual(rolling_spectral(values,28)["total_power"],_metrics(values)[1])
        d=pd.DataFrame({"station_id":pd.Series(["001"]*6,dtype="string[pyarrow]"),
                        "site_id":pd.Series(["a","a","a","a","b","b"],dtype="string[pyarrow]"),
                        "segment_id":1,"date":pd.date_range("2020-01-01",periods=6),
                        "pm25":[1.,2.,np.nan,3.,4.,5.]})
        self.assertEqual([r.pm25.tolist() for r in contiguous_runs(d,"pm25")],[[1.,2.],[3.],[4.,5.]])

    def test_spatial_and_wind_conventions(self):
        self.assertAlmostEqual(haversine_km(0,0,0,1),111.195,delta=.2)
        self.assertAlmostEqual(bearing_degrees(0,0,1,0),0,places=5)
        self.assertGreater(wind_edge_weight(10,0,180,50),0.9)
        self.assertIsNone(wind_edge_weight(10,0,None,50))

    def test_frequency_requires_multiple_complete_shared_windows(self):
        x=np.sin(np.arange(500)*2*np.pi/7)
        self.assertEqual(welch_relationship(x[:112],x[:112])["status"],"INSUFFICIENT_SEGMENTS")
        result=welch_relationship(x,x)
        self.assertEqual(result["status"],"OK")
        self.assertGreaterEqual(result["n_windows"],4)

    def test_lag_horizon_uses_exact_dates(self):
        rows=[]
        for d,v in [("2024-01-01",1.),("2024-01-03",3.),("2024-01-04",4.)]:
            rows.append({"station_id":"001","site_id":"A","segment_id":1,"date":d,"x":v,**{f"target_pm25_t{h}":v for h in range(1,8)}})
        result=lag_horizon_table(pd.DataFrame(rows),"x",horizons=[1],max_lag=1)
        self.assertEqual(int(result.loc[result.lag_days.eq(1),"n_pair_valid"].iloc[0]),1)

    def test_predefined_feature_set_sizes_and_aliases(self):
        features=[f"base_feature_{i:03d}" for i in range(125)]+FOURIER+SPECTRAL
        sets=resolve_all_experiments(features)
        self.assertEqual([len(sets[k]) for k in ("A00","A01","A02","A03","A04","A05")],[125,135,137,147,197,207])
        self.assertEqual(sets["B00"],sets["C00"])
        self.assertEqual(sets["B01"],sets["A03"])
        self.assertEqual(sets["B07"],sets["C03"])

    def test_history_control_design_sizes(self):
        features=[f"base_feature_{i:03d}" for i in range(125)]+FOURIER+SPECTRAL
        from pm25_relationship.experiments import add_history_controls
        panel=pd.DataFrame({"station_id":"001","site_id":"a","segment_id":1,
                            "date":pd.date_range("2020-01-01",periods=60),
                            "xgboost_history_valid":True,"tft_history_valid":True})
        for source in ("pm25","wind_speed_avg","rainfall","hotspot_count_20km","co_mean_kgkg","aod550_mean"):
            panel[source]=np.arange(len(panel),dtype=float)
        panel=panel.drop(index=30).sample(frac=1,random_state=42)
        controls=add_history_controls(panel)
        self.assertTrue(controls.index.equals(panel.index))
        self.assertAlmostEqual(controls.loc[27,"pm25_history_28d_slope"],1.0)
        self.assertTrue(pd.isna(controls.loc[31,"pm25_history_28d_mean"]))
        self.assertEqual(controls.loc[31,"pm25_history_28d_valid"],0)
        temporary=[name for name in controls if name not in panel]
        sets=resolve_history_experiments(features,temporary)
        self.assertEqual([len(sets[k]) for k in ("H00","H01","M00","M01")],[195,267,159,231])

    def test_paired_gain_sign_and_common_keys(self):
        d=pd.DataFrame([
            {"fold":"F1","series_id":"a","origin_date":"2024-01-01","horizon":1,"target_date":"2024-01-02","station_id":"A","experiment":"A00","y_true":10.,"y_pred":8.},
            {"fold":"F1","series_id":"a","origin_date":"2024-01-01","horizon":1,"target_date":"2024-01-02","station_id":"A","experiment":"A05","y_true":10.,"y_pred":9.},
        ])
        result=paired_metrics(d,"A00","A05")
        self.assertEqual(result["gain"],1.0)

    def test_monthly_anomaly_fit_uses_train_only(self):
        train=pd.DataFrame({"station_id":["A"]*40,"date":pd.date_range("2020-01-01",periods=40),"x":np.arange(40,dtype=float)})
        apply=pd.DataFrame({"station_id":["A","A"],"date":["2021-01-01","2021-01-02"],"x":[10.,11.]})
        first,_=fit_monthly_anomalies(train,apply,["x"],min_station_month=1)
        changed=apply.copy(); changed.loc[1,"x"]=1e9
        second,_=fit_monthly_anomalies(train,changed,["x"],min_station_month=1)
        self.assertEqual(first.loc[0,"x_monthly_anomaly"],second.loc[0,"x_monthly_anomaly"])

    def test_block_bootstrap_is_seeded_and_paired(self):
        d=pd.DataFrame([{"fold":"F1","origin_date":date,"station_id":station,"y_true":1.,"ref":2.,"candidate":1.} for date in pd.date_range("2020-01-01",periods=60) for station in ("A","B")])
        a=paired_block_bootstrap(d,"ref","candidate",block_days=7,n_boot=30,seed=9)
        b=paired_block_bootstrap(d,"ref","candidate",block_days=7,n_boot=30,seed=9)
        self.assertEqual(a,b)
        self.assertEqual(a["gain"],1.0)

    def test_loader_masks_holdout_origins_and_crossing_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); data=root/"data.csv"; manifest=root/"manifest.json"
            pd.DataFrame({"station_id":["001","001","001"],"site_id":["A"]*3,"date":["2024-12-30","2024-12-31","2025-01-01"],"target_pm25_t1":[11,12,13],"target_pm25_t1_available":[True]*3}).to_csv(data,index=False)
            manifest.write_text(json.dumps({"features":[]}),encoding="utf-8")
            loaded=load_analysis_view(str(data),str(manifest))
            self.assertEqual(loaded.status,"LOCAL_SOURCE_UNVERIFIED")
            self.assertEqual(loaded.frame.date.tolist(),["2024-12-30","2024-12-31"])
            self.assertTrue(pd.isna(loaded.frame.loc[1,"target_pm25_t1"]))
            self.assertFalse(bool(loaded.frame.loc[1,"target_pm25_t1_available"]))

    def test_label_audit_checks_exact_target_date_and_mask(self):
        dates=pd.date_range("2024-01-01",periods=10)
        d=pd.DataFrame({"station_id":"A","site_id":"S","segment_id":1,"date":dates.strftime("%Y-%m-%d"),"pm25":np.arange(10,dtype=float)})
        for h in range(1,8):
            d[f"target_pm25_t{h}"]=d.pm25.shift(-h)
            d[f"target_pm25_t{h}_available"]=d[f"target_pm25_t{h}"].notna()
        self.assertEqual(label_audit(d)["status"],"OK")
        d.loc[0,"target_pm25_t1"]=999
        self.assertEqual(label_audit(d)["status"],"FAILED")

    def test_pairwise_matrix_keeps_nulls_out_of_clustering(self):
        d=pd.DataFrame({"a":np.arange(120,dtype=float),"b":np.arange(120,dtype=float),"c":[np.nan]*120})
        pearson,_,counts,_=correlation_matrices(d,["a","b","c"],min_n=100)
        clusters,excluded=correlation_clusters(pearson,counts,min_n=100)
        self.assertEqual(clusters[["feature_a","feature_b"]].drop_duplicates().shape[0],1)
        self.assertIn("c",set(excluded.feature))

    def test_spatial_node_registry_and_graph_masks_follow_train_nodes(self):
        d=pd.DataFrame({"station_id":["001","002"],"site_id":["A","B"],"lat":[0.,0.],"long":[0.,1.],"date":["2024-01-01","2024-01-01"]})
        nodes=build_node_registry(d,pd.Series([True,True]))
        distance,bearing=distance_and_bearing(nodes)
        self.assertAlmostEqual(distance.iloc[0,1],111.195,delta=.2)
        edges,meta=graph_candidates(nodes,distance,knn=(1,),distance_km=(200,),fold="F1")
        self.assertEqual(len(edges.loc[edges.graph.eq("self_loop")]),2)
        self.assertEqual(meta["nodes"],2)

    def test_lookback_counts_calendar_gaps_and_missing_values_separately(self):
        d=pd.DataFrame({"station_id":"A","site_id":"S","segment_id":1,"date":["2024-01-01","2024-01-02","2024-01-04","2024-01-05"],"x":[1.,2.,np.nan,4.]})
        result=lookback_coverage(d,"x",windows=(2,))
        self.assertEqual(int(result.loc[0,"n_calendar_history_valid"]),2)
        self.assertEqual(int(result.loc[0,"n_strict_history_valid"]),1)

    def test_fourier_phase_audit_and_reference_prefix_invariance(self):
        dates=pd.date_range("2020-12-29",periods=5)
        angle=2*np.pi*(dates.day_of_year-1)/np.where(dates.is_leap_year,366,365)
        week=2*np.pi*dates.day_of_week/7
        d=pd.DataFrame({"date":dates.strftime("%Y-%m-%d"),"doy_sin":np.sin(angle),"doy_cos":np.cos(angle),"dow_sin":np.sin(week),"dow_cos":np.cos(week)})
        for k in (2,3,4): d[f"fourier_annual_sin_{k}"]=np.sin(k*angle); d[f"fourier_annual_cos_{k}"]=np.cos(k*angle)
        for k in (2,3): d[f"fourier_weekly_sin_{k}"]=np.sin(k*week); d[f"fourier_weekly_cos_{k}"]=np.cos(k*week)
        self.assertEqual(fourier_calendar_audit(d)["status"],"OK")
        result=causal_prefix_check(np.arange(40,dtype=float),28,35)
        self.assertEqual(result["status"],"PASS")
        self.assertEqual(result["upstream_status"],"UPSTREAM_NOT_EXECUTED")

if __name__=="__main__": unittest.main()
