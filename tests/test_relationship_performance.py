import numpy as np
import pandas as pd
from pm25_relationship.compute import cross_pearson, resolve_compute
from pm25_relationship.experiments import paired_block_bootstrap
from pm25_relationship.spatial import lagged_station_relationships
from pm25_relationship.statistics import correlation_matrices


def test_auto_cpu_mode_and_pairwise_complete_matrices():
    xp, plan = resolve_compute("cpu", 1)
    assert xp is np and plan["workers"] == 1
    data = pd.DataFrame({"a": [3, 4, 4, 2, 1, 0], "b": [4, np.nan, 7, 3, 1, np.nan],
                         "c": [2] * 6, "d": [np.nan] * 6})
    pearson, spearman, counts, pairs = correlation_matrices(data, list(data), 3)
    np.testing.assert_allclose(pearson, data.corr(min_periods=3), atol=1e-12)
    assert np.isclose(spearman.loc["a","b"], data.a.corr(data.b, method="spearman"))
    assert counts.loc["a","b"] == 4 and len(pairs) == 6
    assert pd.isna(pearson.loc["a","c"])
    x = np.array([[1.,np.nan],[np.nan,2.],[3.,4.],[4.,8.]])
    r,n = cross_pearson(x*1e-9, x)
    assert n[0,1] == 2 and np.isclose(r[0,1],1.)


def test_station_lags_use_calendar_and_preserve_direction():
    data = pd.DataFrame({"station_id":["a"]*4+["b"]*4,"site_id":"x",
                         "date":pd.date_range("2020-02-27",periods=5).delete(2).tolist()*2,
                         "pm25":[1,6,2,5,8,2,0,4]})
    nodes = pd.DataFrame({"node_id":["a::x","b::x"]})
    edges = lagged_station_relationships(data,nodes,max_lag=1,min_pairs=2)
    assert list(edges.n_pair_valid) == [2,2]
    np.testing.assert_allclose(edges.pearson,[1.,1.],atol=1e-12)


def test_bootstrap_matches_explicit_resampling_with_repeated_station_days():
    rows=[(d,s,i+s,2*s,0.) for i,d in enumerate(pd.date_range("2020-01-01",periods=15))
          for s in (1,2,3) if i%s==0]
    d=pd.DataFrame(rows,columns=["origin_date","station_id","model_a","model_b","y_true"])
    d["fold"]="F1"
    result=paired_block_bootstrap(d,"model_a","model_b",block_days=5,n_boot=25,seed=11)
    rng=np.random.default_rng(11)
    group=d.groupby("origin_date")
    samples=[]
    for _ in range(25):
        dates=[day for i in rng.integers(0,11,size=3) for day in sorted(group.groups)[i:i+5]]
        sampled=pd.concat([group.get_group(day) for day in dates])
        samples.append((sampled.model_a-sampled.model_b).groupby(sampled.station_id).mean().mean())
    np.testing.assert_allclose([result["ci_low"],result["ci_high"]],np.percentile(samples,[2.5,97.5]))
