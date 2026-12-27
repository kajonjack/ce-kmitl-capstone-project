from __future__ import annotations
import numpy as np
import pandas as pd

def ranking_stability(tables: dict[str,pd.DataFrame], score="pearson", top=(10,20)) -> dict:
    """Compare rankings only over features observed in every supplied slice."""
    if len(tables)<2: return {"status":"INSUFFICIENT_SLICES","n_slices":len(tables)}
    common=set.intersection(*(set(t.feature.dropna()) for t in tables.values()))
    if not common: return {"status":"NO_COMMON_FEATURES","n_common":0}
    vectors={k:t[t.feature.isin(common)].set_index("feature")[score].dropna() for k,t in tables.items()}
    common2=set.intersection(*(set(v.index) for v in vectors.values()))
    if not common2: return {"status":"NO_COMMON_MEASURED_FEATURES","n_common":0}
    ranked={k:v.loc[list(common2)].abs().rank(ascending=False,method="average") for k,v in vectors.items()}
    pairs=[]; names=list(ranked)
    for i,a in enumerate(names):
        for b in names[i+1:]:
            ra=ranked[a]; rb=ranked[b]; pairs.append({"slice_a":a,"slice_b":b,"spearman_rank_agreement":float(ra.corr(rb,method="spearman"))})
    overlaps={}
    for n in top:
        sets={k:set(v.nsmallest(min(n,len(v))).index) for k,v in ranked.items()}
        overlaps[str(n)]=[{"slice_a":a,"slice_b":b,"jaccard":len(sets[a]&sets[b])/len(sets[a]|sets[b]) if sets[a]|sets[b] else None} for i,a in enumerate(names) for b in names[i+1:]]
    return {"status":"OK","n_common":len(common2),"rank_agreement":pairs,"top_overlap":overlaps}
