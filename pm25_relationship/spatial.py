from __future__ import annotations
import numpy as np
import pandas as pd

def haversine_km(lat1,lon1,lat2,lon2):
    p1,p2=np.radians([lat1,lat2]); dl=np.radians(lon2-lon1); dp=p2-p1
    a=np.sin(dp/2)**2+np.cos(p1)*np.cos(p2)*np.sin(dl/2)**2
    return float(6371.0088*2*np.arcsin(np.sqrt(a)))

def bearing_degrees(lat1,lon1,lat2,lon2):
    p1,p2=np.radians([lat1,lat2]); dl=np.radians(lon2-lon1)
    y=np.sin(dl)*np.cos(p2); x=np.cos(p1)*np.sin(p2)-np.sin(p1)*np.cos(p2)*np.cos(dl)
    return float((np.degrees(np.arctan2(y,x))+360)%360)

def wind_edge_weight(distance_km: float,bearing_deg: float,wind_from_deg: float|None,sigma_km: float) -> float|None:
    if wind_from_deg is None or not np.isfinite(wind_from_deg) or sigma_km<=0: return None
    wind_to=np.radians((wind_from_deg+180)%360)
    angle=np.radians(bearing_deg)
    return float(np.exp(-((distance_km/sigma_km)**2))*max(0.0,np.cos(angle-wind_to)))

def build_node_registry(frame: pd.DataFrame, train_mask: pd.Series) -> pd.DataFrame:
    rows=[]; train=frame.loc[train_mask].copy()
    for (station,site),g in train.groupby(["station_id","site_id"],sort=True):
        lat=pd.to_numeric(g.lat,errors="coerce").dropna(); lon=pd.to_numeric(g.long,errors="coerce").dropna()
        if lat.empty or lon.empty: continue
        if lat.max()-lat.min()>1e-5 or lon.max()-lon.min()>1e-5: raise ValueError(f"Coordinates move within node {station}/{site}")
        rows.append({"node_id":f"{station}::{site}","station_id":station,"site_id":site,"latitude":float(lat.median()),"longitude":float(lon.median()),"first_train_date":str(pd.to_datetime(g.date).min().date()),"last_train_date":str(pd.to_datetime(g.date).max().date()),"n_train_rows":len(g)})
    return pd.DataFrame(rows).sort_values("node_id").reset_index(drop=True)

def distance_and_bearing(nodes: pd.DataFrame) -> tuple[pd.DataFrame,pd.DataFrame]:
    ids=nodes.node_id.tolist(); dist=pd.DataFrame(0.0,index=ids,columns=ids); bearing=pd.DataFrame(np.nan,index=ids,columns=ids)
    for i in range(len(nodes)):
        a=nodes.iloc[i]
        for j in range(i+1,len(nodes)):
            b=nodes.iloc[j]; d=haversine_km(a.latitude,a.longitude,b.latitude,b.longitude); az=bearing_degrees(a.latitude,a.longitude,b.latitude,b.longitude)
            dist.iloc[i,j]=dist.iloc[j,i]=d; bearing.iloc[i,j]=az; bearing.iloc[j,i]=(az+180)%360
    return dist,bearing

def _daily_nodes(frame, nodes, value):
    d = frame[["station_id", "site_id", "date", value]].copy()
    d["node"] = d.station_id.astype(str) + "::" + d.site_id.astype(str)
    d["date"] = pd.to_datetime(d.date)
    table = d.pivot(index="date", columns="node", values=value)
    return table.reindex(index=pd.date_range(d.date.min(), d.date.max()), columns=nodes.node_id)


def station_relationships(frame, nodes, min_overlap=365, anomaly_col=None, xp=np):
    from .compute import cross_pearson
    table = _daily_nodes(frame, nodes, anomaly_col or "pm25")
    values = table.to_numpy(float)
    pearson, n = cross_pearson(values, values, xp)
    spearman = table.corr("spearman", min_periods=min_overlap).to_numpy()
    i, j = np.triu_indices(len(nodes), 1)
    count = n[i,j]
    ok = (count >= min_overlap) & np.isfinite(spearman[i,j]) & np.isfinite(pearson[i,j])
    ids = nodes.node_id.to_numpy()
    return pd.DataFrame({"node_i":ids[i], "node_j":ids[j], "n_overlap":count,
                         "pearson":np.where(ok,pearson[i,j],np.nan),
                         "spearman":np.where(ok,spearman[i,j],np.nan),
                         "status":np.where(ok,"OK",np.where(count<min_overlap,"INSUFFICIENT_OVERLAP","CONSTANT")),
                         "value_type":"anomaly" if anomaly_col else "raw"})


def lagged_station_relationships(frame, nodes, max_lag=7, min_pairs=100, xp=np):
    from .compute import cross_pearson
    ids = nodes.node_id.to_numpy()
    x = _daily_nodes(frame, nodes, "pm25").to_numpy(float)
    i, j = np.where(~np.eye(len(ids),dtype=bool))
    rows=[]
    for lag in range(1,max_lag+1):
        r, n = cross_pearson(x[:-lag], x[lag:], xp)
        ok = (n[i,j] >= min_pairs) & np.isfinite(r[i,j])
        rows.append(pd.DataFrame({"source_node":ids[i], "target_node":ids[j],
                                  "lag_days":lag, "n_pair_valid":n[i,j],
                                  "pearson":np.where(ok,r[i,j],np.nan),
                                  "status":np.where(ok,"OK","INSUFFICIENT_DATA")}))
    return pd.concat(rows,ignore_index=True).sort_values(["source_node","target_node","lag_days"],ignore_index=True)

def graph_candidates(nodes: pd.DataFrame, distances: pd.DataFrame, relationships: pd.DataFrame|None=None, knn=(3,5,10), distance_km=(25,50,100,200), corr_thresholds=(.3,.5,.7), fold="F1") -> tuple[pd.DataFrame,dict]:
    ids=nodes.node_id.tolist(); edges=[]
    for node in ids: edges.append({"fold":fold,"graph":"self_loop","source_node":node,"target_node":node,"weight":1.0,"distance_km":0.0})
    for k in knn:
        for node in ids:
            candidates=distances.loc[node].drop(index=node).sort_values(kind="stable")
            for target,distance in candidates.head(min(k,len(candidates))).items(): edges.append({"fold":fold,"graph":f"knn_{k}","source_node":node,"target_node":target,"weight":1.0,"distance_km":float(distance)})
    for cutoff in distance_km:
        for a in ids:
            for b in ids:
                if a!=b and float(distances.loc[a,b])<=cutoff: edges.append({"fold":fold,"graph":f"distance_{cutoff}km","source_node":a,"target_node":b,"weight":1.0,"distance_km":float(distances.loc[a,b])})
    if relationships is not None:
        for row in relationships.itertuples(index=False):
            if row.status!="OK": continue
            for threshold in corr_thresholds:
                if row.pearson>=threshold:
                    for a,b in ((row.node_i,row.node_j),(row.node_j,row.node_i)): edges.append({"fold":fold,"graph":f"positive_corr_{threshold}","source_node":a,"target_node":b,"weight":float(row.pearson),"distance_km":float(distances.loc[a,b])})
    result=pd.DataFrame(edges).drop_duplicates(["fold","graph","source_node","target_node"],keep="first")
    nodes_meta={"fold":fold,"nodes":len(ids),"node_order":ids,"graphs":{},"tie_break":"distance ascending then node_id ascending","normalization":"unweighted candidates; correlation weights retain rho","isolated_policy":"retain nodes and report zero non-self degree"}
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components
    for name,g in result.groupby("graph"):
        nonself=g.loc[g.source_node.ne(g.target_node)]; degree=nonself.groupby("source_node").size()
        src=[ids.index(n) for n in nonself.source_node]; dst=[ids.index(n) for n in nonself.target_node]
        adjacency=csr_matrix((np.ones(len(src)),(src,dst)),shape=(len(ids),len(ids)))
        n_components,labels=connected_components(adjacency,directed=False,return_labels=True) if len(ids) else (0,np.array([],dtype=int))
        nodes_meta["graphs"][name]={"edges":len(g),"density":len(nonself)/max(1,len(ids)*(len(ids)-1)),"isolated_nodes":len(set(ids)-set(degree.index)),"connected_components":int(n_components),"component_sizes":np.bincount(labels).tolist() if len(labels) else []}
    return result,nodes_meta

def wind_conditioned_edges(nodes: pd.DataFrame,distances: pd.DataFrame,bearings: pd.DataFrame,wind_from_by_node: dict[str,float],sigma_km=50.0,issue_date=None) -> pd.DataFrame:
    """Compute directed i→j weights from wind known at issue time; missing wind masks edges."""
    rows=[]
    for source in nodes.node_id:
        for target in nodes.node_id:
            weight=None if source==target else wind_edge_weight(float(distances.loc[source,target]),float(bearings.loc[source,target]),wind_from_by_node.get(source),sigma_km)
            rows.append({"issue_date":str(issue_date) if issue_date is not None else None,"source_node":source,"target_node":target,"distance_km":float(distances.loc[source,target]),"bearing_deg":float(bearings.loc[source,target]) if pd.notna(bearings.loc[source,target]) else None,"wind_from_deg":wind_from_by_node.get(source),"weight":weight,"edge_mask":weight is not None,"sigma_km":sigma_km,"wind_convention":"meteorological wind-from; converted to wind-to by +180 degrees"})
    return pd.DataFrame(rows)
