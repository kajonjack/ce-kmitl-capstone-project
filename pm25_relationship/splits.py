from __future__ import annotations
import pandas as pd

FOLDS={"F1":("2020-12-31","2021-01-01","2021-12-31"),"F2":("2021-12-31","2022-01-01","2022-12-31"),"F3":("2022-12-31","2023-01-01","2023-12-31"),"F4":("2023-12-31","2024-01-01","2024-12-31")}

def parse_mask(values: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(values) and not values.isna().any():
        return values.astype(bool)
    mapping={True:True,False:False,1:True,0:False,"true":True,"false":False,"1":True,"0":False}
    parsed=values.map(lambda x: mapping.get(x, mapping.get(str(x).strip().lower()) if isinstance(x,str) else None))
    if parsed.isna().any(): raise ValueError(f"Ambiguous boolean mask values: {values[parsed.isna()].drop_duplicates().tolist()}")
    return parsed.astype(bool)

def fold_masks(frame: pd.DataFrame, horizon: int, fold: str) -> tuple[pd.Series,pd.Series]:
    if fold not in FOLDS: raise ValueError(f"Unknown fold: {fold}")
    t=pd.to_datetime(frame.date); target=t+pd.to_timedelta(horizon,unit="D"); cutoff,val_start,val_end=map(pd.Timestamp,FOLDS[fold])
    label=f"target_pm25_t{horizon}"; avail=f"{label}_available"
    valid_label=frame[label].notna()
    if avail in frame: valid_label &= parse_mask(frame[avail])
    origin=pd.to_datetime(frame.date)
    train=(origin.ge(pd.Timestamp("2017-01-01")) & target.le(cutoff) & valid_label)
    valid=(origin.ge(cutoff) & target.between(val_start,val_end) & valid_label)
    return train,valid

def split_audit(frame: pd.DataFrame) -> pd.DataFrame:
    rows=[]
    for fold in FOLDS:
        for h in range(1,8):
            tr,va=fold_masks(frame,h,fold)
            rows.append({"fold":fold,"horizon":h,"n_train":int(tr.sum()),"n_validation":int(va.sum()),"train_max_target":(pd.to_datetime(frame.loc[tr,"date"])+pd.Timedelta(days=h)).max(),"validation_min_target":(pd.to_datetime(frame.loc[va,"date"])+pd.Timedelta(days=h)).min()})
    return pd.DataFrame(rows)
