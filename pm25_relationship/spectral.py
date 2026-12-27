from __future__ import annotations
import numpy as np
import pandas as pd
from scipy.signal import periodogram, get_window

def rolling_spectral(values, window: int, min_scale: float=1e-30) -> dict:
    """Reference one-sided Hann periodogram; only a complete finite causal window is accepted."""
    x=np.asarray(values,dtype=float)
    null={k:None for k in ("dominant_period","total_power","high_freq_power_ratio","mid_freq_power_ratio","low_freq_power_ratio","spectral_entropy")}
    if len(x)!=window or not np.isfinite(x).all(): return null|{"status":"INCOMPLETE_WINDOW"}
    x=x-x.mean()
    if np.max(np.abs(x),initial=0)==0: return null|{"total_power":0.0,"status":"CONSTANT_SIGNAL"}
    # The published F9 rolling windows use np.hanning (symmetric Hann).
    taper=get_window("hann",window,fftbins=False)
    freq,density=periodogram(x,fs=1.0,window=taper,nfft=window,detrend=False,return_onesided=True,scaling="density")
    delta_f=float(freq[1]-freq[0]); power=density[1:]*delta_f; freq=freq[1:]
    total=float(power.sum())
    if total <= min_scale: return null|{"total_power":total,"status":"ZERO_POWER_NONCONSTANT"}
    period=1/freq; bands=((period>=2)&(period<7),(period>=7)&(period<14),(period>=14)&(period<=window))
    probs=power/total; positive=probs>0
    entropy=float(-(probs[positive]*np.log(probs[positive])).sum()/np.log(len(probs))) if len(probs)>1 else 0.0
    out={"dominant_period":float(period[np.argmax(power)]),"total_power":total,"high_freq_power_ratio":float(power[bands[0]].sum()/total),"mid_freq_power_ratio":float(power[bands[1]].sum()/total),"low_freq_power_ratio":float(power[bands[2]].sum()/total),"spectral_entropy":entropy,"status":"OK"}
    return out

def contiguous_runs(frame, value_col: str):
    keys=[name for name in ("station_id","site_id","segment_id") if name in frame]
    data=frame.sort_values([*keys,"date"])
    dates=pd.to_datetime(data.date)
    valid=data[value_col].notna()
    boundary=dates.diff().ne(pd.Timedelta(days=1)) | ~valid.shift(fill_value=False)
    for key in keys:
        boundary |= data[key].ne(data[key].shift()).fillna(True).astype(bool)
    run_id=boundary.loc[valid].astype("int64").cumsum()
    return [g for _,g in data.loc[valid].groupby(run_id,sort=False)]
