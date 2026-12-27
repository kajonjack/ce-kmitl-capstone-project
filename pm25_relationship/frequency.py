from __future__ import annotations
import numpy as np
from scipy.signal import welch, csd, get_window

def welch_psd(values,nperseg=112,overlap=.5):
    x=np.asarray(values,dtype=float)
    if len(x)<nperseg or not np.isfinite(x).all(): return {"status":"INSUFFICIENT_RESOLUTION","n_days":len(x),"n_windows":0,"frequency":None,"power":None,"delta_f":None}
    noverlap=int(round(nperseg*overlap)); step=nperseg-noverlap
    n_windows=1+(len(x)-nperseg)//step
    window=get_window("hann",nperseg,fftbins=True)
    freq,power=welch(x,fs=1.0,window=window,nperseg=nperseg,noverlap=noverlap,nfft=nperseg,detrend="constant",scaling="density",return_onesided=True)
    if np.max(np.abs(power),initial=0)==0: return {"status":"CONSTANT_SIGNAL","n_days":len(x),"n_windows":n_windows,"frequency":freq,"power":power,"delta_f":float(freq[1]-freq[0])}
    return {"status":"OK","n_days":len(x),"n_windows":n_windows,"frequency":freq,"power":power,"delta_f":float(freq[1]-freq[0])}

def welch_relationship(x, y, nperseg=112, minimum_windows=4, overlap=.5):
    """Shared complete-window Welch/CSD summaries; refuses a single-window coherence."""
    x=np.asarray(x,dtype=float); y=np.asarray(y,dtype=float)
    if x.shape!=y.shape: raise ValueError("Paired frequency series must have identical lengths")
    step=max(1,int(round(nperseg*(1-overlap))))
    starts=list(range(0,max(0,len(x)-nperseg+1),step))
    starts=[i for i in starts if np.isfinite(x[i:i+nperseg]).all() and np.isfinite(y[i:i+nperseg]).all()]
    if len(starts)<minimum_windows:
        return {"status":"INSUFFICIENT_SEGMENTS","n_windows":len(starts),"coherence":None,"csd_real":None,"csd_imag":None,"frequency":None}
    window=get_window("hann",nperseg,fftbins=True); pxx=[]; pyy=[]; pxy=[]
    for start in starts:
        a=x[start:start+nperseg]-np.mean(x[start:start+nperseg]); b=y[start:start+nperseg]-np.mean(y[start:start+nperseg])
        f,pa=welch(a,fs=1.0,window=window,nperseg=nperseg,noverlap=0,nfft=nperseg,detrend=False,scaling="density")
        _,pb=welch(b,fs=1.0,window=window,nperseg=nperseg,noverlap=0,nfft=nperseg,detrend=False,scaling="density")
        _,pc=csd(a,b,fs=1.0,window=window,nperseg=nperseg,noverlap=0,nfft=nperseg,detrend=False,scaling="density")
        pxx.append(pa); pyy.append(pb); pxy.append(pc)
    ax=np.mean(pxx,axis=0); ay=np.mean(pyy,axis=0); cross=np.mean(pxy,axis=0)
    coh=np.divide(np.abs(cross)**2,ax*ay,out=np.full_like(ax,np.nan),where=(ax*ay)>0)
    coherence=np.clip(coh,0,1); periods=np.divide(1.0,f,out=np.full_like(f,np.inf),where=f>0)
    bands={"2_to_7":(periods>=2)&(periods<7),"7_to_14":(periods>=7)&(periods<14),"14_plus":(periods>=14)&(periods<=nperseg)}
    summary={name:{"n_bins":int(mask.sum()),"mean_coherence":float(np.nanmean(coherence[mask])) if mask.any() else None,"mean_csd_real":float(np.nanmean(cross.real[mask])) if mask.any() else None,"mean_csd_imag":float(np.nanmean(cross.imag[mask])) if mask.any() else None} for name,mask in bands.items()}
    return {"status":"OK","n_windows":len(starts),"frequency":f,"delta_f":float(f[1]-f[0]),"coherence":coherence,"csd_real":cross.real,"csd_imag":cross.imag,"band_summary":summary,"overlap_fraction":overlap,"overlap_independent":False}
