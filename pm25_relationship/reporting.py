from __future__ import annotations
import json
from pathlib import Path
import pandas as pd
from datetime import datetime, timezone
import hashlib, importlib.metadata, subprocess

def write_run_files(run_dir: Path, status: str, reason: str, metadata: dict, config: dict):
    run_dir.mkdir(parents=True,exist_ok=True)
    (run_dir/"resolved_config.yaml").write_text("\n".join(f"{k}: {json.dumps(v,ensure_ascii=False)}" for k,v in config.items())+"\n",encoding="utf-8")
    validation_path=run_dir/"validation.json"
    if not validation_path.exists(): validation_path.write_text(json.dumps({"status":status,"reason":reason,"checks":{}},ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    (run_dir/"audit").mkdir(exist_ok=True)
    (run_dir/"reports").mkdir(exist_ok=True)
    summary_path=run_dir/"reports"/"horizon_summary.csv"
    if not summary_path.exists():
        summary=pd.DataFrame([{"horizon":h,"status":status,"n_folds":0,"n_stations":None,"n_keys":None,"coverage":None,"mae_persistence":None,"mae_A00":None,"mae_A01":None,"mae_A04":None,"mae_A05":None,"gain_A00_A05":None,"ci_low":None,"ci_high":None,"gain_A01_A05":None,"gain_H00_H01":None,"gain_M00_M01":None} for h in range(1,8)])
        summary.to_csv(summary_path,index=False)
    contrast_path=run_dir/"reports"/"paired_contrasts.csv"
    if not contrast_path.exists(): pd.DataFrame(columns=["horizon","contrast","reference","candidate","gain","ci_low","ci_high","n_keys","coverage","status"]).to_csv(contrast_path,index=False)
    has_predictions=(run_dir/"predictive"/"oof_predictions.parquet").is_file()
    report=(f"# รายงาน Feature Relationship Analysis\n\nสถานะ: **{status}**\n\n{reason}\n\n"+
            ("ตรวจตารางประเมินใน `predictive/` และ `horizon_summary.csv`\n" if has_predictions else "ยังไม่มีผลประเมินโมเดลจริงใน run นี้\n"))
    (run_dir/"reports"/"report_th.md").write_text(report,encoding="utf-8")
    (run_dir/"reports"/"report_th.html").write_text("<!doctype html><html lang='th'><meta charset='utf-8'><title>PM2.5 Feature Relationship</title><body><pre>"+report.replace("&","&amp;").replace("<","&lt;").replace(">","&gt;")+"</pre></body></html>\n",encoding="utf-8")
    (run_dir/"reports"/"slide_summary.md").write_text(f"# Slide summary\n\n- Status: {status}\n- {reason}\n- Horizon results: `horizon_summary.csv`\n",encoding="utf-8")
    versions={}
    for package in ("numpy","pandas","scipy","scikit-learn","lightgbm","statsmodels","pyarrow","google-cloud-storage"):
        try: versions[package]=importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError: versions[package]=None
    try: commit=subprocess.run(["git","rev-parse","HEAD"],capture_output=True,text=True,check=True).stdout.strip()
    except Exception: commit=None
    checksums={}
    for path in sorted(p for p in run_dir.rglob("*") if p.is_file() and p.name!="run_manifest.json"):
        checksums[str(path.relative_to(run_dir))]=hashlib.sha256(path.read_bytes()).hexdigest()
    manifest={"run_id":run_dir.name,"status":status,"reason":reason,"data_mode":"real","source":metadata,"source_fingerprint":metadata.get("sha256"),"config_sha256":hashlib.sha256(json.dumps(config,sort_keys=True,default=str).encode()).hexdigest(),"commit":commit,"package_versions":versions,"created_at_utc":datetime.now(timezone.utc).isoformat(),"phases":{"inspection":metadata.get("status"),"analysis":"BLOCKED" if status.startswith("BLOCKED") else "PARTIAL"},"paths":sorted(checksums),"checksums_sha256":checksums}
    (run_dir/"run_manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2,default=str)+"\n",encoding="utf-8")
    return manifest
