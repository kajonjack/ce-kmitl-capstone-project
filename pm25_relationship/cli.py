from __future__ import annotations
import argparse, json
from datetime import datetime, timezone
from pathlib import Path

from .config import AnalysisConfig
from .loader import load_analysis_view, source_metadata
from .registry import build_registry, validate_v2_features, validate_registry_counts
from .reporting import write_run_files

def parser():
    p=argparse.ArgumentParser(prog="python -m pm25_relationship",description="Leakage-aware PM2.5 feature relationship analysis")
    sub=p.add_subparsers(dest="command",required=True)
    for cmd in ("inspect","run"):
        q=sub.add_parser(cmd); q.add_argument("--config"); q.add_argument("--contract"); q.add_argument("--data"); q.add_argument("--manifest"); q.add_argument("--output-dir"); q.add_argument("--run-dir"); q.add_argument("--profile",choices=("quick","standard","full"),default=None); q.add_argument("--synthetic",action="store_true"); q.add_argument("--phases",nargs="*"); q.add_argument("--folds",nargs="*"); q.add_argument("--horizons",nargs="*",type=int); q.add_argument("--seed",type=int); q.add_argument("--workers",type=int); q.add_argument("--budget-minutes",type=int); q.add_argument("--resume",action="store_true")
        if cmd == "inspect":
            q.add_argument("--verify-checksum", action="store_true", help="Stream the CSV to verify SHA-256 without parsing rows")
        else:
            q.add_argument("--device",choices=("auto","cpu","cuda"),help="Choose compute backend. CUDA arrays and LightGBM are probed separately.")
    q=sub.add_parser("report"); q.add_argument("--run-dir",required=True)
    return p

def main(argv=None):
    args=parser().parse_args(argv)
    try:
        from dotenv import load_dotenv
        load_dotenv(Path(__file__).resolve().parents[1]/".env")
    except ImportError:
        pass
    if args.command=="report":
        path=Path(args.run_dir)/"run_manifest.json"
        print(path.read_text(encoding="utf-8") if path.exists() else f"Missing run manifest: {path}")
        return 0 if path.exists() else 2
    default_config=Path(__file__).resolve().parents[1]/"configs"/"pm25_relationship.yaml"
    cfg=AnalysisConfig.from_file(args.config or (default_config if default_config.is_file() else None))
    data=args.data or cfg.data; manifest=args.manifest or cfg.manifest; output=args.output_dir or cfg.output_dir; profile=args.profile or cfg.profile; seed=args.seed if args.seed is not None else cfg.seed
    resolved={"data":data,"manifest":manifest,"output_dir":output,"profile":profile,"seed":seed,"phases":args.phases or [],"folds":args.folds or [],"horizons":args.horizons or list(range(1,8)),"synthetic":args.synthetic}
    stamp=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    workers=cfg.workers if args.workers is None else args.workers
    import os
    device=getattr(args,"device",None) or os.getenv("PM25_RELATIONSHIP_DEVICE") or cfg.device
    resolved.update(workers=workers,device=device)
    if args.synthetic:
        run=Path(output)/f"synthetic_{stamp}"; run.mkdir(parents=True,exist_ok=True)
        (run/"validation.json").write_text(json.dumps({"status":"SMOKE_ONLY","reason":"Synthetic fixture requested; no real-data conclusions are produced."},indent=2),encoding="utf-8")
        (run/"run_manifest.json").write_text(json.dumps({"run_id":run.name,"status":"SMOKE_ONLY","data_mode":"synthetic","profile":profile,"seed":seed,"real_data_claims":False},indent=2),encoding="utf-8")
        print(f"SMOKE_ONLY: synthetic run metadata written to {run}")
        return 0
    if args.run_dir:
        run=Path(args.run_dir)
    elif args.resume:
        base=Path(output)
        if (base/"resolved_config.yaml").is_file(): run=base
        else:
            import yaml
            candidates=sorted(path.parent for path in base.glob("*/resolved_config.yaml")
                              if yaml.safe_load(path.read_text(encoding="utf-8")).get("profile")==profile)
            if not candidates: raise FileNotFoundError(f"No resumable run under {base}; pass --run-dir")
            run=candidates[-1]
    else:
        run=Path(output)/stamp
    resolved["run_dir"]=str(run)
    if profile=="quick":
        resolved["folds"]=args.folds or ["F1"]
        resolved["horizons"]=args.horizons or [1,7]
    resolved.update(success_marker=cfg.success_marker, manifest_generation=cfg.manifest_generation)
    if args.command=="inspect":
        meta=source_metadata(data,manifest,cfg.success_marker,cfg.manifest_generation,
                             verify_checksum=args.verify_checksum)
        print(json.dumps(meta,ensure_ascii=False,indent=2,default=str))
        return 0 if meta["status"] in {"VERIFIED_SOURCE","VERIFIED_METADATA_ONLY","VERIFIED_LOCAL_SOURCE","LOCAL_SOURCE_UNVERIFIED"} else 2
    print(f"Loading and verifying F9 for {profile}, run_dir={run}",flush=True)
    loaded=load_analysis_view(data,manifest,cfg.success_marker,cfg.manifest_generation,
                              cache_dir=Path(output)/".cache")
    meta=loaded.metadata
    status=loaded.status
    reason=loaded.reason
    if loaded.manifest is not None:
        features=loaded.manifest.get("features",[])
        try:
            validate_v2_features(features)
            registry=build_registry(features)
            registry_counts=validate_registry_counts(registry)
            run.mkdir(parents=True,exist_ok=True); registry.to_parquet(run/"feature_registry.parquet",index=False)
            (run/"audit").mkdir(exist_ok=True)
            (run/"audit"/"registry_counts.json").write_text(json.dumps(registry_counts,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
            if args.contract:
                from .contract import compare_contract
                contract_result=compare_contract(args.contract,loaded.manifest,registry)
                (run/"audit"/"contract_diff.json").write_text(json.dumps(contract_result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
            if loaded.status=="LOCAL_SOURCE_UNVERIFIED":
                status="BLOCKED_UNVERIFIED_SOURCE"
                reason="Local data exists but no matching F9 publication marker/fingerprint evidence was supplied; schema registry was produced only."
            elif loaded.status in {"VERIFIED_SOURCE","VERIFIED_LOCAL_SOURCE"}:
                from .runner import run_profile
                # Write a resume anchor before costly analysis begins.
                write_run_files(run,"PARTIAL","Analysis in progress",meta,resolved)
                phases=run_profile(loaded.frame,loaded.manifest,features,run,profile,seed,args.resume,loaded.fingerprint or "UNKNOWN",args.phases,args.folds,args.horizons,args.budget_minutes or cfg.budget_minutes,workers=workers,device=device)
                (run/"phase_status.json").write_text(json.dumps({"profile":profile,"source_fingerprint":loaded.fingerprint,"phases":phases},ensure_ascii=False,indent=2,default=str)+"\n",encoding="utf-8")
                status="PARTIAL"
                reason=f"Verified-source {profile} profile completed available phases; inspect phase_status.json for phase outputs and gaps."
                if profile=="quick" and not args.phases and not phases["predictive"]["budget_exhausted"]:
                    status="SMOKE_ONLY"
                    reason="ทดสอบ pipeline บนข้อมูลจริงบางสถานีตาม quick_sample.json ผลยังไม่ครอบคลุม standard"
        except Exception as exc:
            import traceback
            traceback.print_exc()
            status="FAILED"; reason=str(exc)
    write_run_files(run,status,reason,meta,resolved)
    print(f"{status}: {reason}\nrun_dir: {run}")
    return 2 if status.startswith(("BLOCKED","FAILED")) else 0
