from __future__ import annotations
import json
from pathlib import Path

def compare_contract(contract_path: str, manifest: dict, registry) -> dict:
    """Compare an optional expectation contract; manifest remains the input whitelist."""
    contract=json.loads(Path(contract_path).read_text(encoding="utf-8"))
    expected=contract.get("features",[])
    if isinstance(expected,dict): expected=[{"name":k,**(v if isinstance(v,dict) else {})} for k,v in expected.items()]
    if expected and isinstance(expected[0],str): expected=[{"name":n} for n in expected]
    expected_by_name={row["name"]:row for row in expected if isinstance(row,dict) and row.get("name")}
    observed_by_name={row.name:row._asdict() for row in registry.itertuples(index=False)}
    missing=sorted(set(expected_by_name)-set(observed_by_name)); unexpected=sorted(set(observed_by_name)-set(expected_by_name)) if expected_by_name else []
    mismatches=[]
    for name,want in expected_by_name.items():
        got=observed_by_name.get(name)
        if got is None: continue
        for field in ("manifest_group","family","source","role"):
            if want.get(field) is not None and str(want[field])!=str(got.get(field)):
                mismatches.append({"name":name,"field":field,"expected":want[field],"observed":got.get(field)})
    return {"contract_path":str(contract_path),"contract_version":contract.get("version"),"expected_features":len(expected_by_name),"manifest_features":len(manifest.get("features",[])),"missing_from_manifest":missing,"unexpected_vs_contract":unexpected,"metadata_mismatches":mismatches,"status":"MATCH" if not missing and not unexpected and not mismatches else "MISMATCH","input_whitelist":"manifest.features"}
