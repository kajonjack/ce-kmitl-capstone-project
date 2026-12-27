from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import hashlib
import json


@dataclass(frozen=True)
class AnalysisConfig:
    data: str = "gs://ce-kmitl-capstone-project-data-bucket/air4thai-v2-fourier/dataset/all_stations_daily.csv"
    manifest: str = "gs://ce-kmitl-capstone-project-data-bucket/air4thai-v2-fourier/dataset/manifest.json"
    success_marker: str = "gs://ce-kmitl-capstone-project-data-bucket/air4thai-v2-fourier/_SUCCESS"
    manifest_generation: str | None = None
    output_dir: str = "artifacts/pm25_relationship"
    seed: int = 42
    profile: str = "standard"
    workers: int = 6
    device: str = "auto"
    budget_minutes: int = 0
    correlation_min_pairs: int = 100
    mutual_information_min_pairs: int = 300
    mi_neighbors: int = 5
    mi_max_samples: int = 10000
    bootstrap_replicates: int = 500
    bootstrap_block_days: int = 28

    @classmethod
    def from_file(cls, path: str | Path | None) -> "AnalysisConfig":
        if path is None:
            return cls()
        content=Path(path).read_text(encoding="utf-8")
        try:
            import yaml
            values=yaml.safe_load(content) or {}
        except ModuleNotFoundError:
            # The bundled config intentionally uses simple scalar YAML only.
            values={}
            for line in content.splitlines():
                line=line.strip()
                if not line or line.startswith("#"): continue
                key,sep,value=line.partition(":")
                if not sep: raise ValueError(f"Unsupported config line: {line}")
                value=value.strip().strip("\"'")
                if value.isdigit(): value=int(value)
                values[key.strip()]=value
        return cls(**values)

    def fingerprint(self) -> str:
        payload = json.dumps(asdict(self), sort_keys=True).encode()
        return hashlib.sha256(payload).hexdigest()
