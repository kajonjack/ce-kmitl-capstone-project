from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json


MODELS = ("xgboost", "lightgbm", "lstm", "gru", "tft")
REPRESENTATIVES = ("xgboost", "gru", "tft")
ALIASES = {
    "F01": "A01", "F04": "A04", "F07": "A05",
    "S01": "A01", "S03": "A04", "S05": "A05",
    "N01": "A01", "N03": "A04", "N05": "A05",
    "D01": "A01", "D04": "A04", "D07": "A05",
}


@dataclass(frozen=True)
class Experiment:
    id: str
    stage: str
    model: str
    feature_set: str = "FS1"
    strategy: str = "direct"
    neighbor_policy: str = "none"
    dataset_scope: str = "global"
    reuse_of: str | None = None

    @property
    def canonical_id(self) -> str:
        return self.reuse_of or self.id


def build_registry() -> list[Experiment]:
    rows: list[Experiment] = []
    # 1.1 Architecture
    for i, model in enumerate(MODELS, 1):
        rows.append(Experiment(f"A{i:02d}", "1.1", model))
    # 1.2 Feature representation
    for model, ids in (("xgboost", ("F01", "F02", "F03")),
                       ("gru", ("F04", "F05", "F06")),
                       ("tft", ("F07", "F08", "F09"))):
        for fid, fs in zip(ids, ("FS1", "FS2", "FS3")):
            rows.append(Experiment(fid, "1.2", model, feature_set=fs,
                                   reuse_of=ALIASES.get(fid)))
    # 1.3 Forecast strategy
    for model, ids in zip(REPRESENTATIVES, (("S01", "S02"), ("S03", "S04"), ("S05", "S06"))):
        for eid, strategy in zip(ids, ("direct", "joint")):
            rows.append(Experiment(eid, "1.3", model, strategy=strategy,
                                   reuse_of=ALIASES.get(eid)))
    # 1.4 Neighbor data
    for model, ids in zip(REPRESENTATIVES, (("N01", "N02"), ("N03", "N04"), ("N05", "N06"))):
        for eid, policy in zip(ids, ("none", "approved_neighbor_policy")):
            rows.append(Experiment(eid, "1.4", model, neighbor_policy=policy,
                                   reuse_of=ALIASES.get(eid)))
    # 1.5 Dataset scope
    for model, ids in zip(REPRESENTATIVES, (("D01", "D02", "D03"), ("D04", "D05", "D06"), ("D07", "D08", "D09"))):
        for eid, scope in zip(ids, ("global", "regional", "station_local")):
            rows.append(Experiment(eid, "1.5", model, dataset_scope=scope,
                                   reuse_of=ALIASES.get(eid)))
    return rows


def validate_registry(rows: list[Experiment] | None = None) -> dict:
    rows = rows or build_registry()
    ids = [row.id for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate logical experiment IDs")
    by_id = {row.id: row for row in rows}
    if len(rows) != 35 or len({r.canonical_id for r in rows}) != 23:
        raise ValueError("Registry must contain 35 logical IDs and 23 canonical settings")
    aliases = [r for r in rows if r.reuse_of]
    if len(aliases) != 12:
        raise ValueError("Registry must contain 12 reuse aliases")
    for row in aliases:
        source = by_id.get(row.reuse_of or "")
        if source is None or source.reuse_of:
            raise ValueError(f"Invalid alias source for {row.id}: {row.reuse_of}")
        # Alias entries intentionally restate the exact C0 effective settings.
        if (row.model, row.feature_set, row.strategy, row.neighbor_policy, row.dataset_scope) != (
            source.model, source.feature_set, source.strategy, source.neighbor_policy, source.dataset_scope
        ):
            raise ValueError(f"Alias effective configuration differs from {source.id}: {row.id}")
    return {"logical_settings": len(rows), "canonical_settings": len({r.canonical_id for r in rows}),
            "reuse_aliases": len(aliases), "folds": ["F1", "F2", "F3", "F4"]}


def effective_fingerprint(experiment: Experiment, *, fold: str, config: dict) -> str:
    payload = {"experiment": asdict(experiment), "fold": fold, "config": config}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
