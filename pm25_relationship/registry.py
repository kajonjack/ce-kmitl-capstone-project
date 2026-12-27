from __future__ import annotations

import re
import pandas as pd

IDENTIFIERS = {"station_id", "site_id", "date", "segment_id", "station_name"}
LABELS = {f"target_pm25_t{h}" for h in range(1, 8)}
MASKS = {f"target_pm25_t{h}_available" for h in range(1, 8)}
FOURIER = [f"fourier_{kind}_{part}_{k}" for kind, orders in (("annual", (2, 3, 4)), ("weekly", (2, 3))) for k in orders for part in ("sin", "cos")]
SPECTRAL_SOURCES = ("pm25", "wind_speed_avg", "rainfall", "hotspot_count_20km", "co_mean_kgkg", "aod550_mean")
SPECTRAL_METRICS = ("dominant_period", "total_power", "high_freq_power_ratio", "mid_freq_power_ratio", "low_freq_power_ratio", "spectral_entropy")
SPECTRAL = [f"{source}_fft_{window}d_{metric}" for source in SPECTRAL_SOURCES for window in (28, 56) for metric in SPECTRAL_METRICS]
BASE_FEATURES={"pm25","lat","long","temperature_avg","temperature_min","temperature_max","humidity_avg","humidity_min","humidity_max","pressure_avg","pressure_min","pressure_max","wind_speed_avg","wind_speed_max","rainfall","sunshine_duration","wind_direction_10m_dominant","hotspot_count_2km","hotspot_count_20km","co_mean_kgkg","co_9h_max_kgkg","aod550_mean"}

SOURCE_GROUPS = {
    "G01": ("pm25",), "G02": ("year", "year_index", "month", "day", "day_of_week", "day_of_year", "week_of_year", "quarter", "dow_", "month_", "doy_", "fourier_"),
    "G03": ("lat", "long"), "G04": ("temperature",), "G05": ("humidity",), "G06": ("pressure",),
    "G07": ("wind_",), "G08": ("rainfall", "rain_", "log1p_rainfall"), "G09": ("sunshine",),
    "G10": ("hotspot_count_2km", "hotspot_present_2km", "log1p_hotspot_count_2km"),
    "G11": ("hotspot_count_20km", "hotspot_present_20km", "log1p_hotspot_count_20km"),
    "G12": ("co_mean_kgkg", "co_9h_max_kgkg"), "G13": ("aod550_mean",),
}

def family_for(name: str) -> str:
    if name in FOURIER: return "Fourier"
    if name in SPECTRAL: return "Spectral"
    if name in BASE_FEATURES: return "Daily base"
    if name.startswith(("dow_", "month_", "doy_")) or name in {"year", "year_index", "month", "day", "day_of_week", "day_of_year", "week_of_year", "quarter", "wind_direction_10m_dominant_sin", "wind_direction_10m_dominant_cos"}: return "Calendar/cyclic"
    if name.endswith("_range"): return "Ranges"
    if name.startswith("pm25") or name == "pm25_diff_3d": return "PM2.5 history"
    if name.startswith(("temperature", "humidity", "pressure", "wind_")) or name in {"lat", "long"}: return "Weather history"
    if name.startswith(("rainfall", "rain_", "log1p_rainfall")): return "Rainfall"
    if name.startswith("hotspot_") or name.startswith("log1p_hotspot_"): return "Hotspot"
    if name.startswith(("co_", "aod550_")): return "CAMS"
    return "Daily base"

def source_group(name: str) -> str:
    if "_fft_" in name:
        source = name.split("_fft_", 1)[0]
        return {"pm25":"G01", "wind_speed_avg":"G07", "rainfall":"G08", "hotspot_count_20km":"G11", "co_mean_kgkg":"G12", "aod550_mean":"G13"}.get(source, "UNMAPPED")
    matches = []
    for group, prefixes in SOURCE_GROUPS.items():
        if any(name == p or name.startswith(p) for p in prefixes): matches.append(group)
    return matches[0] if len(matches) == 1 else ("AMBIGUOUS" if matches else "UNMAPPED")

def representation(name: str) -> str:
    tags = []
    if name.endswith("_missing"): tags.append("missing_flag")
    if "_lag_" in name: tags.append("lag")
    if "_roll_" in name: tags.append("rolling")
    if "_diff_" in name: tags.append("difference")
    if name.endswith("_range"): tags.append("range")
    if "_fft_" in name: tags.append("spectral")
    if name.startswith("fourier_"): tags.append("higher_fourier")
    if name.startswith("log1p_"): tags.append("log1p")
    if name.startswith(("dow_", "month_", "doy_", "wind_direction_")) and name.endswith(("_sin", "_cos")): tags.append("cyclic")
    if not tags: tags.append("raw")
    return ";".join(tags)

def source_variable(name: str) -> str:
    if "_fft_" in name: return name.split("_fft_",1)[0]
    if name.startswith("fourier_annual_"): return "day_of_year"
    if name.startswith("fourier_weekly_"): return "day_of_week"
    if name.startswith(("rain_event","rain_days_")): return "rainfall"
    if name.startswith("hotspot_present_2km"): return "hotspot_count_2km"
    if name.startswith("hotspot_present_20km"): return "hotspot_count_20km"
    if name.startswith("log1p_"): name=name[len("log1p_"):]
    name=re.sub(r"_lag_\d+$","",name)
    name=re.sub(r"_roll_(?:mean|sum|std|min|max)_\d+d$","",name)
    name=re.sub(r"_diff_\d+d?$","",name)
    name=re.sub(r"_(?:missing_original|imputed|missing)$","",name)
    name=re.sub(r"_(?:present|event)(?:_days_\d+d)?$","",name)
    name=re.sub(r"_days_\d+d$","",name)
    name=re.sub(r"_(?:sin|cos)$","",name)
    return name

def lineage_parents(name: str) -> str:
    parent=source_variable(name)
    if "_fft_" in name: return parent
    if name.startswith("fourier_"): return "day_of_year" if "annual" in name else "day_of_week"
    if name.endswith("_range"):
        stem=name[:-6]; return f"{stem}_min;{stem}_max"
    if name.startswith("log1p_") or name.endswith(("_missing","_present_2km","_present_20km","_event")) or "_lag_" in name or "_roll_" in name or "_diff_" in name: return parent
    return name

def time_offset(name: str) -> int:
    lag=re.search(r"_lag_(\d+)$",name)
    diff=re.search(r"_diff_(\d+)d?$",name)
    return -int((lag or diff).group(1)) if lag or diff else 0

def value_type(name: str) -> str:
    if name.endswith(("_missing","_present_2km","_present_20km","_event")) or name.endswith(("_valid","_constant")): return "binary"
    if "count" in name or name in {"year","year_index","month","day","day_of_week","day_of_year","week_of_year","quarter"}: return "discrete_numeric"
    return "continuous"

def circular_pair(name: str):
    annual=re.match(r"^(fourier_(?:annual|weekly))_sin_(\d+)$",name)
    if annual: return f"{annual.group(1)}_cos_{annual.group(2)}"
    annual=re.match(r"^(fourier_(?:annual|weekly))_cos_(\d+)$",name)
    if annual: return f"{annual.group(1)}_sin_{annual.group(2)}"
    if name.endswith("_sin"): return name[:-3]+"cos"
    if name.endswith("_cos"): return name[:-3]+"sin"
    return None

def build_registry(features: list[str]) -> pd.DataFrame:
    duplicates = pd.Index(features)[pd.Index(features).duplicated()].unique().tolist()
    if duplicates: raise ValueError(f"Duplicate manifest feature names: {duplicates}")
    bad = [n for n in features if n in IDENTIFIERS | LABELS | MASKS or n.endswith("_available") or n.endswith("_missing_original") or n.endswith("_imputed")]
    if bad: raise ValueError(f"Non-input columns in manifest.features: {bad}")
    rows=[]
    for n in features:
        group=family_for(n)
        window=re.search(r"_(\d+)d(?:_|$)",n)
        rows.append({"name":n,"manifest_group":group,"family":group,"representation":representation(n),"source":source_variable(n),"source_group":source_group(n),"parents":lineage_parents(n),"time_offset_days":time_offset(n),"window_days":int(window.group(1)) if window else None,"includes_t":"_lag_" not in n,"unit":"degree" if n in {"lat","long"} else None,"type":value_type(n),"circular_pair":circular_pair(n),"available_at":"end_of_day_t","source_delay":"UNKNOWN","role":"input"})
    result=pd.DataFrame(rows)
    if result.source_group.isin(["UNMAPPED","AMBIGUOUS"]).any():
        names=result.loc[result.source_group.isin(["UNMAPPED","AMBIGUOUS"]),"name"].tolist()
        raise ValueError(f"Feature source family mapping unresolved: {names}")
    return result

EXPECTED_FAMILY_COUNTS={"Daily base":22,"Calendar/cyclic":16,"Ranges":3,"PM2.5 history":14,"Weather history":24,"Rainfall":9,"Hotspot":18,"CAMS":19,"Fourier":10,"Spectral":72}
EXPECTED_SOURCE_COUNTS={"G01":27,"G02":24,"G03":2,"G04":10,"G05":10,"G06":10,"G07":23,"G08":22,"G09":1,"G10":10,"G11":22,"G12":27,"G13":19}

def validate_registry_counts(registry: pd.DataFrame) -> dict:
    """Check the documented 10 manifest families and 13 physical source groups."""
    family=registry.family.value_counts().to_dict()
    source=registry.source_group.value_counts().to_dict()
    family_diff={k:{"expected":v,"observed":family.get(k,0)} for k,v in EXPECTED_FAMILY_COUNTS.items() if family.get(k,0)!=v}
    source_diff={k:{"expected":v,"observed":source.get(k,0)} for k,v in EXPECTED_SOURCE_COUNTS.items() if source.get(k,0)!=v}
    if len(registry)!=207 or family_diff or source_diff:
        raise ValueError(f"Registry count mismatch: rows={len(registry)}/207, family={family_diff}, source={source_diff}")
    if registry.name.nunique()!=207: raise ValueError("Feature registry names are not unique")
    if set(registry.source_group.unique())!=set(EXPECTED_SOURCE_COUNTS): raise ValueError("Source groups do not cover G01–G13 exactly")
    return {"feature_count":len(registry),"family_counts":family,"source_counts":source}

def validate_v2_features(features: list[str]) -> None:
    if len(features) != 207: raise ValueError(f"Expected 207 manifest input features; got {len(features)}")
    missing=[n for n in FOURIER+SPECTRAL if n not in features]
    if missing: raise ValueError(f"Manifest is missing expected Fourier/spectral features: {missing}")
