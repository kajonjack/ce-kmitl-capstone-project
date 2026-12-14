# Air4Thai feature relationship analysis (Phases 1–3)

This pipeline implements exploratory data analysis, seven-horizon feature–target relationships, and redundancy screening. It uses the generated dataset manifest as the feature whitelist and excludes 2025 from analytical calculations. For 2025 it records schema presence only; it does not evaluate labels.

Build the station-day dataset first using the repository pipeline. That creates `data/dataset/all_stations_daily.csv` and its `.manifest.json`. The CLI also accepts local Parquet and a GCS URI with an explicit manifest path.

```powershell
python -m pip install -r feature_relationships/requirements.txt
python -m feature_relationships.src.cli --input data/dataset/all_stations_daily.csv --output feature_relationships/outputs
```

The default `quick` profile runs all three phases, using full data for EDA, pairwise pooled Pearson/Spearman, and deterministic MI subsampling (up to 5,000 paired rows). It leaves station-wise and residual relationships uncomputed. Use `--profile standard` to include those Phase 2 scopes.

Run selected phases or change minimum paired sample counts:

```powershell
python -m feature_relationships.src.cli --phases 1,2 --min-correlation-samples 100 --min-mi-samples 300 --seed 42
python -m feature_relationships.src.cli --input gs://bucket/path/all_stations_daily.csv --manifest path/to/all_stations_daily.manifest.json
```

Outputs are grouped under `outputs/eda`, `outputs/statistical`, and `outputs/redundancy`. The pipeline also exports feature and point-in-time availability registries, lineage, temporal split summary, run metadata, and a structural-only 2025 check.

## Scope and interpretation

- EDA covers 2017–2024; feature relationships and redundancy use 2017–2023.
- Pairwise-valid samples are used; the pipeline does not filter to rows complete across all features.
- Correlation describes association, not causation or model utility. MI is unsigned. Redundancy thresholds flag candidates and never drop features automatically.
- First-to-last station coverage is a proxy because station-operation metadata is unavailable.
- `station_id` and `segment_id` define the temporal series. The dataset generator forms labels by exact daily shifts within segments.
- CAMS and reanalysis publication latency is unknown. These are retrospective candidates until operational availability is verified.
- Residual correlations are exploratory in-sample nuisance residuals, not out-of-fold estimates.
