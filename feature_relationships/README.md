# Air4Thai feature relationship analysis (Phases 1–3)

## PM2.5 multi-domain relationship analysis

The separate `pm25_relationship` package provides a read-only source inspector,
strict feature registry, 2025 holdout masking, target-date-aware rolling folds,
pairwise association utilities, spectral reference calculations and spatial
geometry helpers. It does not write to GCS. Real-data analysis is gated on an
available local dataset/manifest or a verified F9 publication marker.

```powershell
python -m pm25_relationship inspect --config configs/pm25_relationship.yaml
python -m pm25_relationship inspect --config configs/pm25_relationship.yaml --verify-checksum
python -m pm25_relationship run --config configs/pm25_relationship.yaml --profile quick
python -m pm25_relationship report --run-dir artifacts/pm25_relationship/<run_id>
```

The published F9 files live under `air4thai-v1/` with the suffix `_v2`.
The existing `_SUCCESS_v2` records the CSV generation and both SHA-256
fingerprints. It omits the manifest generation, so the config pins the
reviewed manifest generation. Changing it requires checking the new
manifest against the publication evidence. A conflicting marker always blocks.
Plain `inspect` checks metadata and the manifest. With `--verify-checksum`
it also streams the CSV without parsing rows and rechecks all three generations.
The analysis command always checks the CSV before parsing it.

### Compute settings and local cache

From the repository root, use the project environment. These commands run
the small validation profile and then a separate standard run.

```powershell
.\.venv\Scripts\python.exe -m pm25_relationship run --config configs/pm25_relationship.yaml --profile quick
.\.venv\Scripts\python.exe -m pm25_relationship run --config configs/pm25_relationship.yaml --profile standard --device auto --workers 6
```

The default `auto` probes CuPy and LightGBM independently. CuPy uses CUDA
for Pearson matrices, spatial lags and paired block bootstrap. A CUDA-capable
LightGBM build can train trees on CUDA. The Windows build tested here trains
one model at a time on CPU with up to six threads. Each run records the actual
backends and fallback reasons in `compute.json`. Use `--device cpu` to disable
CUDA or `--device cuda` to require at least one CUDA backend. The optional
NVIDIA dependencies for this environment are in `requirements-cuda.txt`.

The first run checks the F9 CSV and writes a masked Parquet cache under
`artifacts/pm25_relationship/.cache/`. Later runs still verify the GCS marker,
manifest, current generations and local checksum. Cache hits avoid downloading
the CSV again. The cache excludes origins from 2025 onward and masks targets
that cross the cutoff. `inspect --verify-checksum` always streams the source.
Model checkpoints are separate. Resume an interrupted run by appending
`--resume --run-dir artifacts/pm25_relationship/<run_id>` to the same command.

For a local, read-only schema inspection, pass `--data` and `--manifest`.
`--synthetic` writes only a `SMOKE_ONLY` run marker; it never emits results that
could be mistaken for real observations. Run outputs are isolated under
`artifacts/pm25_relationship/<run_id>/`.

## Create the copy-on-write Fourier dataset (Phase F9)

`feature_relationships.src.fourier` reads the source CSV and manifest without
writing to them, validates the expected v1 schema, and appends ten higher-order
calendar harmonics and 72 causal rolling spectral features. The source and
destination URIs can be local paths or `gs://` URIs.

```powershell
python -m feature_relationships.src.fourier --mode dry-run
python -m feature_relationships.src.fourier --mode generate-only --output-dir feature_relationships/outputs/air4thai-v2-fourier
python -m feature_relationships.src.fourier --mode validate-only --input-extended feature_relationships/outputs/air4thai-v2-fourier/dataset/all_stations_daily.csv
```

`--mode publish` is the explicit GCS write path. It uses create-only generation
preconditions, verifies the uploaded CSV and manifest, and writes `_SUCCESS`
last. Existing destination objects are treated as conflicts unless the dataset
matches the same source fingerprint and configuration exactly. The versioned
destination is `air4thai-v1/dataset/all_stations_daily_v2.csv`; because this is
inside the source prefix, publishing there also requires
`--allow-source-prefix-write`. All related artifacts use `_v2` names so the
source CSV and manifest are not overwritten. For a local source, supply
`--source` and `--source-manifest`; for another destination use `--destination`.

Local generated artifacts use the same `dataset/`, `features/`, and
`validation/` layout as the GCS destination. Generation does not tune feature
choices on 2025 data; the harmonic orders, windows, bands, and metrics are fixed
in code and hashed into the new manifest.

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
