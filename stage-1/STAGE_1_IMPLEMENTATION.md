# Stage 1 — Controlled Experiments (Reuse Only)
Implementation specification | Daily PM2.5 forecasting | Status: Training runner implemented; TFT smoke run and full research run remain pending

## 1. Objective and scope

สร้าง experiment pipeline สำหรับพยากรณ์ PM2.5 รายวันล่วงหน้า 1–7 วัน โดยศึกษาผลของ 5 ปัจจัยแบบ One Factor at a Time (OFAT):
1. Architecture
2. Feature Representation
3. Forecasting Strategy
4. Neighbor Data
5. Dataset Scope

**Reuse Only:** คงทุก Research Question, model, feature set, horizon, fold และ setting ตามแผนเดิม ไม่ตัด experimental conditions แต่ deduplicate การฝึก configuration ที่เหมือนกันจริง

Stage 1 มี 35 logical settings, 23 unique settings, 12 reuse aliases และ 4 temporal folds. ผลใช้ศึกษาปัจจัยภายใต้ C0 ไม่ใช่ตัดสิน architecture ที่ดีที่สุดหลัง tuning. ไม่ทำ Optuna, final retraining หรือ held-out test 2025 ใน Stage 1

### 1.1 Instructions to implementer

- อ่าน AGENTS.md, README, dependency specifications, dataset manifests และ existing training/evaluation implementation ใน repo ก่อนแก้ไข
- สำรวจ/ใช้ data loaders, feature builders, model adapters, split logic, metrics, runners, artifact storage ที่มีอยู่ก่อนสร้างใหม่
- รักษา compatibility กับ existing workflow; ห้าม overwrite original dataset, เปลี่ยน feature semantics หรือทำลายผลการทดลองเดิม
- ใช้ configuration-driven registry แทนการ hardcode training scripts แยก 35 ครั้ง
- ตรวจ library capabilities จาก dependencies ที่ติดตั้งจริง โดยเฉพาะ MAE objective และ genuine joint multi-output
- รายงาน integration plan และ blockers ก่อน full run
- ชื่อไฟล์และ CLI ในเอกสารนี้เป็น proposed interfaces ให้ปรับตาม conventions ของ repo โดยรักษา experiment contract

## 2. Reference Configuration (C0)

| Factor | Reference |
|---|---|
| Feature set | FS1 — Daily Base + Calendar, 38 columns |
| Input lookback | 28 days, รวม forecast origin t |
| Forecast horizon | 1, 2, 3, 4, 5, 6, 7 days |
| Forecast strategy | Direct — 7 independent horizon models |
| Training loss | MAE |
| Model capacity | Medium, resolve separately for each model |
| Neighbor data | No neighbor |
| Dataset scope | Global |
| Validation | Four temporal folds F1–F4 |
| Primary metric | Mean Macro Station MAE across 7 horizons and 4 folds |
| Seed | Fixed in config; 42 proposed default |
| Data availability | Only observations available at forecast issue time |

Models: XGBoost, LightGBM (Tree-based); LSTM, GRU (Recurrent); TFT (Attention-based).

Model family representatives สำหรับ Stage 1.2–1.5: **XGBoost, GRU, TFT**.

### 2.1 Model profiles

Resolve numeric values ก่อนรัน: ห้ามใช้คำว่า Medium เป็น placeholder ใน effective configuration

| Model | Required parameters |
|---|---|
| XGBoost | objective, max_depth, learning_rate, n_estimators, regularization, early-stopping rule, tree method |
| LightGBM | objective, num_leaves, max_depth, learning_rate, n_estimators, regularization, early-stopping rule |
| LSTM / GRU | hidden size, layers, dropout, learning rate, batch size, optimizer, epochs, patience |
| TFT | hidden size, attention heads, recurrent layers, dropout, learning rate, batch size, optimizer, epochs, point-loss implementation |

ใช้ profile เดิมที่ได้รับอนุมัติใน repo ถ้ามี; หากไม่มี ต้องกำหนดและ lock ก่อนรัน. Medium ไม่ได้หมายถึงจำนวน parameters หรือ compute เท่ากันโดยอัตโนมัติ ให้รายงาน actual capacity และ training budget. ห้ามปรับ configuration เพื่อให้โมเดลใดได้เปรียบหลังดู validation

หากใช้ early stopping ให้กำหนด internal chronological split จาก train เท่านั้น; outer validation ใช้เปรียบเทียบผล. ปฏิบัติตาม training rule เดียวกันของแต่ละ model ตลอด Stage 1

## 3. Data and feature contracts

### 3.1 Dataset

- Daily station-level data: `gs://ce-kmitl-capstone-project-data-bucket/air4thai-v1/dataset/all_stations_daily_v2.csv` + `gs://ce-kmitl-capstone-project-data-bucket/air4thai-v1/dataset/manifest_v2.json` (verify actual object generations/versions).
- GCS prefix: `gs://ce-kmitl-capstone-project-data-bucket/air4thai-v1/dataset/`; success marker: `gs://ce-kmitl-capstone-project-data-bucket/air4thai-v1/_SUCCESS_v2` (as configured in `pm25_relationship/config.py`).
- The selected storage prefix is `air4thai-v1` as supplied; the pinned manifest identifies the dataset content/version as `air4thai-v2-fourier`.
- Expected full dataset from prior plan: 245,809 rows, 105 stations, 2017-01-01 to 2025-12-31; enhanced version 260 columns.
- Prior development analysis (2017–2024): 207,484 rows, 96 stations. Validate current snapshot; do not hardcode these observed counts.
- Audit actual schema, date coverage, unique keys, station/site changes, missingness, source availability, target consistency and dataset identity/checksum.
- Restrict to development period 2017–2024 before any downstream fitting or selection. Do not use 2025 for Stage 1.
- Keep original dataset immutable, write derived features and cached samples separately.

### 3.2 Observation and target

Unit: station/site × calendar date. Resolve actual identifiers from schema. Separate site histories when station relocation changes physical location (lock policy explicitly).

For station/site s, forecast origin t and horizon h:
- y(s,t,h) = observed PM2.5(s,t+h), using actual calendar dates
- X(s,t) consists only of observations available by forecast issue time
- No cross-station or cross-site lag/window generation
- Do not use row offset as day offset when dates are missing
- Missing/imputed targets are not observed ground truth; mask/exclude them
- Daily aggregation at t may be available only after day end: confirm issuance time and publication delays before allowing features of t. If unavailable, require an explicitly approved lag/cutoff policy.

### 3.3 Feature manifests

| Feature family | FS1 | FS2 | FS3 |
|---|---:|---:|---:|
| Daily base | 22 | 22 | 22 |
| Calendar & cyclic | 16 | 16 | 16 |
| Daily ranges | — | 3 | 3 |
| PM2.5 history | — | 14 | 14 |
| Weather history | — | 24 | 24 |
| Rainfall | — | 9 | 9 |
| Hotspot | — | 18 | 18 |
| CAMS | — | 19 | 19 |
| Rolling spectral | — | — | 72 |
| **Total** | **38** | **125** | **197** |

FS1 ⊂ FS2 ⊂ FS3. Resolve ordered feature names from verified manifest; do not select columns by unsafe prefix or count alone. Higher-order calendar Fourier 10 columns are not included in these sets. Exclude targets, masks, IDs and QC columns from predictors unless explicitly included by approved contract (coordinates in daily base are valid declared features).

Rolling spectral 72 = six series × window 28/56 days × six descriptors:
- PM2.5, mean wind speed, rainfall, hotspots within 20 km, mean CO and AOD550
- Total power, dominant period, spectral entropy, low/mid/high frequency power ratio
- Use existing approved FFT implementation; verify trailing alignment, frequency bands, missing/constant handling and normalization. Do not tune these using validation outcomes.

### 3.4 Input lookback

Proposed common semantics: 28 consecutive calendar timesteps [t−27,...,t] for each station/site.
- Tree-based: deterministic flatten of time × ordered features into tabular vector.
- LSTM/GRU/TFT: sequence tensor, no shuffle within sequence; optional training sample shuffle per approved protocol.
- TFT decoder must not receive future observed PM2.5/weather/etc.; use only permitted horizon indices/placeholders and verified inputs.

If repo already defines tree lookback differently, resolve and lock a comparable input contract before running; do not silently change existing semantics.

38/125/197 counts are source feature columns, not flattened tree input dimensions. Lookback is model input history length, not maximum raw history used in feature construction: engineered features and trailing FFT (56 days) may consume longer past history. Record effective history requirement and coverage by set.

## 4. Temporal Cross-validation

| Fold | Train | Validation |
|---|---|---|
| F1 | 2017–2020 | 2021 |
| F2 | 2017–2021 | 2022 |
| F3 | 2017–2022 | 2023 |
| F4 | 2017–2023 | 2024 |

2025 held-out: no training, tuning, feature screening, graph construction, preprocessing fit, threshold estimation or evaluation during Stage 1.

### 4.1 Split and causality rules

- Expanding window; no random train/validation split.
- Train origins must have all training targets within train period; purge origins whose targets cross train/validation boundary.
- Proposed common training eligibility: origins with all 7 observed future labels within train period, for both Direct and Joint. Resolve and lock this before running; if using partial masked targets, state alternative policy and comparability implications.
- Validation origins and all target dates must lie in the validation year, with common complete-7 eligibility; no 2025 targets.
- Validation input history may include past training days and already-available observations within validation year. No future observations.
- Fit scalers, imputers, data-driven features/graphs and any learned preprocessing on train only (within partition when relevant).
- No centered rolling, backward fill/interpolation using future observations, global normalization or cross-station history.
- Validate upstream feature generation with a causal prefix/sentinel test. Prior reference-only prefix PASS is not sufficient end-to-end evidence.

### 4.2 Evaluation universe

Build and lock common per-fold forecast key table before training: station/site, origin, horizon, target date, observed target. Consider history availability and training support of all settings. Compare same origins/stations/targets on all settings, record native coverage separately.

If some configurations cannot predict all common keys, report coverage, missing keys and paired common-key diagnostic; flag non-comparable/incomplete results, never silently drop rows or change station weights. Define minimum data support and primary coverage policy before run. Do not use fallback global model while claiming regional/local-only performance.

## 5. Experiment Registry — full Stage 1

The logical ID identifies a research question's condition. Canonical ID identifies the actual independent configuration. Reuse aliases must resolve to EXACTLY the same effective configuration/fingerprint as source per fold.

### Stage 1.1 — Architecture Comparison

RQ: ภายใต้ C0 แต่ละ architecture มีความแม่นยำและต้นทุนต่างกันอย่างไร?

Independent variable: architecture. Control: C0 and prelocked model-specific adapters/capacity. Dependent variables: forecast metrics, efficiency, coverage.

| ID | Model | Setting | Action | Canonical ID |
|---|---|---|---|---|
| A01 | XGBoost | C0 | TRAIN | A01 |
| A02 | LightGBM | C0 | TRAIN | A02 |
| A03 | LSTM | C0 | TRAIN | A03 |
| A04 | GRU | C0 | TRAIN | A04 |
| A05 | TFT | C0 | TRAIN | A05 |

**5 Train, 0 Reuse.**

Method:
1. Build C0 input and folds.
2. Train independent direct model per horizon and fold, each architecture.
3. Predict common validation keys and record cost.
4. Compare all 5 architectures by horizon, fold and overall.
5. Save A01/A04/A05 reference artifacts for stages 1.2–1.5.

Output: Architecture × horizon × fold metrics, computational cost comparison, coverage, reference fingerprints. Do not eliminate LightGBM or LSTM based on this screening.

### Stage 1.2 — Feature Representation

RQ: Feature engineering และ spectral features เพิ่ม predictive value ให้แต่ละ family หรือไม่?

Independent variable: feature_set; all other C0 factors unchanged.

| ID | Model | Feature set | Action | Canonical ID |
|---|---|---|---|---|
| F01 | XGBoost | FS1 (38) | REUSE | A01 |
| F02 | XGBoost | FS2 (125) | TRAIN | F02 |
| F03 | XGBoost | FS3 (197) | TRAIN | F03 |
| F04 | GRU | FS1 (38) | REUSE | A04 |
| F05 | GRU | FS2 (125) | TRAIN | F05 |
| F06 | GRU | FS3 (197) | TRAIN | F06 |
| F07 | TFT | FS1 (38) | REUSE | A05 |
| F08 | TFT | FS2 (125) | TRAIN | F08 |
| F09 | TFT | FS3 (197) | TRAIN | F09 |

**6 Train, 3 Reuse.**

Method: use ordered feature manifests and identical C0 except representation; train FS2/FS3; compare within model on common keys.

Contrasts:
- FS1 → FS2: incremental engineered-feature value
- FS2 → FS3: incremental spectral-feature value
- FS1 → FS3: combined benefit

Output: feature-set × model × horizon gains, coverage, input size and costs. Prior LightGBM feature relationship results are exploratory evidence, not direct reuse without exact fingerprint match. They compare 125 vs 197 features but did not establish 38 vs 125 or effects for GRU/TFT.

### Stage 1.3 — Forecasting Strategy

RQ: Independent horizon learning กับ genuine joint learning มีผลต่อ accuracy, negative transfer และ compute อย่างไร?

Independent variable: forecast_strategy; all other C0 factors unchanged.

| ID | Model | Strategy | Action | Canonical ID |
|---|---|---|---|---|
| S01 | XGBoost | Direct | REUSE | A01 |
| S02 | XGBoost | Joint Multi-output | TRAIN | S02 |
| S03 | GRU | Direct | REUSE | A04 |
| S04 | GRU | Joint Multi-output | TRAIN | S04 |
| S05 | TFT | Direct | REUSE | A05 |
| S06 | TFT | Joint Multi-output | TRAIN | S06 |

**3 Train, 3 Reuse (planned, capability-dependent).**

Definitions:
- Direct: 7 independent fits, one scalar output per horizon.
- Joint: 1 fit with genuine shared trainable parameters/structures and seven outputs; MAE aggregates equal-weight horizon errors under the locked sample contract.
- Seven-independent-regressor wrapper is not Joint. Do not label recursive, chained or independent wrapper as joint.
- Preflight installed XGBoost objective + joint output compatibility, TFT direct/joint adapter, GRU output shapes and loss. Never silently replace MAE with MSE to make an API work.
- Unsupported implementation → BLOCKED_UNSUPPORTED, preserve ID, document blocker and request approved design decision.

Method: compare S01→S02, S03→S04, S05→S06. Evaluate all horizons with identical common keys; report joint and direct training/inference costs for complete 7-day forecasts. Differences in total parameter count and number of fits must be disclosed.

Output: per-horizon contrasts, joint capability evidence, actual fit counts, latency/accuracy trade-off.

### Stage 1.4 — Neighbor Data

RQ: Historical observations of nearby stations improve forecasts of target station or not?

Independent variable: neighbor_policy; FS1, Direct, MAE, 28-day lookback, Global and other C0 factors unchanged.

| ID | Model | Neighbor | Action | Canonical ID |
|---|---|---|---|---|
| N01 | XGBoost | No | REUSE | A01 |
| N02 | XGBoost | With neighbor | TRAIN | N02 |
| N03 | GRU | No | REUSE | A04 |
| N04 | GRU | With neighbor | TRAIN | N04 |
| N05 | TFT | No | REUSE | A05 |
| N06 | TFT | With neighbor | TRAIN | N06 |

**3 Train, 3 Reuse.**

Method:
1. Lock ONE neighbor policy before validation, common across representatives.
2. Construct per-fold neighbors using approved static coordinates and/or training-only correlations; exclude self and handle relocations.
3. Add declared neighbor-history features to original FS1; aggregate only available historical observations, without using future actuals or targets.
4. Handle missing neighbor records/isolated sites with deterministic causal masks/fallback; avoid silently excluding isolated stations.
5. Train N02/N04/N06; compare N01→N02, N03→N04, N05→N06 overall and by station/horizon.

Required policy config: radius/top-k, tie-breaking, feature variables, aggregation/weighting, available-at rules, no-neighbor handling. If there is no approved existing rule, proposed candidate for approval: nearest up to 3 sites within 100 km; mean historical PM2.5 plus available-neighbor count/mask. This is NOT a verified optimum; do not begin a radius sweep or lock it silently.

Output: per-fold graph manifest/hash, actual added feature names, isolated-site counts, paired station gains, horizon gains, coverage and cost. Spatial correlation/connectivity alone does not prove predictive value.

### Stage 1.5 — Dataset Scope

RQ: Global vs Regional vs Station-local learning มีผลต่อ generalization, accuracy และต้นทุนอย่างไร?

Independent variable: dataset_scope; FS1, Direct, MAE, 28-day lookback, no neighbor and other C0 factors unchanged.

| ID | Model | Scope | Action | Canonical ID |
|---|---|---|---|---|
| D01 | XGBoost | Global | REUSE | A01 |
| D02 | XGBoost | Regional | TRAIN | D02 |
| D03 | XGBoost | Station-local | TRAIN | D03 |
| D04 | GRU | Global | REUSE | A04 |
| D05 | GRU | Regional | TRAIN | D05 |
| D06 | GRU | Station-local | TRAIN | D06 |
| D07 | TFT | Global | REUSE | A05 |
| D08 | TFT | Regional | TRAIN | D08 |
| D09 | TFT | Station-local | TRAIN | D09 |

**6 Train, 3 Reuse.**

Definitions:
- Global: pool training samples from all eligible stations into one model per horizon; NEVER concatenate raw time series across station boundaries.
- Regional: independent model per approved region per horizon; validation station routed to its region model.
- Station-local: independent model per station grouping per horizon; resolve physical site relocation handling and route to exact local model.

Method:
1. Lock region taxonomy and station→region mapping; use static metadata/training-only criteria. If absent, mark BLOCKED_CONFIG until approved.
2. Partition training samples by scope without changing feature contract.
3. Train independent partitions; fit preprocessing within permitted train scope; shared train-only transform is allowed only if predeclared.
4. Keep same C0 architecture/profile per fit; count increased total model capacity/compute inherent to separate models.
5. Compare Global→Regional, Global→Station-local, Regional→Station-local within each representative.
6. Apply common evaluation universe; report unsupported partitions/coverage explicitly.

Output: partition/region mapping, actual trained model count, station MAE including sparse-history strata, macro station MAE, coverage, cost. Do not introduce fallback global models without an explicit change to the protocol.

## 6. Config and Registry Implementation

Use existing configuration framework. Registry resolves model-specific C0 then factor overrides; aliases share exact computational identity. Illustrative YAML:

~~~yaml
stage: stage_1
protocol_version: "1.0"
seed: 42
development_end: "2024-12-31"
heldout_start: "2025-01-01"
fold_ids: [F1, F2, F3, F4]
reference:
  feature_set: FS1
  lookback_days: 28
  horizons: [1, 2, 3, 4, 5, 6, 7]
  strategy: direct
  loss: mae
  capacity_profile: medium
  neighbor_policy: none
  dataset_scope: global
experiments:
  - id: A01
    model: xgboost
    overrides: {}
  - id: F01
    model: xgboost
    overrides: {}
    reuse_of: A01
  - id: F02
    model: xgboost
    overrides: {feature_set: FS2}
  - id: S02
    model: xgboost
    overrides: {strategy: joint}
  - id: N02
    model: xgboost
    overrides: {neighbor_policy: approved_neighbor_policy}
  - id: D02
    model: xgboost
    overrides: {dataset_scope: regional}
~~~

This is an example only; complete registry MUST contain all section 5 IDs. Preflight validation:
- 35 unique logical IDs, 23 canonical settings, 12 aliases, no alias cycles.
- Alias effective config must be identical to canonical source.
- Non-architecture settings change only declared experimental factor and necessary derived dimensions/partition/strategy implementation.
- No full cross-product of factors, no promotion of winning configuration between stages 1.2–1.5.

## 7. Reuse and computational fingerprint

| Source (C0) | Aliases |
|---|---|
| A01 | F01, S01, N01, D01 |
| A04 | F04, S03, N03, D04 |
| A05 | F07, S05, N05, D07 |

No reuse across different models/configs, folds, horizons, partitions, seeds, feature ordering or data versions. Reuse does not mean transfer learning/fine-tuning.

### 7.1 Fingerprints

Separate actual-fit fingerprint from evaluation fingerprint. SHA-256 of canonical serialization of fully resolved versioned metadata. Include:
- Dataset/content identity and sample/label hashes
- Fold dates, purge and history/availability rules
- Model class, objective, resolved hyperparameters, seed, actual model implementation and preprocessing hash
- Feature manifest + ordered schema; lookback, strategy, horizon(s), graph/policy and training partition hash
- Code/dependency versions, backend/device/precision and deterministic settings as relevant
- Epoch/tree budget, optimizer, early stopping and internal split
- For evaluation fingerprint: prediction adapter, expected forecast keys, metric version, resource measurement protocol

Exclude logical experiment ID, display labels and timestamp from computation identity. Store these separately as provenance; changes in relevant inputs invalidate cache.

~~~text
resolve effective config for every logical setting
for each fold:
    build fit specs per training partition and horizon(s)
    for each canonical fit:
        fingerprint = hash(resolved fit spec)
        if verified COMPLETE artifacts exist:
            load model + fitted preprocessing
        else:
            train, validate and save atomically
    evaluation_key = hash(fit fingerprints, expected keys, eval protocol)
    if verified COMPLETE evaluation exists:
        reuse canonical predictions, metrics and original cost
    else:
        predict, validate keys, evaluate and save atomically
    register logical_id -> canonical_id -> verified artifacts
~~~

For aliases: assert fingerprint equal to source for each fold before reuse; on mismatch stop and diagnose. Do not silently train a divergent control.

### 7.2 Integrity, cache and recovery

- Immutable manifests, checksums, schema/shape checks, unique keys, expected coverage and completion marker.
- Atomic artifact writes, lock by fingerprint to prevent concurrent duplicate jobs.
- Reject incomplete, failed, corrupt or stale artifacts. Resume unfinished fits only.
- Alias links point to canonical results, not unnecessary copies of all artifacts.
- Keep original training/inference cost for comparator; cache-hit wall-clock separately. Reused result does not mean model training cost = 0.
- Status vocabulary: PLANNED, RUNNING, COMPLETED, REUSED, FAILED, BLOCKED_UNSUPPORTED, BLOCKED_CONFIG, INCOMPLETE_COVERAGE.
- Log crashes, retries, failures and reasons. Never mark a partial experiment fully complete.

## 8. Evaluation Methodology

### 8.1 Metrics

e = prediction − observed PM2.5.
- MAE = mean(abs(e)); RMSE = sqrt(mean(e²)); Bias = mean(e); negative Bias means underprediction. Units µg/m³.
- R² = 1 − SSE/SST; NA when undefined, e.g. constant targets.
- Micro MAE = equally weighted prediction rows.
- Macro Station MAE per fold/horizon = mean of each eligible station's MAE; equal station weight.
- **Primary metric:** arithmetic mean of Macro Station MAE across seven horizons and four folds (equal weights). Required missing folds/horizons → incomplete/NA primary metric; no silent denominator change.
- Report metrics separately by model, factor, horizon, fold, station and overall; coverage and key counts mandatory.
- Optional persistence diagnostic: most recent available actual PM2.5. Not a new trainable setting or replacement for C0; show native and common-key coverage.

### 8.2 Paired comparison

For each predefined contrast:
1. Join reference/candidate on fold, station/site key, forecast origin, horizon, target date.
2. Assert y_true equality and one-to-one keys.
3. Calculate paired MAE using identical station weighting.
4. Gain = MAE_reference − MAE_candidate (positive is better); relative gain (%) = 100 × Gain / MAE_reference when denominator > 0.
5. Report pair count, station count, coverage, gains by horizon/fold/station.
6. Use predeclared paired uncertainty procedure preserving temporal dependence, e.g. contiguous date-block bootstrap with both methods and cross-station date alignment; lock block length, replicates, seed and interval level before run. If unavailable, report fold variability and mark CI unavailable; do not fabricate uncertainty or treat all rows as independent.

Discuss observed gain, uncertainty, coverage and computational trade-offs separately. Association is not causality; OFAT conditional on C0 does not identify factor interactions or jointly optimal configuration.

### 8.3 Efficiency

Log actual fits, total training time, inference latency with hardware/batching/warmup protocol, peak RAM/VRAM, parameter/tree count where meaningful, failure/retry counts, cache hits, artifact sizes. Separate feature building, training and inference. For Direct vs Joint compare full 7-day predictions and total costs across all fitted models; for Dataset Scope compare total cost across partitions.

## 9. Suggested repo integration and outputs

Illustrative layout; adapt existing modules rather than creating duplicate infrastructure.

~~~text
docs/STAGE_1_IMPLEMENTATION.md
configs/stage1/                 # reference, registry, profiles, policies
src/...                         # extend existing loaders, models, runners
tests/...                       # unit, integration and causal tests
artifacts/stage1/<run_id>/
  run_manifest.json
  resolved_config.yaml
  experiment_registry.csv
  data_audit.json
  split_audit.parquet
  feature_manifest.json
  evaluation_keys.parquet
  run_index.parquet
  fit_index.parquet
  predictions/                 # canonical prediction shards or references
  metrics/
    fold_horizon.parquet
    station_horizon.parquet
    summary.csv
    paired_contrasts.parquet
    coverage.csv
    computational_cost.csv
  spatial/                     # neighbor manifests per fold
  scope/                       # region and partition manifests
  failures.jsonl
  figures/
  report.md
~~~

Minimum artifact schemas:
- **Predictions:** canonical_id, evaluation_fingerprint, fold, station_id, site_id (or verified key), origin, horizon, target_date, y_true, y_pred, status, partition_id. Unique by canonical_id + fold + station/site + origin + horizon.
- **Run index:** logical_id, canonical_id, research_question, fold, model, feature_set, strategy, neighbor_policy, scope, evaluation_fingerprint, status, reused_from, input_key_hash, expected/predicted count, artifact_ref, error_reason.
- **Fit index:** fit_fingerprint, canonical_id, fold, partition_id, horizons, model, status, train_rows, epochs/trees, training_seconds, peak RAM/VRAM, fitted_model_path, checksum.
- **Paired contrasts:** RQ, model, reference_id, candidate_id, fold, horizon, n_keys, n_stations, coverage, mae_reference, mae_candidate, gain, relative_gain_pct, ci_low/high, uncertainty_status.
- **Summary:** logical_id, canonical_id, factor_value, completed_folds, macro_mae, micro_mae, rmse, r2, bias, coverage, actual_fit_count, original total_training_seconds, latency, memory, status.

All logical IDs must appear in report, including aliases/blocked settings. Aggregate resource accounting using canonical fit index, not alias duplicates. Provide per-RQ tables/charts plus summary of limitations and failed jobs.

## 10. Execution plan and budget

| Stage | Logical settings | New settings | Reused | Unique setting-fold evaluations |
|---|---:|---:|---:|---:|
| 1.1 Architecture | 5 | 5 | 0 | 20 |
| 1.2 Feature Representation | 9 | 6 | 3 | 24 |
| 1.3 Forecasting Strategy | 6 | 3 | 3 | 12 |
| 1.4 Neighbor Data | 6 | 3 | 3 | 12 |
| 1.5 Dataset Scope | 9 | 6 | 3 | 24 |
| **Total** | **35** | **23** | **12** | **92** |

Before reuse: 35 × 4 = 140 logical setting-fold evaluations. After reuse: 23 × 4 = 92 unique planned evaluations. Saves 48 (34.29%). These are not actual model fits.

Actual fits = sum across canonical settings, folds and eligible training partitions of 7 for Direct or 1 for genuine Joint. Assuming all settings are supported:
- 14 global/direct settings (5 architecture + 6 feature + 3 neighbor) × 4 × 7 = 392 fits.
- 3 global/joint settings × 4 = 12 fits.
- Regional/Station-local additionally require 3 representatives × 7 × sum across folds of eligible region plus local partitions if counts equal across models; otherwise calculate per model/fold.
- More fits may arise from retries or separate internal training procedures; record separately. Do not claim a full 92 evaluations if any configuration remains blocked.

Run sequence:
1. Inventory repo, check dependencies and approve/lock C0.
2. Audit development data, feature manifests, split & evaluation keys.
3. Smoke test using synthetic/train-only limited data; never label as research results.
4. Execute Stage 1.1; verify cached canonical reference artifacts.
5. Execute Stage 1.2–1.5; parallelizable independent jobs subject to resource limits and locking.
6. Resolve aliases and aggregate paired results/coverage/cost; render reports.

Do not promote best Stage 1.2 FS to C0 for Stage 1.3. All OFAT conditions compare with same prelocked C0.

Suggested CLI contract (names are illustrative; integrate existing entrypoint):
~~~bash
python -m <existing_entrypoint> stage1 plan --config <stage1_config>
python -m <existing_entrypoint> stage1 validate --config <stage1_config>
python -m <existing_entrypoint> stage1 run --config <stage1_config> --experiment A01,A02,A03,A04,A05 --resume
python -m <existing_entrypoint> stage1 run --config <stage1_config> --all --resume
python -m <existing_entrypoint> stage1 report --run-id <run_id>
~~~

Plan/dry-run output must list logical jobs, canonical mappings, folds, actual fit estimate by partition, blockers. Use bounded workers and GPU memory budget; resume per fingerprint and record progress. Report-only must not retrain.

## 11. Tests and acceptance checklist

### Data/causality
- [ ] Ordered FS1/FS2/FS3 contain exactly 38/125/197 nested features; no forbidden targets.
- [ ] Unique keys, real calendar dates, target t+h alignment, no cross-station/site windows.
- [ ] No imputed ground truth; missing labels masked.
- [ ] Prefix/sentinel test for upstream lag/rolling/spectral/preprocessing: appended/changed future observations cannot change earlier causal features for fixed fitted transform.
- [ ] Availability timing verified for PM2.5, weather, hotspots, CO, AOD.
- [ ] Exact F1–F4; no train labels across boundary; no validation targets outside interval; no 2025.
- [ ] Preprocessing/graph fits strictly train-only.

### Training/experiments
- [ ] Resolved C0 numeric parameters and seed stored.
- [ ] Direct has 7 independent fits; joint has genuine shared parameters and 7 outputs with MAE; capability checked.
- [ ] Neighbor policy fixed/causal; isolated sites and missing observations tested.
- [ ] Global has station-local input sequences; Regional/Local partition routing correct.
- [ ] Registry 35 logical / 23 canonical / 12 aliases.
- [ ] C0 unchanged across all controlled experiments.
- [ ] Unsupported settings blocked with explicit reason, no silent substitution.

### Cache/evaluation
- [ ] Exact cache hits do not trigger train; all 12 aliases match canonical artifacts per fold.
- [ ] Change relevant data/code/seed/fold/schema/partition invalidates cache.
- [ ] Incomplete/corrupt artifacts rejected; interrupted runs resume; concurrent jobs do not duplicate work.
- [ ] Prediction keys unique, equal truth, same comparable universe; missing keys and coverage flagged.
- [ ] Metrics validated against hand-computable fixtures; macro station weights, gain sign, undefined R² correct.
- [ ] Reports regenerate from cached predictions without training.
- [ ] Report includes 35 logical IDs, canonical evidence, paired gains, original computational cost and reuse savings.
- [ ] All required settings/folds/partitions pass locked acceptance policy before declaring COMPLETE; otherwise PARTIAL with gaps.

## 12. Open decisions before full run

Check repo configuration first. If absent, obtain approval; do not invent existing implementation.

| Decision | Required resolution |
|---|---|
| Dataset identity | Actual path, version/hash, development coverage and availability |
| Lookback contract | Confirm 28-day sequence and tree flattening vs current adapter |
| Issue time | Operational availability of daily observed inputs |
| Sample universe | Complete-seven policy, minimum training support and coverage |
| Medium capacity | Numeric profiles and training budget per model |
| Joint capabilities | Confirm installed XGBoost/TFT/GRU support + MAE semantics |
| Neighbor policy | One approved selection/aggregation/missingness rule |
| Dataset Scope | Region taxonomy/station-site mapping and support |
| Analysis | Causal preprocessing, paired uncertainty, measurement protocol |
| Compute | Worker/device budget, checkpoint and retention |

If omitted/unsupported, preflight should fail clearly and retain planned settings for later resolution, not silently reduce study scope.

## 13. Definition of Done

Implementation supports registry, reproducible temporal validation, verified exact reuse, resume, artifact integrity, complete metrics and paired analysis. Stage 1 research run is COMPLETE only after all planned canonical jobs meet locked policy; otherwise report omissions explicitly.

**Deliver 35 logical settings via 23 unique settings, with 12 C0 aliases, all 5 research questions and 4 temporal folds preserved.**

References:
- Current Canva, “แผนการทดลองพยากรณ์ PM2.5 — Revised Stage 1–3” (16 slides): https://www.canva.com/design/DAHeV--m43Q/VHV8ACjp2I5jpP2dtfDUmQ/edit
- Prior exploratory run artifacts/pm25_relationship/20261219T045103Z (LightGBM validation; status PARTIAL). Prior A00 corresponds to FS2 feature membership; prior A04 corresponds to FS3; does not prove fingerprint compatibility.
- Reuse-only Stage 1 plan agreed in conversation.

This specification does not assert repository-specific file paths/dependency versions are verified or that training has been executed. The proposed defaults and integration interfaces must be reconciled with the actual repository.

### Implementation status (2026-12-28)

The `stage-1/stage1` package implements the 35-setting registry, canonical/alias validation, v1 GCS dataset configuration, F9 source verification, exact calendar windows, train-only preprocessing, global/regional/local partitions, neighbor aggregation, tree/sequence fits, resumable prediction/model artifacts, metrics and paired date-block bootstrap. Windows CUDA PyTorch/XGBoost and PyTorch Forecasting were installed and checked on the RTX 5070 Ti. The seven-output XGBoost MAE joint adapter passed a CUDA capability smoke run. TFT now uses PyTorch Forecasting's stock `TemporalFusionTransformer` and `TimeSeriesDataSet`; its 28+7 training adapter is wired for both independent Direct horizons and shared Joint output. A TFT training smoke run has not yet been performed. See `stage-1/README.md` for commands.

The synthetic adapter smoke run passed for XGBoost direct and joint, LightGBM direct with CUDA, LSTM/GRU direct and joint, and stock TFT direct and joint. All neural and tree outputs had the expected horizon shape and finite values. Reports are under `artifacts/stage1/smoke/`. The full 23-setting × 4-fold research run has not been executed. LightGBM 4.7.0 was built with `USE_CUDA=ON` for Blackwell architecture 120 in WSL using CUDA Toolkit 12.8. Native Windows still cannot run that CUDA build; the isolated WSL LightGBM environment does not yet contain the remaining Stage 1 dependencies, so full WSL workflow execution still needs environment setup. GCS metadata is verified for CSV generation `1797268329736756` and manifest generation `1797268343453623`; training-time CSV hash verification is performed by the loader.
