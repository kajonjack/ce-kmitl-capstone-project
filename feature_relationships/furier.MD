# PHASE F9 — COPY-ON-WRITE ADDITIVE FEATURE ENGINEERING AND VERSIONED GCS DATASET PUBLISHING

## 1. Objective

Load the existing PM2.5 dataset from Google Cloud Storage, create an independent copy, append newly generated Fourier calendar features and rolling spectral features, and publish the extended dataset as a separate dataset version.

The new dataset must contain:

Original Dataset + New Fourier Features + New Rolling Spectral Features.

Treat the original dataset and its manifest as immutable, read-only source artifacts.

This specification overrides all previous instructions requiring in-place updates, source dataset replacement, or modification of the original manifest.

## 2. Source and Destination

Source dataset — READ ONLY:

`gs://ce-kmitl-capstone-project-data-bucket/air4thai-v1/dataset/all_stations_daily.csv`

Destination dataset:

`gs://ce-kmitl-capstone-project-data-bucket/air4thai-v2-fourier/dataset/all_stations_daily.csv`

Destination manifest:

`gs://ce-kmitl-capstone-project-data-bucket/air4thai-v2-fourier/dataset/manifest.json`

Both source and destination must be configurable.

Reject identical source and destination paths.

Never perform write, overwrite, delete, rename, move, or metadata-update operations under the air4thai-v1 source prefix.

Do not modify the original manifest.

Preserve CSV as the dataset format.

## 3. Original Dataset Context

Expected original dataset:

- Rows: 245,809
- Total columns: 178
- Model features: 125
- Monitoring stations: 105
- Date range: 2017-01-01 through 2025-12-31
- Temporal resolution: daily
- Forecast horizons: 1–7 days

Validate these properties against the actual source dataset and manifest before feature generation.

If unexpected differences are detected, report them and block publication until the source schema is resolved.

## 4. Dataset Preservation Requirements

The extended dataset must preserve every original:

- Observation.
- Row.
- Row ordering.
- Column.
- Column ordering.
- Feature value.
- Numerical precision.
- Missing value.
- Station identifier.
- Site identifier.
- Segment identifier.
- Date.
- Forecast target.
- Target availability flag.
- Imputation flag.
- Audit column.
- History-validity flag.

Do not:

- Remove existing features.
- Rename existing features.
- Recompute existing features.
- Replace existing cyclic encodings.
- Modify original values.
- Introduce additional imputation.
- Remove outliers.
- Remove observations.
- Change forecast targets.

Any data quality issues must be reported separately rather than silently repaired.

## 5. Generate New Fourier Calendar Features

Preserve existing calendar features, including:

- doy_sin
- doy_cos
- dow_sin
- dow_cos
- month_sin
- month_cos

Inspect the original cyclic feature-generation formulas.

Use the original period, phase convention, date indexing and leap-year handling when constructing higher-order harmonics.

### Annual Fourier Features

Generate:

- fourier_annual_sin_2
- fourier_annual_cos_2
- fourier_annual_sin_3
- fourier_annual_cos_3
- fourier_annual_sin_4
- fourier_annual_cos_4

### Weekly Fourier Features

Generate:

- fourier_weekly_sin_2
- fourier_weekly_cos_2
- fourier_weekly_sin_3
- fourier_weekly_cos_3

Use:

sin(k × phase)

cos(k × phase)

Where k is the harmonic order and phase is consistent with the original first-order encoding.

Total new calendar features: 10.

Do not regenerate or overwrite existing first-order harmonics.

If the original phase convention cannot be recovered or verified, report the unresolved semantics instead of silently introducing incompatible harmonics.

## 6. Generate Rolling Spectral Features

### Source Variables

Use:

- pm25
- wind_speed_avg
- rainfall
- hotspot_count_20km
- co_mean_kgkg
- aod550_mean

### Historical Windows

Use trailing windows of:

- 28 calendar days.
- 56 calendar days.

For a forecast origin t, the historical window must contain observations from t-L+1 through t.

Every window must:

1. Belong to the same canonical time series.
2. Respect segment boundaries.
3. Contain consecutive calendar dates.
4. End at the forecast origin.
5. Exclude future observations.
6. Contain valid source values.

Never concatenate unrelated stations before applying FFT.

Never compress missing dates.

Never use centered rolling windows.

Do not introduce additional interpolation or forward fill.

### Spectral Transformation

For each valid window:

1. Convert source values into a numerical working array.
2. Remove the window mean.
3. Apply a Hann window.
4. Compute a one-sided periodogram or equivalent PSD.
5. Use sampling frequency fs = 1 sample/day.
6. Exclude the zero-frequency DC component.
7. Calculate spectral power using consistent normalization.
8. Convert frequencies into periods measured in days.

### Spectral Metrics

Generate six metrics:

- dominant_period
- total_power
- high_freq_power_ratio
- mid_freq_power_ratio
- low_freq_power_ratio
- spectral_entropy

Frequency bands:

- High: period >= 2 days and period < 7 days.
- Medium: period >= 7 days and period < 14 days.
- Low: period >= 14 days within the resolvable window.

Normalize spectral entropy to the range 0–1.

For constant signals:

- total_power = 0
- All other spectral metrics = missing

For insufficient or invalid windows:

- All spectral metrics = missing

Preserve the original observation regardless of spectral feature availability.

### Feature Naming Convention

Use:

`{source_variable}_fft_{window}d_{metric}`

Examples:

- pm25_fft_28d_dominant_period
- pm25_fft_28d_spectral_entropy
- rainfall_fft_56d_total_power
- aod550_mean_fft_56d_low_freq_power_ratio

Expected spectral feature count:

6 variables × 2 windows × 6 metrics = 72 features.

Use vectorized or batched computation where practical.

## 7. Copy-on-write Dataset Construction

Implement the following workflow:

1. Load the original CSV from GCS in read-only mode.
2. Record the original dataset fingerprint and object generation.
3. Load the original manifest without modifying it.
4. Create an independent working copy.
5. Generate the 10 Fourier calendar features.
6. Generate the 72 rolling spectral features.
7. Validate feature alignment using the canonical observation key.
8. Restore original row ordering.
9. Append new feature columns to the working copy.
10. Export the extended dataset as a separate CSV.

Conceptual implementation:

```python
original_df = load_original_dataset(source_uri)

working_df = original_df.copy(deep=True)

fourier_features = generate_fourier_features(working_df)

spectral_features = generate_spectral_features(working_df)

extended_df = append_aligned_features(
    original_df,
    fourier_features,
    spectral_features
)

validate_original_data_preservation(
    original_df,
    extended_df
)

save_new_dataset(
    extended_df,
    destination_uri
)
```

This pseudocode represents the required workflow, not a complete implementation.

Preserve original CSV field values using a separate string-preserving reference representation.

Use a numerical working representation only for calculations.

Never merge features solely by row position after sorting.

Validate one-to-one alignment and restore the original observation order.

Final column order:

Original 178 columns + 10 Fourier columns + 72 spectral columns.

## 8. Expected New Dataset

- Original model features: 125
- New Fourier features: 10
- New spectral features: 72
- Total additional model features: 82
- Total model features: 207
- Total dataset columns: 260
- Total rows: 245,809

Do not add new audit columns to the CSV by default.

Store additional validation and spectral coverage information in separate artifacts.

## 9. Create a Separate New Manifest

Read and deep-copy the original authoritative manifest.

Create a separate manifest for the destination dataset.

Do not modify the original manifest.

The new manifest must contain:

- dataset_version: air4thai-v2-fourier
- parent_dataset_version: air4thai-v1
- source_dataset_uri
- source_dataset_generation
- source_dataset_fingerprint
- destination_dataset_uri
- destination_dataset_generation
- destination_dataset_fingerprint
- original_feature_count: 125
- added_feature_count: 82
- model_feature_count: 207
- column_count: 260
- row_count: 245809
- feature_groups
- feature_lineage
- Fourier configuration
- Spectral configuration
- Missing-value policies
- Configuration hash
- Generation timestamp
- Original feature subset

The feature list must be:

`new_manifest.features = original_manifest.features + new_feature_names`

Preserve the ordering of the original 125 features.

Maintain the ability to select the exact original feature subset for baseline comparisons.

## 10. Strict Dataset Validation

Before publishing, validate that the original-column projection of the extended dataset is identical to the original dataset.

Verify:

- Original row count is unchanged.
- Original row ordering is unchanged.
- Original column ordering is unchanged.
- Original field values are unchanged.
- Original numerical precision is preserved.
- Missing values are unchanged.
- Forecast targets are unchanged.
- Exactly 82 features were appended.
- No duplicate feature names exist.
- Manifest feature names match CSV columns.

Perform exact string-preserving CSV field comparisons after serialization and read-back.

Do not rely solely on approximate floating-point equality.

Expected validation results:

- original_rows_changed = 0
- original_values_changed = 0
- original_columns_removed = 0
- original_columns_renamed = 0
- original_row_order_changed = false
- original_column_order_changed = false
- new_features_added = 82

Block publication if any validation fails.

## 11. Holdout and Leakage Protection

Keep 2025 as the locked final holdout.

Deterministic causal features may be generated for the entire dataset from 2017–2025.

However, freeze the feature-generation configuration before processing the holdout.

Never use 2025 observations or labels for:

- Feature selection.
- Harmonic order selection.
- Spectral window selection.
- Frequency-band selection.
- Correlation-based graph construction.
- Hyperparameter tuning.
- Model selection.

Every rolling spectral feature must satisfy causal prefix invariance.

Modify or append observations after a forecast origin t and verify that generated features at t remain unchanged.

## 12. Publish the New Dataset to GCS

Use existing Google Cloud authentication.

Never hardcode credentials or modify bucket IAM policies.

Publishing workflow:

1. Read and pin the source dataset generation.
2. Generate the extended dataset locally or in a separate staging location.
3. Generate the new destination manifest.
4. Validate all original fields and newly generated features.
5. Confirm that source objects remain unchanged.
6. Check whether destination objects already exist.
7. Upload the new dataset to the destination prefix.
8. Upload the new manifest and validation artifacts.
9. Reload the published dataset and manifest.
10. Verify checksums, object generations, row counts, column counts and feature counts.
11. Verify that the source dataset and manifest remain unchanged.
12. Publish a `_SUCCESS` readiness marker after successful verification.

Use create-only GCS generation preconditions:

`if_generation_match=0`

Do not silently overwrite existing destination objects.

If the destination already exists and matches the intended source snapshot and configuration exactly, return ALREADY_UP_TO_DATE.

If destination artifacts conflict, abort publication and report the conflict.

If publication fails partially, do not mark the destination as ready.

Never modify the original dataset during error handling or recovery.

## 13. Execution Modes

Implement:

### dry-run

Inspect the source and destination, print planned feature additions and expected dataset dimensions, and perform no GCS writes.

### generate-only

Generate the extended dataset and new manifest locally without final publication.

### validate-only

Verify original data preservation, spectral feature correctness, temporal boundaries and manifest consistency.

### publish

Generate, validate and publish the new dataset to the separate destination prefix.

Publishing must be explicitly enabled.

## 14. Required Tests

Implement tests covering:

- Original dataset immutability.
- Original manifest immutability.
- Original row and column preservation.
- Original value and numerical precision preservation.
- Correct generation of 10 calendar features.
- Correct generation of 72 spectral features.
- Station and segment boundary protection.
- Missing-date handling.
- Constant-signal handling.
- Spectral power normalization.
- Causal prefix invariance.
- Manifest consistency.
- Duplicate feature-name prevention.
- Idempotent execution.
- Source and destination path isolation.
- GCS destination collision handling.
- Partial publication failure.
- Read-back verification.

Use mocked GCS operations for publishing tests.

Do not modify actual source or destination objects during automated testing.

## 15. Output Artifacts

Publish under the new destination prefix:

- dataset/all_stations_daily.csv
- dataset/manifest.json
- features/fourier_calendar.parquet
- features/rolling_spectral.parquet
- features/feature_registry.json
- validation/dataset_validation.json
- validation/original_data_preservation.json
- validation/leakage_validation.json
- validation/spectral_feature_coverage.csv
- _SUCCESS

## 16. Final Acceptance Criteria

The task is complete when:

1. The original air4thai-v1 dataset remains unchanged.
2. The original manifest remains unchanged.
3. A separate air4thai-v2-fourier dataset is created.
4. The new dataset contains all original rows and columns.
5. Exactly 82 new features are appended.
6. The new dataset contains 207 model features.
7. The new dataset contains 260 total columns.
8. The new dataset contains 245,809 rows.
9. A separate new manifest is created.
10. Original data preservation tests pass.
11. Temporal leakage tests pass.
12. The destination dataset is published and verified.
13. The original source integrity is verified after publication.

Do not stop after producing a plan.

Implement the copy-on-write feature engineering pipeline and execute the appropriate tests.

If data access or publishing permissions are unavailable, retain validated local artifacts and report the blocker.

Never fabricate research results or claim successful publication without actual GCS verification.