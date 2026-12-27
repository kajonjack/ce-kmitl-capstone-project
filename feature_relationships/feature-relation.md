# MASTER TASK — Multi-station Multi-horizon PM2.5 Feature Relationship Analysis

## 1. ROLE

Act as a Senior Machine Learning Research Engineer, Time Series Data Scientist, Atmospheric Data Analyst, and Research Software Engineer.

You are responsible for designing, implementing, testing, and executing a scientifically rigorous, reproducible, and leakage-safe feature relationship analysis pipeline for a multi-station PM2.5 forecasting research project.

This is a research implementation task, not a generic exploratory data analysis notebook.

The implementation must produce evidence that can support research methodology, feature selection, experimental design, model comparison, and academic presentations.

---

## 2. RESEARCH OBJECTIVES

The research aims to forecast daily PM2.5 concentrations at seven forecast horizons:

- Day 1
- Day 2
- Day 3
- Day 4
- Day 5
- Day 6
- Day 7

The downstream model architectures include:

### Tree-based Machine Learning

- XGBoost
- LightGBM
- CatBoost
- Gradient Boosting

### Time Series Deep Learning

- LSTM
- GRU
- TCN
- Transformer
- Temporal Fusion Transformer (TFT)

### Advanced Architectures

- Time Series Foundation Models (TSFM)
- Graph Neural Networks (GNN)
- Spatiotemporal Graph Neural Networks (STGNN)
- Mamba and Selective State Space Models
- Aurora-based station-level forecasting and post-processing

Do not optimize feature analysis exclusively for tree-based models.

The pipeline must investigate relationships independently of model architecture before conducting model-dependent experiments.

The ultimate goal is not simply to reduce the number of features. The goal is to determine which information is useful, at which historical lag, for which forecast horizon, under which environmental conditions, and for which model architecture.

---

## 3. RESEARCH QUESTIONS

Design all analyses around the following research questions.

### RQ1 — Statistical Dependency

Which features have statistically meaningful relationships with future PM2.5 concentrations?

### RQ2 — Nonlinear Dependency

Which relationships are nonlinear, non-monotonic, threshold-dependent, or otherwise not captured by Pearson correlation?

### RQ3 — Temporal Dependency

How does the relationship between historical features and future PM2.5 change across different lags and forecasting horizons?

### RQ4 — Feature Redundancy

Which features contain overlapping or deterministically equivalent information?

### RQ5 — Spatial Dependency

How are monitoring stations related geographically, statistically, and meteorologically?

### RQ6 — Relationship Stability

Are feature relationships stable across stations, years, seasons, pollution regimes, and forecast horizons?

### RQ7 — Feature Interaction

Do combinations of environmental variables provide additional information about future PM2.5 concentrations?

### RQ8 — Predictive Utility

Which features or feature groups improve actual out-of-sample forecasting performance?

### RQ9 — Architecture-specific Input Design

Which feature representations and input structures are appropriate for each downstream model architecture?

---

## 4. DATASET CONTEXT

### 4.1 Dataset URI

Baseline source dataset:

`gs://ce-kmitl-capstone-project-data-bucket/air4thai-v1/dataset/all_stations_daily.csv`

Versioned Fourier dataset in the same GCS `dataset/` folder:

`gs://ce-kmitl-capstone-project-data-bucket/air4thai-v1/dataset/all_stations_daily_v2.csv`

Versioned manifest:

`gs://ce-kmitl-capstone-project-data-bucket/air4thai-v1/dataset/manifest_v2.json`

Use the baseline object as the immutable 125-feature reference. When the
versioned object is available, use its manifest as the authoritative feature
whitelist for v2 analysis and retain `original_feature_subset` for baseline
comparisons. Do not infer that the v2 object exists unless it can be read from
GCS.

Expected baseline dataset properties:

- Rows: 245,809
- Columns: 178
- Monitoring stations: 105
- Date range: 2017-01-01 through 2025-12-31
- Temporal resolution: daily
- Model features: 125
- Identifier and metadata columns: 5
- Forecast targets: 7
- Target availability columns: 7

Expected versioned v2 properties, when present:

- Rows: 245,809
- Columns: 260
- Model features: 207 (125 baseline + 82 added Fourier/spectral features)
- All baseline observations, columns, ordering, and values preserved

One observation represents a monitoring station/site on a calendar date.

The dataset contains every calendar date within the overall observation period, but it does not contain observations for every station on every date.

Daily observation counts range from approximately 26 to 105 rows.

Treat this as an unbalanced multi-station panel time series dataset.

Never assume the dataset is a single continuous time series.

### 4.2 Dataset Access

Support:

- Google Cloud Storage URI
- Local CSV file
- Local Parquet file
- Configurable manifest location

Use existing repository authentication mechanisms or Application Default Credentials.

Never hardcode credentials.

Never overwrite or modify the original source dataset.

If the dataset cannot be accessed:

1. Implement the complete pipeline using synthetic fixtures.
2. Run available unit and integration tests.
3. Clearly report the data access blocker.
4. Never fabricate real dataset results.

---

## 5. DATA SCHEMA

### 5.1 Identifiers and Metadata

- station_id
- site_id
- date
- station_name
- segment_id

Inspect the relationship between station_id and site_id.

Determine the canonical time-series identifier using actual data semantics and the existing dataset-generation implementation.

Use segment_id as an additional temporal boundary where required.

Do not assume station_id and site_id are interchangeable.

### 5.2 Forecast Targets

- target_pm25_t1
- target_pm25_t2
- target_pm25_t3
- target_pm25_t4
- target_pm25_t5
- target_pm25_t6
- target_pm25_t7

### 5.3 Target Availability

- target_pm25_t1_available
- target_pm25_t2_available
- target_pm25_t3_available
- target_pm25_t4_available
- target_pm25_t5_available
- target_pm25_t6_available
- target_pm25_t7_available

Target availability columns are masks for label validity.

They must never be used as model input features.

### 5.4 Audit and Quality Columns

The dataset also contains columns such as:

- *_missing_original
- *_imputed
- history_days_available
- max_required_lag_available
- xgboost_history_valid
- tft_history_valid

Use these columns for auditing, eligibility analysis, and data quality assessment.

Do not automatically include audit columns in the model feature set.

The existing manifest.features is the authoritative feature whitelist.

---

## 6. MODEL FEATURE REGISTRY

The dataset is expected to contain the following 125 model features.

### Group 1 — Daily Base Features (22)

- pm25
- lat
- long
- temperature_avg
- temperature_min
- temperature_max
- humidity_avg
- humidity_min
- humidity_max
- pressure_avg
- pressure_min
- pressure_max
- wind_speed_avg
- wind_speed_max
- rainfall
- sunshine_duration
- wind_direction_10m_dominant
- hotspot_count_2km
- hotspot_count_20km
- co_mean_kgkg
- co_9h_max_kgkg
- aod550_mean

### Group 2 — Calendar and Cyclic Features (16)

- year
- year_index
- month
- day
- day_of_week
- day_of_year
- week_of_year
- quarter
- dow_sin
- dow_cos
- month_sin
- month_cos
- doy_sin
- doy_cos
- wind_direction_10m_dominant_sin
- wind_direction_10m_dominant_cos

### Group 3 — Daily Range Features (3)

- temperature_range
- humidity_range
- pressure_range

### Group 4 — PM2.5 Historical Features (14)

- pm25_lag_1
- pm25_lag_2
- pm25_lag_3
- pm25_lag_7
- pm25_lag_14
- pm25_roll_mean_3d
- pm25_roll_std_3d
- pm25_roll_mean_7d
- pm25_roll_std_7d
- pm25_roll_min_7d
- pm25_roll_max_7d
- pm25_roll_mean_14d
- pm25_diff_1d
- pm25_diff_3d

### Group 5 — Weather Historical Features (24)

For each of:

- temperature_avg
- humidity_avg
- pressure_avg
- wind_speed_avg

The following derived features exist:

- lag_1
- lag_3
- lag_7
- roll_mean_3d
- roll_mean_7d
- diff_1d

### Group 6 — Rainfall Features (9)

- rainfall_lag_1
- rainfall_lag_3
- rainfall_lag_7
- rainfall_roll_sum_3d
- rainfall_roll_sum_7d
- rainfall_roll_sum_14d
- rain_event
- rain_days_7d
- log1p_rainfall

### Group 7 — Hotspot Features (18)

For hotspot_count_2km and hotspot_count_20km:

- lag_1
- lag_3
- lag_7
- roll_sum_3d
- roll_sum_7d
- diff_1d

Additional features:

- hotspot_present_2km
- hotspot_present_20km
- hotspot_present_2km_days_7d
- hotspot_present_20km_days_7d
- log1p_hotspot_count_2km
- log1p_hotspot_count_20km

### Group 8 — CAMS Features (19)

CO mean:

- co_mean_kgkg_lag_1
- co_mean_kgkg_lag_3
- co_mean_kgkg_lag_7
- co_mean_kgkg_roll_mean_3d
- co_mean_kgkg_roll_mean_7d
- co_mean_kgkg_diff_1d

CO 9-hour maximum:

- co_9h_max_kgkg_lag_1
- co_9h_max_kgkg_lag_3
- co_9h_max_kgkg_lag_7
- co_9h_max_kgkg_roll_mean_3d
- co_9h_max_kgkg_roll_mean_7d

AOD:

- aod550_mean_lag_1
- aod550_mean_lag_3
- aod550_mean_lag_7
- aod550_mean_roll_mean_3d
- aod550_mean_roll_mean_7d

Missingness indicators:

- co_mean_kgkg_missing
- co_9h_max_kgkg_missing
- aod550_mean_missing

Expected total: 125 features.

Validate every feature name against the actual manifest and dataset.

Do not silently substitute, rename, remove, or add model features.

### Feature Registry Requirements

Create a machine-readable registry containing:

- feature_name
- manifest_group
- physical_variable_family
- feature_type
- source_variable
- transformation
- lag_days
- rolling_window_days
- units
- static_or_dynamic
- continuous_or_discrete
- circular_representation
- missingness_indicator
- operational_availability
- feature_lineage
- supported_model_architectures

Each of the 125 features must have exactly one primary physical variable family.

---

## 7. FEATURE SEMANTICS AND IMPUTATION

Feature suffixes:

- lag_n: exactly n calendar days before the current observation.
- roll_mean_Nd: rolling mean over N calendar days.
- roll_sum_Nd: rolling sum over N calendar days.
- diff_Nd: current value minus the value N calendar days earlier.
- sin/cos: cyclic representation.
- log1p: natural logarithm of 1+x.

Rolling windows include the current observation date.

CO variables use kg/kg.

Wind direction must be treated as circular data.

Missingness flags equal 1 when the corresponding source value is missing.

Zero rainfall and zero hotspot counts are valid observations, not missing values.

Existing imputation policy:

- No interpolation.
- Selected weather variables may be forward-filled for up to 3 days.
- co_mean_kgkg may be forward-filled for up to 1 day.
- Forward fill must remain within the same station and segment.
- PM2.5, rainfall, hotspot counts, CO 9-hour maximum, and AOD are not forward-filled.

Expected observed imputation counts provided by the dataset owner:

- temperature_avg: 52
- temperature_min: 367
- temperature_max: 315

Treat these as expectations to verify, not independently verified results.

Do not introduce additional imputation during model-independent statistical analysis by default.

For downstream model experiments, use architecture-specific and training-fitted missing-data handling.

---

## 8. SCIENTIFIC AND LEAKAGE CONSTRAINTS

These constraints are mandatory.

### 8.1 Station Boundary

Never calculate lags, rolling statistics, temporal differences, or sequence windows across unrelated stations.

Respect segment boundaries and exact calendar-day alignment.

Do not compress irregular observations by dropping missing dates and then treating adjacent rows as adjacent days.

### 8.2 Forecast Origin

Define date t as the forecast origin after the required daily observations for date t have become available.

The forecasting task is:

Historical information available at origin t → PM2.5 at t+1 through t+7.

Current-day features are valid only if their underlying observations are available when the prediction is issued.

Historical reanalysis data must not automatically be treated as operationally available.

Create a point-in-time feature availability registry.

Distinguish:

- Observed historical covariates
- Known future calendar variables
- Static geographical variables
- Potentially delayed external observations
- Operational forecast covariates
- Variables with unknown publication latency

Explicitly distinguish retrospective forecasting from operationally realistic forecasting.

### 8.3 Temporal Split

Use common temporal cutoffs across all stations.

Default main development EDA period:

2017-01-01 through 2023-12-31.

Final development validation:

2024-01-01 through 2024-12-31.

Locked final test period:

2025-01-01 through 2025-12-31.

Expanding-window cross-validation:

- Fold 1: train 2017–2020, validate 2021.
- Fold 2: train 2017–2021, validate 2022.
- Fold 3: train 2017–2022, validate 2023.
- Fold 4: train 2017–2023, validate 2024.

### 8.4 Target Boundary

For a training sample with forecast horizon h:

origin_date + h days must not exceed train_end.

For multi-output forecasting, all seven target dates must satisfy the training boundary.

Validation origins must not precede the model's training information cutoff.

Validation target dates must belong to the corresponding validation period.

Historical context from the training period may be used by validation samples when available at the forecast origin.

Use the same validation origin and label policy for all comparable models.

### 8.5 Holdout Protection

Do not use 2025 observations or labels for:

- Feature ranking
- Feature selection
- Correlation analysis
- Threshold selection
- Graph estimation
- Missing-value strategy selection
- Normalization fitting
- Hyperparameter tuning
- Model selection
- Ablation studies

Restrict holdout access during this task to structural validation that cannot influence research decisions.

Do not execute final test evaluation.

### 8.6 Fold-specific Processing

All data-driven operations used in cross-validation must be fitted independently within each training fold.

This includes:

- Feature selection
- Scaling
- Imputation
- Clustering
- Seasonal normalization
- Correlation-based graph construction
- Feature thresholds

Development EDA results must not be reused to select features for earlier validation folds unless the feature set was predefined independently.

### 8.7 Scientific Interpretation

Never interpret correlation, Mutual Information, SHAP values, or feature importance as proof of causality.

Distinguish:

- Statistical association
- Conditional association
- Model attribution
- Incremental predictive utility
- Physical hypotheses

---

# IMPLEMENTATION PHASES

## PHASE 0 — DATASET VALIDATION AND LEAKAGE AUDIT

Inspect the repository and existing dataset-generation code before implementation.

Validate:

1. Dataset schema and dimensions.
2. Required feature names.
3. Date range and chronological order.
4. Duplicate station-date and site-date keys.
5. Station and site cardinality.
6. Segment continuity and semantics.
7. Coordinate validity and coordinate changes.
8. Target alignment for all seven horizons.
9. Target availability flags.
10. Exact calendar-day lag semantics.
11. Rolling-window semantics and minimum periods.
12. Difference features.
13. Imputation flags.
14. Forward-fill boundaries and duration.
15. Feature whitelist.
16. Prohibited target-derived input columns.

Recompute engineered features and compare them against stored values.

Use exact date joins or calendar-aligned reindexing.

Recover rolling minimum-period rules from existing generation code or documentation.

Do not invent unknown generation semantics.

Classify findings as:

- FATAL
- WARNING
- INFORMATION

Fatal findings must block dependent phases.

Never silently repair or overwrite source data.

Required outputs:

- dataset_validation.json
- validation_issues.parquet
- feature_registry.json
- feature_availability_registry.csv
- temporal_split_summary.csv
- feature_lineage.json

---

## PHASE 1 — EXPLORATORY DATA ANALYSIS

### 1.1 Station Coverage

Analyze:

- Observation counts per station.
- Observation counts per calendar date.
- Monthly and yearly coverage.
- First and last observation per station.
- Missing dates.
- Station coverage heatmaps.
- Continuous segment lengths.
- Target availability per horizon.
- Eligible history lengths.

Distinguish missing station observations from stations that may not have been operational.

If operation metadata is unavailable, explicitly label first-to-last observation spans as coverage proxies.

### 1.2 Missingness Analysis

Analyze:

- Missing rate per feature.
- Missing rate per station.
- Missing rate per year and month.
- Missingness co-occurrence.
- Consecutive missing-value run lengths.
- Original versus imputed observations.
- Missingness association with future PM2.5.
- Differences in target availability across stations.

Investigate whether missingness indicators encode changes in data sources or calendar periods.

Do not claim that missingness is MCAR, MAR, or MNAR without sufficient evidence.

Avoid complete-case deletion across all 125 features.

Use pairwise-valid observations where appropriate.

### 1.3 Distribution Analysis

Calculate:

- Count
- Mean
- Median
- Standard deviation
- Minimum
- Maximum
- Quantiles
- IQR
- Skewness
- Zero ratio
- Unique value count

Apply physically informed validity checks.

Do not automatically remove extreme PM2.5 observations.

Analyze zero-inflated rainfall and hotspot features using:

- Event presence
- Positive-value magnitude
- Event frequency
- Conditional distributions

Required outputs:

- station_coverage.parquet
- station_timeline.csv
- missingness_summary.parquet
- missingness_cooccurrence.parquet
- feature_distribution.csv
- target_availability.csv
- imputation_summary.csv
- EDA figures

---

## PHASE 2 — STATISTICAL FEATURE–TARGET RELATIONSHIP

Analyze all 125 model features against all seven forecast targets.

Expected feature–horizon combinations:

125 × 7 = 875 per method and applicable analysis scope.

### 2.1 Statistical Methods

Implement:

- Pearson correlation.
- Spearman rank correlation.
- Mutual Information.
- Partial correlation or residual correlation.
- Conditional distribution analysis.
- Binned feature-response curves.

Use Pearson for linear dependence.

Use Spearman for monotonic dependence.

Use Mutual Information for general statistical dependency.

MI is unsigned and must not be interpreted as a signed correlation.

Identify continuous, discrete, binary, ordinal, and circular variables appropriately.

For circular wind direction, analyze the sine/cosine representation jointly or use appropriate circular-linear methods.

Do not rely exclusively on ordinary correlation with raw wind angles.

### 2.2 Analysis Scopes

Calculate relationships at four levels.

A. Pooled analysis

Combine valid observations from all stations.

B. Station-wise analysis

Calculate relationships independently for each canonical station series.

C. Within-station analysis

Control for station-specific baseline differences using appropriate centering or fixed-effect adjustment.

D. Between-station analysis

Analyze static geographical variables and station-level summaries separately.

Do not apply within-station centering to static features and interpret the resulting constants as meaningful relationships.

Investigate potential Simpson's paradox and aggregation bias.

### 2.3 Station-level Aggregation

Report:

- Median signed correlation.
- Median absolute correlation.
- IQR.
- Sign consistency.
- Number of eligible stations.
- Number of valid observations.
- Missingness coverage.
- Station-balanced summaries.

Default minimum observations:

- Correlation: 100 valid paired observations.
- Mutual Information: 300 valid paired observations.

Make these thresholds configurable.

Report constant features and insufficient samples explicitly.

Do not substitute zero for undefined relationships.

### 2.4 Incremental Information

Investigate whether each feature provides information beyond:

- Current PM2.5
- Historical PM2.5
- Calendar and seasonality
- Station-specific baselines

Implement residual correlation using training-fitted nuisance models.

Use chronological out-of-fold residuals for flexible residualization models.

Optional advanced methods:

- Conditional Mutual Information.
- Conditional independence analysis.
- Granger predictive tests with stationarity and model-assumption checks.

Do not interpret Granger predictive relationships as proof of physical causation.

### 2.5 Uncertainty

If significance testing is performed:

- Account for temporal autocorrelation.
- Preserve relevant cross-station dependence.
- Use appropriate date-block resampling.
- Apply multiple-comparison correction such as FDR.
- Report uncertainty intervals and sample counts.

Do not use naive independent-observation p-values as the primary evidence.

Required outputs:

- feature_target_relationship.parquet
- station_feature_relationship.parquet
- within_station_relationship.parquet
- between_station_relationship.parquet
- residual_relationship.parquet
- feature_horizon_rankings.csv
- Pearson feature–horizon heatmaps
- Spearman feature–horizon heatmaps
- MI feature–horizon heatmaps
- Station-wise relationship boxplots

---

## PHASE 3 — FEATURE REDUNDANCY ANALYSIS

Investigate redundancy among all 125 features.

There are 7,750 unique feature pairs.

### 3.1 Feature–Feature Relationships

Calculate:

- Pearson correlation matrix.
- Spearman correlation matrix.
- Pairwise valid observation counts.
- Optional nonlinear dependency analysis for selected pairs.

Analyze pooled and within-station correlations where appropriate.

### 3.2 Hierarchical Clustering

Use correlation-based dissimilarity:

distance(i,j) = 1 - abs(Spearman(i,j))

Use average or complete linkage.

Do not use Ward linkage without verifying its distance assumptions.

Default redundancy thresholds:

- 0.90
- 0.95

Treat thresholds as configurable screening criteria.

Handle constant features and undefined correlations explicitly.

### 3.3 Deterministic Dependencies

Investigate:

- year and year_index.
- temperature_min/max/range.
- humidity_min/max/range.
- pressure_min/max/range.
- Overlapping PM2.5 rolling statistics.
- Raw rainfall and log1p rainfall.
- Rainfall and rain_event.
- Hotspot count and hotspot presence.
- Nested 2 km and 20 km hotspot radii.
- CO mean and CO 9-hour maximum.
- Calendar and cyclic representations.
- Wind direction and sine/cosine representations.

Preserve feature lineage.

Treat cyclic sine/cosine pairs as atomic representation groups.

### 3.4 Recommendations

Recommend candidate representative features using:

- Information redundancy
- Missingness
- Physical interpretation
- Temporal stability
- Operational availability
- Predictive evidence when available

Never automatically remove features solely because correlation exceeds a threshold.

Required outputs:

- pearson_matrix.parquet
- spearman_matrix.parquet
- correlation_sample_counts.parquet
- redundancy_clusters.csv
- deterministic_dependencies.csv
- redundancy_recommendations.csv
- Clustered correlation heatmaps
- Hierarchical clustering dendrograms

---

## PHASE 4 — TEMPORAL RELATIONSHIP ANALYSIS

This phase is essential for multi-horizon forecasting and sequential model input design.

### 4.1 ACF and PACF

Analyze PM2.5 and selected original dynamic variables.

Calculate:

- Autocorrelation Function (ACF).
- Partial Autocorrelation Function (PACF).

Perform analysis independently within valid station segments.

Default maximum lag:

90 days.

Optional extended seasonal analysis:

365 days.

Respect estimator-specific sample-length requirements.

Do not join unrelated station sequences.

Report median and IQR across eligible stations and segments.

Document segment aggregation and weighting rules.

### 4.2 Feature–Lag–Horizon Analysis

Analyze:

Relationship(X[j,s,t-k], PM2.5[s,t+h])

Where:

- j = feature
- s = station
- t = forecast origin
- k = historical lag
- h = forecast horizon

Default historical lags:

0 through 30 calendar days.

Forecast horizons:

1 through 7 days.

Optional extended lags:

60, 90, 180, and 365 days.

Calculate:

- Lagged Pearson correlation.
- Lagged Spearman correlation.
- Lagged Mutual Information.

Prioritize original dynamic variables rather than repeatedly lagging engineered lag features.

Require exact date alignment.

Report valid sample counts for every feature–lag–horizon combination.

### 4.3 Seasonality-adjusted Analysis

Compare:

- Raw time series.
- Seasonal-anomaly series.
- Detrended series when appropriate.
- Prewhitened feature–target pairs where practical.

Fit climatology and seasonal baselines using training-period observations only.

Determine whether relationships are primarily driven by shared seasonal cycles.

### 4.4 Lookback Window Recommendations

Evaluate candidate lookbacks:

- 7 days
- 14 days
- 30 days
- 60 days
- 90 days
- 180 days

For each lookback and horizon, report:

- Eligible samples.
- Eligible stations.
- Missing-value coverage.
- Continuous sequence availability.
- Data reduction relative to shorter lookbacks.

Treat ACF, PACF, and CCF as hypothesis-generating evidence rather than direct proof of the optimal model context length.

Required outputs:

- acf_results.parquet
- pacf_results.parquet
- feature_lag_horizon.parquet
- seasonal_anomaly_relationship.parquet
- lookback_coverage.csv
- lookback_candidates.json
- ACF/PACF figures
- Feature–lag–horizon heatmaps

---

## PHASE 5 — SPATIAL RELATIONSHIP ANALYSIS

Prepare evidence and graph structures for GNN and spatiotemporal models.

### 5.1 Spatial Node Registry

Determine the canonical spatial node identifier.

Inspect station relocation and coordinate changes.

Do not assume that the same station identifier always represents an unchanged physical location.

Export a consistent node ordering.

### 5.2 Geographical Relationships

Calculate:

- Haversine distance between nodes.
- Pairwise geographical bearings.
- Nearest neighbors.
- Station density.
- Distance distribution.

### 5.3 Statistical Relationships

For each station pair, calculate:

- Same-day PM2.5 Pearson correlation.
- Same-day PM2.5 Spearman correlation.
- Number of overlapping valid dates.
- Seasonality-adjusted anomaly correlation.
- Lagged directed correlations for lags 1–7 days.

Default minimum overlap:

365 valid calendar dates.

Make the threshold configurable.

Never align station observations using row positions.

### 5.4 Spatial Autocorrelation

Implement where feasible:

- Global Moran's I.
- Local spatial autocorrelation.
- Distance-decay relationships.
- Spatial relationship stability across seasons.

Use a documented spatial weights definition.

### 5.5 Wind-directed Relationships

Investigate how:

- Wind speed
- Wind direction
- Station distance
- Relative bearing

May inform transport-related graph edges.

Convert meteorological wind-from direction into wind-to direction.

Implement a configurable directional weight using distance decay and wind alignment.

For example:

weight(i,j,t) = distance_decay(i,j) × max(0, cos(bearing(i,j) - wind_to(i,t)))

Use wind speed as an optional additional factor.

Clearly document that daily wind summaries and station-to-station bearings are simplified transport proxies, not a complete physical dispersion model.

### 5.6 Graph Candidates

Generate:

- Self-loop-only graph.
- Distance-radius graph.
- K-nearest-neighbor graph.
- Correlation graph.
- Seasonal correlation graph.
- Wind-directed dynamic graph.
- Hybrid graph.

Default candidate KNN values:

3, 5, 10.

Default candidate distance radii:

25, 50, 100, 200 km.

Default candidate correlation thresholds:

0.3, 0.5, 0.7.

Treat these as configurable candidate settings rather than proven optimal values.

Fit data-dependent graph structures from training-fold observations only.

Use explicit node availability masks for missing observations.

Required outputs:

- node_registry.csv
- distance_matrix.parquet
- station_bearing_matrix.parquet
- station_pair_overlap.parquet
- station_correlation_matrix.parquet
- anomaly_correlation_matrix.parquet
- station_lag_relationship.parquet
- graph_candidates/
- graph_metadata.json
- Distance-decay figures
- Spatial correlation figures
- Graph visualization figures

Export graph candidates with:

- node_id
- node_order
- edge_index
- edge_weight
- graph_type
- graph_parameters
- training_period
- temporal_availability_masks

Ensure downstream compatibility with PyTorch Geometric or equivalent GNN libraries.

---

## PHASE 6 — FEATURE RELATIONSHIP STABILITY

Investigate relationship changes across:

- Monitoring stations.
- Calendar years.
- Months.
- Seasons.
- Geographic regions when valid metadata exists.
- Pollution regimes.
- Forecast horizons.

Do not invent station-type or regional metadata.

Define pollution regimes using training-derived quantiles of current PM2.5.

Suggested quantiles:

Q25, Q75, Q90.

Document seasonal definitions and their regional limitations.

Calculate:

- Median relationship strength.
- IQR.
- Sign consistency.
- Feature ranking changes.
- Spearman rank agreement.
- Top-k feature overlap.
- Horizon sensitivity.
- Missingness sensitivity.

Compare common-station subsets across years where practical.

Distinguish changes in relationships from changes in station coverage.

Required outputs:

- feature_stability.parquet
- yearly_relationship.parquet
- seasonal_relationship.parquet
- regime_relationship.parquet
- station_stability.csv
- Feature stability heatmaps
- Year-wise feature ranking figures

---

## PHASE 7 — FEATURE INTERACTION ANALYSIS

Investigate physically motivated feature interactions.

Primary candidate pairs:

1. Temperature × Humidity.
2. Humidity × Rainfall.
3. Wind Speed × Wind Direction.
4. Wind Speed × Hotspot Count 20 km.
5. Hotspot Count 2 km × Hotspot Count 20 km.
6. AOD × Humidity.
7. AOD × CO.
8. Pressure × Wind Speed.
9. PM2.5 History × Rainfall.
10. PM2.5 History × Wind Speed.

Implement:

- Two-dimensional binned response heatmaps.
- Conditional correlations.
- Conditional target distributions.
- Sample count overlays.
- Coverage analysis.

Fit bin boundaries using training data.

Use quantile-based or physically meaningful bins.

Mark or suppress sparse cells.

Analyze forecast horizons independently.

Do not present conditional association as proof of interaction effects or causality.

After baseline model training, optionally implement:

- SHAP interaction values.
- Two-dimensional Accumulated Local Effects (ALE).

Prefer a controlled set of physically motivated interactions rather than exhaustive analysis of every feature pair.

Required outputs:

- feature_interactions.parquet
- interaction_cell_counts.parquet
- interaction_summary.csv
- Interaction heatmaps
- Conditional response figures

---

## PHASE 8 — PREDICTIVE UTILITY ANALYSIS

This phase must be independently executable.

Model-independent analysis must not require training every downstream architecture.

### 8.1 Physical Feature Families

Assign all 125 features into the following mutually exclusive primary groups:

- G01: PM2.5 History
- G02: Calendar and Seasonality
- G03: Geography
- G04: Temperature
- G05: Humidity
- G06: Atmospheric Pressure
- G07: Wind
- G08: Rainfall
- G09: Sunshine Duration
- G10: Hotspot 2 km
- G11: Hotspot 20 km
- G12: CO
- G13: AOD

Include all engineered descendants and related missingness flags in their respective source-variable families.

For example, removing AOD must also remove its lags, rolling features, and missingness indicator.

### 8.2 Baseline Models

Implement:

B00 — Persistence Forecast

Predict all future horizons using the latest available PM2.5 observation.

B01 — LightGBM

Train direct multi-horizon forecasting models using one estimator per horizon.

B02 — GRU

Implement an optional global multi-output sequence model.

GRU samples must preserve station and segment boundaries.

Do not share recurrent hidden states across unrelated stations or independent sequences.

Use training-fitted scaling and explicit missingness handling.

### 8.3 Forward Feature Addition

Compare:

- PM2.5 current value only.
- PM2.5 historical information.
- PM2.5 + Calendar.
- PM2.5 + Weather.
- PM2.5 + Hotspots.
- PM2.5 + CAMS.
- Raw Dynamic Features + Calendar + Geography.
- Full 125 Features.
- Redundancy-reduced Feature Set.

Optionally implement cumulative feature addition.

Document the order because incremental benefits may depend on the groups already included.

### 8.4 Backward Group Ablation

Starting from the full compatible feature set, remove one physical feature family at a time.

Retrain the model for each ablation.

Do not simply replace removed features with zeros.

Calculate:

Delta MAE(g,h) = MAE(without group g, horizon h) - MAE(full model, horizon h)

Positive Delta MAE means removing the group worsened performance.

Negative Delta MAE means the ablated configuration performed better.

Do not interpret either result without considering uncertainty and interactions with other features.

### 8.5 Experimental Fairness

Use:

- Identical validation periods.
- Matched forecast origins.
- Matched target observations.
- Comparable tuning budgets.
- Consistent missingness and label eligibility policies.
- Reproducible random seeds.

Report coverage separately if models require different lookback lengths.

Compare model accuracy on a common evaluation subset, and report native-coverage performance separately.

### 8.6 Evaluation Metrics

Calculate:

- MAE.
- RMSE.
- Mean Bias.
- Micro MAE.
- Macro MAE.
- Per-station MAE.
- Per-station RMSE.
- Per-horizon metrics.
- Skill relative to persistence.

Define Micro and Macro aggregation explicitly.

Where feasible, estimate paired confidence intervals using date-block bootstrap that preserves relevant cross-station dependence.

### 8.7 Model Explainability

Implement:

- TreeSHAP per forecast horizon.
- Mean absolute SHAP values.
- Grouped SHAP importance.
- SHAP dependence plots.
- Selected SHAP interaction values.
- Grouped permutation importance.
- Time-aware block permutation importance.
- Optional ALE.

Document how SHAP values are aggregated.

Distinguish the sum of absolute individual SHAP values from the absolute sum of grouped SHAP contributions.

Do not randomly permute observations across unrelated stations and dates as the default time-series permutation method.

Do not use SHAP importance alone for automatic feature elimination.

Required outputs:

- validation_predictions.parquet
- baseline_metrics.parquet
- ablation_metrics.parquet
- ablation_delta.csv
- horizon_feature_importance.parquet
- grouped_feature_importance.parquet
- uncertainty_intervals.parquet
- Horizon-wise performance figures
- Grouped ablation figures
- SHAP figures

---

## PHASE 9 — ARCHITECTURE-SPECIFIC FEATURE SET DESIGN

Generate machine-readable candidate feature sets.

### FS00 — PM2.5 Only

Purpose:

Autoregressive and persistence baselines.

### FS01 — PM2.5 + Calendar

Purpose:

Autoregressive models with seasonal information.

### FS02 — Raw Dynamic Features

Purpose:

Sequential architectures that learn temporal representations directly.

### FS03 — Raw Dynamic + Calendar + Geography

Purpose:

Multivariate global forecasting models.

### FS04 — Full 125 Features

Purpose:

Full engineered tabular baseline.

### FS05 — Redundancy-reduced Features

Purpose:

Investigate whether reducing overlapping information improves efficiency or generalization.

### FS06 — Horizon-specific Features

Purpose:

Allow different inputs for Day 1 through Day 7.

Selections must be fold-specific when evaluated through cross-validation.

### FS07 — Spatial Node Features + Graph

Purpose:

GNN and STGNN architectures.

### FS08 — Sequential Features + Missing Masks

Purpose:

LSTM, GRU, TCN, Transformer, TFT, and Mamba.

Additional masks must be explicitly documented as extensions outside the original 125-feature manifest.

### FS09 — Forecast-informed Features

Purpose:

Future experiments using operational weather or atmospheric forecasts available at forecast origin.

Do not fabricate future covariates that are unavailable in the current dataset.

### Architecture Recommendations

#### Tree-based Models

Prioritize:

- Lag features
- Rolling statistics
- Differences
- Nonlinear interactions
- Missingness handling
- Static geographical variables

#### Sequential Deep Learning

Prioritize:

- Raw dynamic variables
- Temporal context
- Historical covariates
- Missingness masks
- Candidate context lengths

Treat engineered lags and rolling features as optional experimental additions.

#### Time Series Foundation Models

Distinguish:

- Target history
- Historical covariates
- Known future covariates
- Static covariates

Check the actual supported input contract of each chosen model checkpoint.

Document zero-shot versus fine-tuned experiments.

Investigate potential pretraining data contamination when relevant.

#### GNN

Provide:

- Spatial node registry
- Node feature tensors
- Graph candidates
- Temporal alignment
- Node availability masks
- Edge availability rules

Prepare data in an appropriate time-aligned spatial structure.

Do not construct GNN inputs by treating concatenated station rows as one sequence.

#### Mamba

Prioritize:

- Raw temporal sequences
- Long-range context
- Context-length sensitivity
- Feature-channel ablation
- Seasonal dependency

Do not assume that longer context necessarily improves forecasting accuracy.

#### Aurora

Treat Aurora as a separate atmospheric-grid forecasting architecture.

The current daily station CSV is not a complete Aurora input dataset.

Use the station dataset for:

- Ground truth evaluation.
- Grid-to-station mapping experiments.
- Statistical downscaling.
- Bias correction.
- Residual correction.

Do not attempt unsupported direct training of Aurora using the 125 station-level tabular features.

Do not fabricate Aurora forecasts.

### Feature Set Output Requirements

Each feature set must include:

- Feature set identifier.
- Feature names.
- Feature roles.
- Data types.
- Required preprocessing.
- Missing-data policy.
- Historical context requirement.
- Supported architectures.
- Inclusion/exclusion rationale.
- Evidence references.
- Selection period.
- Selection status.

Selection status must distinguish:

- PREDEFINED
- EDA_DERIVED
- PREDICTIVELY_VALIDATED
- NOT_YET_VALIDATED

Required outputs:

- feature_sets.json
- architecture_feature_mapping.json
- feature_selection_evidence.csv
- model_input_contracts.md

---

## 9. IMPLEMENTATION ARCHITECTURE

Inspect the existing repository first.

Reuse existing data loaders, feature-generation utilities, configurations, and model-training conventions.

Do not unnecessarily refactor unrelated modules.

Implement modular Python code.

Suggested directory structure:

```text
feature_analysis/
    configs/
        default.yaml
        quick.yaml
        standard.yaml
        full.yaml
    src/
        cli.py
        data_loader.py
        feature_registry.py
        validation.py
        temporal_split.py
        coverage.py
        missingness.py
        distribution.py
        statistical.py
        redundancy.py
        temporal.py
        spatial.py
        stability.py
        interaction.py
        predictive.py
        feature_sets.py
        plotting.py
        reporting.py
    tests/
        fixtures/
        test_validation.py
        test_temporal.py
        test_leakage.py
        test_statistical.py
        test_spatial.py
        test_feature_sets.py
    notebooks/
        feature_analysis_summary.ipynb
    outputs/
        validation/
        eda/
        statistical/
        redundancy/
        temporal/
        spatial/
        stability/
        interactions/
        predictive/
        feature_sets/
        figures/
        reports/
    README.md
```

Adapt the structure to the existing repository when necessary.

Use notebooks only for exploration and presentation.

The core research pipeline must be executable without notebooks.

Preferred libraries:

- pandas or Polars
- NumPy
- SciPy
- scikit-learn
- statsmodels
- PyArrow
- matplotlib
- seaborn
- LightGBM
- SHAP
- PyTorch
- PyTorch Geometric where required
- gcsfs where required

Inspect installed versions and existing dependency management.

Avoid unnecessary dependencies.

---

## 10. COMPUTATIONAL BUDGET

Implement three execution profiles.

### QUICK

- Dataset validation.
- Feature registry.
- Core EDA.
- Pooled Pearson and Spearman correlation.
- Deterministic MI subsampling.
- Basic temporal analysis.
- Core figures.
- Synthetic-data tests.

### STANDARD

- Complete model-independent analysis.
- Station-wise relationships.
- Redundancy analysis.
- Temporal analysis.
- Spatial analysis.
- Stability analysis.
- Interaction analysis.
- Preliminary feature recommendations.

### FULL

- All standard analyses.
- Extended temporal lags.
- Expanding-window predictive evaluation.
- LightGBM baseline.
- Optional GRU baseline.
- Grouped feature ablation.
- Explainability.
- Uncertainty analysis.
- Final development research report.

Control computational cost using:

- Configurable sample sizes.
- Reproducible stratified subsampling.
- Configurable station subsets.
- Parallel workers.
- Cached intermediate artifacts.
- Dataset fingerprints.
- Configuration hashes.
- Resume support.

Record subsampling strategy and effective sample counts.

Avoid repeatedly loading the full CSV.

Do not perform expensive model downloads, paid cloud jobs, or GPU training without explicit authorization.

---

## 11. OUTPUT DATA CONTRACT

Every relationship result must contain sufficient metadata for reproducibility.

Recommended common fields:

- analysis_id
- feature
- feature_group
- method
- scope
- station_id
- horizon
- lag_days
- score
- n_samples
- n_stations
- coverage
- period_start
- period_end
- fold_id
- estimator_parameters
- random_seed
- status

Where applicable, include:

- confidence_interval_lower
- confidence_interval_upper
- missing_rate
- sign_consistency
- graph_parameters
- feature_set_id

Use null values for unavailable metrics.

Do not encode unavailable or undefined statistics as zero.

Export large machine-readable tables as Parquet.

Export compact summaries as CSV or JSON.

---

## 12. VISUALIZATION REQUIREMENTS

Create research-quality figures.

Required visualizations:

1. Dataset coverage timeline.
2. Station-date coverage heatmap.
3. Feature missingness heatmap.
4. Target availability by forecast horizon.
5. Feature distribution plots.
6. Pearson feature–target heatmap.
7. Spearman feature–target heatmap.
8. Mutual Information feature–target heatmap.
9. Station-wise relationship boxplots.
10. Clustered feature–feature correlation matrix.
11. Feature redundancy dendrogram.
12. ACF and PACF plots.
13. Feature–lag–horizon heatmaps.
14. Lookback eligibility figures.
15. Spatial correlation matrix.
16. Correlation versus distance plots.
17. Candidate graph visualizations.
18. Seasonal relationship heatmaps.
19. Feature ranking stability figures.
20. Feature interaction heatmaps.
21. Baseline performance by horizon.
22. Grouped feature ablation figures.
23. SHAP importance by horizon.

For large matrices, create both full machine-readable outputs and readable grouped figures.

Every figure must include:

- Title.
- Axis labels.
- Units where applicable.
- Analysis period.
- Analysis scope.
- Forecast horizon when relevant.
- Valid sample counts or coverage information where appropriate.
- Color legend.
- Synthetic-data labeling when applicable.

Export PNG at 300 DPI and SVG or PDF where practical.

Never create simulated numerical findings that could be mistaken for actual research results.

---

## 13. RESEARCH REPORT REQUIREMENTS

Generate:

- research_report.md
- research_report.html
- executive_summary.md
- presentation_summary.md

The full report must contain:

1. Executive summary.
2. Research objectives.
3. Dataset description.
4. Dataset validation findings.
5. Feature registry and data lineage.
6. Coverage and missingness analysis.
7. Statistical feature relationships.
8. Nonlinear dependencies.
9. Feature redundancy.
10. Temporal relationships.
11. Spatial relationships.
12. Relationship stability.
13. Feature interaction.
14. Predictive utility.
15. Architecture-specific recommendations.
16. Data availability constraints.
17. Threats to validity.
18. Research limitations.
19. Reproducibility information.
20. References.

The presentation summary must provide concise, slide-ready content:

- What was analyzed?
- Why was each method selected?
- What were the main findings?
- How do findings affect model design?
- What are the limitations?

Include references to actual generated figures and tables.

Do not invent academic citations.

Use verified papers, official documentation, or established statistical references.

Clearly distinguish verified findings, proposed hypotheses, unexecuted experiments, and unresolved issues.

---

## 14. TESTING REQUIREMENTS

Implement unit and integration tests.

Create synthetic datasets containing:

- Multiple stations.
- Multiple segments.
- Missing dates.
- Missing feature values.
- Duplicate dates.
- Constant features.
- Known linear relationships.
- Known nonlinear relationships.
- Known lag dependencies.
- Station-specific baseline differences.
- Spatially related station series.
- Deliberately injected temporal leakage.

Required tests:

1. Schema validation.
2. Feature whitelist validation.
3. Duplicate station-date detection.
4. Exact calendar-day lag calculations.
5. No station boundary crossing.
6. No segment boundary crossing.
7. Rolling-window alignment.
8. Target alignment for all seven horizons.
9. Target availability validation.
10. Train/validation boundary protection.
11. Locked holdout protection.
12. Missing-value handling.
13. Constant feature handling.
14. MI discrete feature configuration.
15. Synthetic nonlinear relationship detection.
16. Within-station versus pooled analysis.
17. Haversine distance correctness.
18. Wind-direction conversion and wraparound.
19. Spatial pairwise date alignment.
20. Fold-specific graph construction.
21. Deterministic feature grouping.
22. Grouped ablation descendant removal.
23. Common evaluation sample matching.
24. Chronological sequence construction.
25. Random seed reproducibility.
26. Output schema validation.
27. Cache and resume behavior.

Do not treat synthetic fixture results as real research findings.

All core tests must pass before running full analyses.

---

## 15. CLI REQUIREMENTS

Provide commands equivalent to the following.

Validation:

```bash
python -m feature_analysis.src.cli validate \
  --config feature_analysis/configs/default.yaml
```

Quick execution:

```bash
python -m feature_analysis.src.cli run \
  --profile quick
```

Model-independent analysis:

```bash
python -m feature_analysis.src.cli run \
  --profile standard \
  --phases all-independent
```

Individual analysis:

```bash
python -m feature_analysis.src.cli run \
  --phases statistical,redundancy,temporal
```

Predictive experiments:

```bash
python -m feature_analysis.src.cli run \
  --profile full \
  --phases predictive,feature_sets,report
```

Tests:

```bash
pytest feature_analysis/tests -q
```

Adapt commands to the actual repository layout.

Support configuration overrides for:

- Dataset URI
- Manifest URI
- Output directory
- Development periods
- Temporal folds
- Random seed
- Minimum sample counts
- Lag ranges
- Lookback windows
- Graph parameters
- Worker count
- Model-training budget
- Resume behavior

---

## 16. IMPLEMENTATION MILESTONES

### M1 — Foundation

Implement:

- Repository inspection.
- Dataset loading.
- Manifest validation.
- Feature registry.
- Leakage audit.
- Temporal split utilities.
- Synthetic fixtures.

### M2 — Exploratory Analysis

Implement:

- Coverage analysis.
- Missingness analysis.
- Distribution analysis.
- Data quality report.

### M3 — Statistical and Redundancy Analysis

Implement:

- Pearson.
- Spearman.
- Mutual Information.
- Station-wise analysis.
- Within-station analysis.
- Feature clustering.
- Deterministic dependency analysis.

### M4 — Temporal Analysis

Implement:

- ACF.
- PACF.
- Lagged CCF.
- Lagged MI.
- Seasonal anomaly analysis.
- Lookback eligibility.

### M5 — Spatial and Stability Analysis

Implement:

- Spatial relationships.
- Candidate graphs.
- Relationship stability.
- Feature interactions.

### M6 — Predictive Utility

Implement:

- Persistence baseline.
- LightGBM baseline.
- Optional GRU baseline.
- Feature addition.
- Grouped ablation.
- SHAP.
- Performance comparison.

### M7 — Final Deliverables

Implement:

- Architecture-specific feature sets.
- Research report.
- Presentation summary.
- Reproducibility documentation.
- Final test suite.

Complete milestones in dependency order.

Do not start computationally expensive experiments before validation succeeds.

---

## 17. ACCEPTANCE CRITERIA

The task is accepted when:

- All 125 model features have an auditable registry.
- All seven forecast horizons are supported.
- Station and segment boundaries are respected.
- Lag and target calculations use exact calendar dates.
- Dataset validation detects deliberate leakage.
- The 2025 holdout remains locked.
- Statistical analysis supports pooled and station-wise relationships.
- Within-station and between-station relationships are distinguished.
- Missingness and coverage accompany relationship results.
- Feature redundancy candidates are documented.
- Temporal analysis supports lookback recommendations.
- Spatial analysis exports reproducible graph candidates.
- Relationship stability and interaction analyses are implemented.
- Predictive utility analysis is independently executable.
- Architecture-specific feature sets are exported.
- Research reports reference actual artifacts.
- Synthetic and real results are clearly distinguished.
- Core unit and integration tests pass.
- The pipeline is reproducible.

If some analyses cannot be executed because of data access or computational constraints, explicitly identify them as incomplete.

Do not claim that an unexecuted experiment has passed.

---

## 18. FINAL EXECUTION INSTRUCTIONS

First:

1. Inspect the repository.
2. Locate the dataset manifest.
3. Locate dataset-generation code.
4. Inspect the available computing environment.
5. Identify reusable components.
6. Identify unknown dataset semantics.
7. Produce a concise implementation plan.

Then proceed with implementation immediately.

Do not stop after producing a plan.

Implement and test the pipeline incrementally.

Run the quick profile first.

Run broader analyses when data access and computational resources permit.

Keep expensive predictive experiments separately configurable.

Do not unlock the 2025 final holdout.

At completion, return:

- Implementation summary.
- Files created.
- Files modified.
- Validation findings.
- Test results.
- Execution commands.
- Actual generated artifacts.
- Completed analysis phases.
- Incomplete analysis phases.
- Computational limitations.
- Unresolved dataset semantics.
- Preliminary feature recommendations supported by evidence.
- Recommended next research steps.

The final deliverable must be a working research pipeline, not merely a collection of proposed methods.
