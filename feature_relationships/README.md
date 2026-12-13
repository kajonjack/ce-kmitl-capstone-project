# Feature Relationships for Air4Thai PM2.5 Dataset

Exploratory feature-to-feature and feature-to-target correlation analysis for the daily station dataset in Google Cloud Storage.

Run these commands from the main repository root in PowerShell:

```powershell
cd feature_relationships
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
New-Item -ItemType Directory -Force data | Out-Null
gcloud storage cp gs://ce-kmitl-capstone-project-data-bucket/air4thai-v1/dataset/all_stations_daily.csv data/all_stations_daily.csv
.\.venv\Scripts\python.exe analyze_features.py --input data/all_stations_daily.csv --output reports
```

The dataset is intentionally excluded from Git because it is large and is already stored in GCS.

The analysis writes Pearson and Spearman feature correlation matrices, ranked feature pairs, and associations between available features and the future PM2.5 targets `target_pm25_t1` through `target_pm25_t7`.

## Interpretation

Identifiers, dates, segment IDs, availability flags, and future target columns are excluded from the feature-to-feature matrices. Future PM2.5 labels are used only as targets in the separate association report. Correlations in this station-day panel can reflect seasonality, station differences, and lagged variables; they do not establish causation or model importance.

Set `--min-periods` to require more pairwise complete observations before a correlation is reported.
