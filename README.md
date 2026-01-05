# Graph AML Models Demo (Streamlit)

This repo is a deployable Streamlit app with 3 tabs:
- Models: load 6 models (GCN, GAT, XGBoost, and +Node2Vec variants), view metrics, compare models with visualizations.
- EDA: lightweight EDA on a hosted dataset (or a sample).
- Dataset: a live stream-like viewer that simulates real-time arrival of rows from a hosted file.

## How to run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Hosting the dataset
You can host the dataset on:
- GitHub (raw file URL), or
- OSF (public direct download URL)

Put the download URL into `artifacts/dataset_sources.json` (or paste it in the UI).

Recommended formats: `.parquet` (best), `.csv` (ok).

## Hosting model artifacts
The app expects a `artifacts/models_manifest.json` that points to:
- model artifact URL (xgboost JSON or torch checkpoint)
- metrics JSON URL (confusion matrix, ROC/PR curves, headline KPIs)
- optional: feature schema URL

You can host these in GitHub Releases, OSF, Hugging Face, or any public URL.

If you do not want remote downloads, you can also place artifacts directly under `artifacts/local/`
and set `"artifact_url": "local://artifacts/local/<file>"`.

## Notes about free hosting limits
Free hosts are CPU-only and memory constrained. This app is designed to:
- avoid loading the full dataset in memory
- stream chunks using DuckDB
- cache downloads on disk
