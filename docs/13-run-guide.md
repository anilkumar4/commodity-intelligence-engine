# Commodity Intelligence Engine (CIE) — Run Guide

**Document ID:** `CIE-RUN-013`  
**Version:** 1.0  
**Date:** 6 December 2026  

---

## 1. Prerequisites & First-Time Installation (Windows PowerShell)

1. Ensure **Python 3.11+** (tested on **Python 3.13.5**) is installed.
2. Create and activate the project virtual environment, then install dependencies:

```powershell
cd C:\Users\ANIL\Downloads\Antigravity-Play\CommodityPredictionEngine
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

3. *(Optional)* Copy `.env.example` to `.env` if you plan to fetch live APIs:

```powershell
Copy-Item .env.example .env
```

4. Initialize the SQLite WAL ledger and immutability triggers:

```powershell
cie db init
cie doctor
```

---

## 2. Quickstart: Offline Synthetic Demo Mode (No API Keys Needed)

Run the complete end-to-end research pipeline locally using deterministic synthetic data (`MCX:GOLD`, `MCX:SILVER`, COMEX parity, USD/INR, US yields, CFTC COT, FRB, and BLS):

```powershell
# 1. Seed 420 trading days of normalized data & initialize ledger
cie demo-seed --days 420

# 2. Build point-in-time feature_set=v1 Parquet files (30 features)
cie build-features

# 3. Run purged walk-forward backtest + 24m holdout on LightGBM + ACI
cie backtest --engine lgbm_quantile_m2 --instrument MCX:GOLD:FRONT_CONTINUOUS --horizon 5 --seed 42
cie backtest --engine lgbm_quantile_m2 --instrument MCX:SILVER:FRONT_CONTINUOUS --horizon 5 --seed 42

# 4. Emit today's Champion + Shadow + Baseline tournament forecasts
cie predict

# 5. Verify system health & immutability triggers
cie doctor
```

---

## 3. Launching the API & 4-Screen Research UI

Open **two PowerShell terminals** with `.venv` activated:

**Terminal 1 — FastAPI Read-Only Service (`127.0.0.1:8000`):**
```powershell
.\.venv\Scripts\Activate.ps1
uvicorn cie.api.main:app --host 127.0.0.1 --port 8000
```

**Terminal 2 — Streamlit 4-Screen Workbench (`127.0.0.1:8501`):**
```powershell
.\.venv\Scripts\Activate.ps1
streamlit run src/cie/ui/app.py --server.port 8501
```

Open `http://127.0.0.1:8501` in your browser:
- **1. Overview Dashboard:** `1D / 5D / 20D` forecast cards (`P50` + Nominal `80%` Interval), `Observed MCX` vs. `Calculated COMEX-INR Parity`, shaded forecast fan chart, and Top Drivers.
- **2. Forecast Detail & Drivers:** Forecast ID, Git SHA, Snapshot Diff vs. prior day, and correlation attribution disclaimer.
- **3. Model Scorecard & Ledger:** Walk-forward holdout vs. Live Champion/Shadow/Random-Walk tournament metrics + CSV export.
- **4. Data & Pipeline Health:** Source licensing tags, ingestion runs, quality alerts, `GET /v1/diagnostics` checks, and `GET /v1/defects` open defect list.

*(Or run both services via Docker Compose: `docker compose up --build`.)*

---

## 4. Running with Live Stage-A Sources & Daily Schedule

1. Fill keys in `.env` (`ALPHAVANTAGE_API_KEY`, `DATABENTO_API_KEY`, `BLS_API_KEY`, optional `ANGEL_SMARTAPI_KEY`). Public-domain feeds (**U.S. Treasury XML**, **FRB H.10/G.17**, **CFTC COT `72hh-3qpy`**, **World Bank Pink Sheet**) run without keys.
2. Backfill downloaded MCX Bhavcopy CSV files directly into the immutable `data/raw/` archive:
   ```powershell
   cie ingest --backfill-file .\path\to\mcx_bhavcopy.csv --source-id mcx_bhavcopy
   ```
3. Run the automated daily workflow (hot SQLite backup → ingest → score matured forecasts → build PIT features → emit Champion+Shadow tournament):
   ```powershell
   cie run-daily --instruments MCX:GOLD:FRONT_CONTINUOUS,MCX:SILVER:FRONT_CONTINUOUS
   ```

---

## 5. Observability, Diagnostics, Tracing & Defect Handling

- **JSONL Logs:** All API & CLI runs write structured JSON logs (with automatic secret redaction) to `logs/cie_YYYYMMDD.jsonl`.
- **Request Tracing:** Every FastAPI response includes an `X-Trace-ID` header (or pass your own `X-Trace-ID` header) to correlate HTTP calls with `logs/cie_YYYYMMDD.jsonl`.
- **Diagnostics:** Run `cie doctor` (or `GET /v1/diagnostics`) to check YAML/plugin configs, SQLite WAL & immutability triggers, DuckDB/Parquet readability, key status, and open defects.
- **Defects & Quarantine:**
  - Defective raw payloads are quarantined under `data/quarantine/<source_id>/`.
  - List open quality/ingestion defects: `cie defects list` (or `GET /v1/defects`).
  - Clean re-ingestion auto-resolves open source defects, or resolve manually (logged to `AUDIT_LOG`): `cie defects resolve <issue_id> --note "verified backfill"`.

---

## 6. Model Lifecycle, Rebuild & Automated Verification

- **Promote / Rollback Models:**
  ```powershell
  cie model promote --model-version-id <mv_id>
  cie model rollback --instrument MCX:GOLD:FRONT_CONTINUOUS --horizon 5
  ```
- **Rebuild Store from Immutable `data/raw/`:**
  ```powershell
  cie rebuild-store
  ```
- **Run Full Quality & Test Gates (Offline):**
  ```powershell
  ruff check src tests
  mypy src
  pytest -v
  ```
