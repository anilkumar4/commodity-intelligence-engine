# Commodity Intelligence Engine (CIE) — Technical Architecture

**Document ID:** `CIE-TECH-004`  
**Version:** 1.0  
**Date:** 6 December 2026  

---

## 1. Selected Technology Stack (Stage A MVP)

| Layer | Selected Technology | Version / Constraint | Justification |
|---|---|---|---|
| **Language & Tooling** | Python + `uv` | Python 3.11+ | Reproducible lockfile (`uv.lock`), fast env management, ML ecosystem |
| **Data Processing** | `polars` + `pandas` + `pyarrow` | Parquet v2 | Fast vectorized time-series & `join_asof` point-in-time alignment |
| **Analytical Store** | `duckdb` + local Parquet | File-backed | Zero-ops SQL analytics over raw/normalized/feature Parquet partitions |
| **Transactional Ledger** | `sqlite` (WAL) or PostgreSQL 16 via `sqlalchemy` + `alembic` | Schema-migrated | Strict foreign keys, append-only forecast ledger, audit trail |
| **Quantitative / ML** | `statsmodels`, `scikit-learn`, `lightgbm`, `shap` | Pinned seeds | ARIMA/SARIMAX, ElasticNet, LightGBM Quantile + Vol-Normalized ACI |
| **API Layer** | `fastapi` + `pydantic` v2 + `uvicorn` | OpenAPI 3.1 | Typed read-only research contracts, strict input/output validation |
| **Frontend UI** | `streamlit` + `plotly` | Multi-page app | Rapid interactive candlestick/fan charts, scorecards, data health |
| **Quality & Testing** | `pytest`, `ruff`, `mypy` | CI-ready | Unit, integration, data-contract, and temporal leakage suites |
| **Containerization** | `Docker` & `Docker Compose` | Optional Stage A | Deterministic local packaging |

---

## 2. Logical Data Model (Entity-Relationship Diagram)

```mermaid
erDiagram
    DATA_SOURCE ||--o{ INGESTION_RUN : triggers
    DATA_SOURCE ||--o{ DATA_QUALITY_ISSUE : logs
    INSTRUMENT ||--o{ CONTRACT : defines
    CONTRACT ||--o{ MARKET_OBSERVATION : records
    DATA_SOURCE ||--o{ MARKET_OBSERVATION : supplies
    DATA_SOURCE ||--o{ MACRO_OBSERVATION : supplies
    INSTRUMENT ||--o{ POLICY_REGIME : governs
    MODEL_VERSION ||--o{ EXPERIMENT_RUN : evaluates
    MODEL_VERSION ||--o{ FORECAST : generates
    INSTRUMENT ||--o{ FORECAST : targets
    INGESTION_RUN ||--o{ FORECAST : snapshot_lineage
    FORECAST ||--o| FORECAST_OUTCOME : scores

    DATA_SOURCE {
        string source_id PK
        string provider_name
        string access_method
        boolean allow_ml_training
        boolean allow_commercial_display
        boolean allow_redistribution
        string expected_cadence
    }
    INSTRUMENT {
        string instrument_id PK
        string commodity
        string venue
        string symbol
        string quote_unit
        int lot_size_grams
        string currency
        string roll_rule_version
    }
    CONTRACT {
        string contract_id PK
        string instrument_id FK
        string expiry_code
        date expiry_date
        date tender_start_date
        date roll_effective_date
    }
    MARKET_OBSERVATION {
        string obs_id PK
        string contract_id FK
        date session_date
        float open
        float high
        float low
        float close
        float settlement
        int volume
        int open_interest
        string quality_flag
        timestamp ingested_at_utc
    }
    MACRO_OBSERVATION {
        string macro_id PK
        string series_id
        date observation_date
        timestamp published_at_utc
        string vintage_id
        float value
        string source_id FK
    }
    POLICY_REGIME {
        string regime_id PK
        string commodity
        date effective_from
        date effective_to
        float bcd_pct
        float aidc_pct
        float igst_pct
        string notification_ref
    }
    MODEL_VERSION {
        string model_version_id PK
        string engine_plugin_id
        string model_family
        string target_horizon_td
        string feature_version
        string git_commit
        date train_cutoff_date
        string approval_state
        string artefact_path
    }
    FORECAST {
        string forecast_id PK
        timestamp created_at_utc
        timestamp as_of_utc
        string instrument_id FK
        int horizon_td
        date target_date
        float ref_price
        float pred_log_ret_p50
        float pred_log_ret_p10
        float pred_log_ret_p90
        float pred_price_p10
        float pred_price_p50
        float pred_price_p90
        string model_version_id FK
        string engine_role
        string data_quality_flag
        json top_drivers_json
        string status
    }
    FORECAST_OUTCOME {
        string forecast_id PK
        timestamp scored_at_utc
        float actual_price
        float actual_log_ret
        float abs_err
        float sq_err
        float pinball_loss_mean
        boolean covered_80pct
    }
```

---

## 3. Storage & Partitioning Architecture

```text
data/
├── raw/                          # Immutable source payloads (never edited in-place)
│   ├── mcx_bhavcopy/yyyy=YYYY/mm=MM/
│   ├── comex_eod/yyyy=YYYY/
│   ├── alpha_fx/
│   ├── us_treasury_yields/
│   ├── frb_h10/
│   ├── frb_g17/
│   ├── bls_macro/
│   ├── cftc_cot/
│   └── world_bank/
├── normalized/                   # Canonical Parquet tables (UTC + explicit units)
│   ├── market_observations.parquet
│   ├── macro_observations.parquet
│   ├── fx_observations.parquet
│   └── policy_regimes.parquet
├── features/                     # Versioned point-in-time feature matrices
│   └── feature_set=v1/instrument=MCX_GOLD/
├── artefacts/                    # Pickled/ONNX/LightGBM models + conformal calibrators
│   └── model_version=<uuid>/
└── db/
    └── cie_ledger.db             # SQLite (WAL) / PostgreSQL metadata & immutable ledger
```

---

## 4. Point-in-Time & Timezone Architecture

Every feature row at MCX EOD decision time $T_{\text{as\_of}}$ (`18:25 UTC` / `23:55 IST` on MCX trading days) enforces:
1. **Strict Temporal Filter:** `macro.published_at_utc <= T_as_of`.
   - **CFTC COT Rule:** Tuesday snapshot date `D` has `published_at_utc = Friday(D) 20:30 UTC` (15:30 ET). It is **invisible** on Wednesday, Thursday, and Friday prior to US release; it first becomes eligible for **Monday's MCX forecast** (or late Friday night if strictly after 20:30 UTC, safer to gate to next MCX session!).
   - **BLS CPI / Employment Rule:** Monthly period `YYYY-MM` has `published_at_utc` set to the exact official BLS release timestamp (`13:30 UTC` / `08:30 ET` on release day), never month-end.
   - **COMEX Settlement vs. MCX Close:** Because COMEX Gold daily settlement (`13:30 ET` = `18:30 UTC` winter / `17:30 UTC` summer) occurs near or right after MCX close (`23:30/23:55 IST` = `18:00/18:25 UTC`), any COMEX same-day settlement published *after* MCX close **must be lagged by 1 trading day** (`t-1`) for MCX next-day predictions, avoiding same-day look-ahead leakage!
2. **Staleness Tracking:** Every carried-forward macro/fundamental feature stores `feature_age_days = (T_as_of.date - published_at_utc.date)`.

---

## 5. FastAPI Read-Only Contracts (`v1`)

| Method & Path | Query / Path Params | Response Summary |
|---|---|---|
| `GET /v1/health` | — | Service status, DB connectivity, git SHA |
| `GET /v1/instruments` | — | List of configured instruments (`MCX:GOLD`, `MCX:SILVER`), units, active front contract, roll dates |
| `GET /v1/market-data/{instrument_id}` | `start_date`, `end_date` | Roll-adjusted continuous series, raw front contract, and separately labelled `calculated_comex_inr_parity` |
| `GET /v1/forecasts/latest` | `instrument_id`, `horizon_td` | Latest forecast (`P10`, `P50`, `P90`, `ref_price`, `target_date`, `model_version_id`, `data_quality_flag`, `top_drivers`) |
| `GET /v1/forecasts/{forecast_id}` | `forecast_id` | Immutable snapshot + prior snapshot comparison + `ForecastOutcome` if matured |
| `GET /v1/scorecard` | `instrument_id`, `horizon_td`, `model_version_id`, `mode=walk_forward|live` | `MAE`, `RMSE`, `MASE`, `Pinball Loss`, `80% Coverage`, `Mean Width`, `n_samples`, baseline & shadow-engine tournament comparison |
| `GET /v1/engines` | `instrument_id`, `horizon_td` | Registered `ForecastEngine` plugins, active `CHAMPION` + `SHADOW` challengers, supported capabilities |
| `GET /v1/data-health` | — | Per-source status (`OK/DEGRADED/FAILED`), `allow_ml_training`, `latest_obs_date`, `last_success_utc`, `open_issues` |
| `GET /v1/diagnostics` | — | System diagnostics: config/SPI integrity, SQLite WAL & triggers, DuckDB/Parquet readability, masked key status, open defect count |
| `GET /v1/defects` | — | Unresolved `DATA_QUALITY_ISSUE` defects (`resolved_at_utc IS NULL`) |

---

## 6. Reliability, Security & Observability Controls

- **Idempotency:** Upserts keyed by `(contract_id, session_date)` and `(series_id, observation_date, vintage_id)` ensure reruns never duplicate data.
- **Immutability Enforcement:** SQLite `BEFORE UPDATE` / `BEFORE DELETE` trigger (or PostgreSQL permission/trigger) prevents overwriting `pred_*`, `as_of_utc`, or `model_version_id` on `FORECAST` rows; only `status` transition (`PENDING -> SCORED | INVALIDATED`) is permitted.
- **Structured Logging:** JSON logs (`structlog`) per pipeline run recording `run_id`, `source_id`, `rows_in`, `rows_rejected`, `duration_ms`, and `quality_flag`.
- **Credential Hygiene:** `.env` excluded in `.gitignore`; Pydantic `SecretStr` masks secrets in logs and exception traces.

---

## 7. Supporting Relational Ledger Table Specifications

| Table | Key Columns & Types | Constraints / Governance |
|---|---|---|
| `INGESTION_RUN` | `run_id (PK)`, `source_id (FK)`, `started_at_utc`, `finished_at_utc`, `status (SUCCESS/PARTIAL/FAILED)`, `rows_in`, `rows_upserted`, `raw_path`, `error_detail` | Indexed by `(source_id, started_at_utc)` |
| `DATA_QUALITY_ISSUE` | `issue_id (PK)`, `run_id (FK)`, `source_id (FK)`, `session_date`, `rule_code`, `severity (WARN/DEGRADE/BLOCK)`, `detail`, `resolved_at_utc` | Propagates active blockers to `/v1/data-health` |
| `EXPERIMENT_RUN` | `exp_id (PK)`, `instrument_id`, `horizon_td`, `model_version_id (FK)`, `feature_version`, `git_commit`, `seed`, `train_start`, `holdout_start`, `holdout_end`, `metrics_json`, `passed_gate (BOOL)` | Reproducible via CLI `cie backtest --exp-id` |
| `AUDIT_LOG` | `audit_id (PK)`, `occurred_at_utc`, `actor`, `action (PROMOTE/ROLLBACK/POLICY_EDIT/BACKFILL)`, `entity_id`, `payload_json` | Append-only |

---

## 8. API JSON Contract Examples & Error Semantics

### `GET /v1/forecasts/latest?instrument_id=MCX:GOLD:FRONT_CONTINUOUS&horizon_td=5` (`200 OK`)
```json
{
  "forecast_id": "fc_20261206_mcxgold_5d_v1",
  "as_of_utc": "2026-12-06T18:25:00Z",
  "instrument": {"id": "MCX:GOLD:FRONT_CONTINUOUS", "venue": "MCX", "unit": "INR/10g", "active_contract": "GOLD05FEB27"},
  "horizon_td": 5,
  "target_date": "2026-12-11",
  "ref_price": 78450.0,
  "prediction": {"p10_ret": -0.0182, "p50_ret": 0.0041, "p90_ret": 0.0265, "p10_price": 77035.0, "p50_price": 78772.0, "p90_price": 80557.0, "nominal_coverage": 0.80},
  "model_version_id": "lgbm_conformal_v1.0",
  "data_quality_flag": "OK",
  "explanation": {"method": "TreeSHAP (correlation, not causation)", "top_drivers": [{"feature": "tips_10y_chg_5d", "contribution": 0.0021}]}
}
```

### Error Contracts
- `404 Not Found`: Unknown `instrument_id` or `forecast_id`.
- `422 Unprocessable Entity`: Invalid `horizon_td` (must be `1`, `5`, or `20`).
- `503 Service Unavailable`: `{"code": "FORECAST_BLOCKED", "reason": "MCX_PRIMARY_STALE", "last_valid_forecast_id": "..."}` when `QualityStatus == BLOCKED`.

---

## 9. Backup & Recovery Strategy (Stage A)
- **Ledger DB (`cie_ledger.db`):** Automated daily SQLite `.backup` hot-snapshot before each EOD run, retaining 30 daily snapshots (`backups/db/`).
- **Raw & Normalized Parquet:** Immutable write-once files; deterministic rebuild of `normalized/` and `features/` directly from `raw/` via CLI `cie rebuild-store`.
- **Draw.io Visual Diagram:** [03-technical-data-flow-erd.drawio](file:///c:/Users/ANIL/Downloads/Antigravity-Play/CommodityPredictionEngine/docs/diagrams/03-technical-data-flow-erd.drawio)
