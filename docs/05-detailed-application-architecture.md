# Commodity Intelligence Engine (CIE) — Detailed Application Architecture

**Document ID:** `CIE-APP-005`  
**Version:** 1.0  
**Date:** 6 December 2026  
**Note:** Architectural blueprint only; no application source code has been generated.

---

## 1. Proposed Package & Module Layout (Blueprint)

```text
CommodityPredictionEngine/
├── pyproject.toml                   # uv dependency & ruff/mypy/pytest config
├── Dockerfile                       # Container runtime for API/UI/Scheduler
├── docker-compose.yml               # Local multi-service compose stack
├── .github/workflows/ci.yml         # CI pipeline (ruff, mypy, pytest tiers, build)
├── .env.example                     # API keys (SmartAPI, Databento, AlphaVantage, BLS)
├── migrations/                      # Alembic DB schema & SQLite trigger migrations
├── config/
│   ├── sources.yaml                 # Source definitions & licensing flags
│   ├── instruments.yaml             # MCX GOLD/SILVER specs, units, roll offsets
│   ├── calendars.yaml               # MCX & US trading holidays/session close UTC
│   ├── policy_regimes.yaml          # Time-stamped India BCD + AIDC + IGST rates
│   └── engines.yaml                 # Registered ForecastEngine plugins (CHAMPION + SHADOW)
├── src/cie/
│   ├── config.py                    # CIESettings (Pydantic) & YAML loaders
│   ├── logging_config.py            # Structlog JSONL, trace_id contextvars & secret redaction
│   ├── domain/                      # Pure domain models, enums, unit converters
│   │   ├── errors.py                # Typed CIEError hierarchy
│   │   ├── models.py                # Instrument, Contract, Forecast, QualityStatus
│   │   ├── units.py                 # Troy oz <-> gram/10g/kg exact conversions
│   │   └── calendar.py              # Trading-day arithmetic (IST/ET/UTC + DST)
│   ├── adapters/                    # Source-specific ingestion connectors
│   │   ├── base.py                  # SourceAdapter protocol + license check
│   │   ├── mcx_bhavcopy.py          # MCXBhavcopyAdapter & AngelSmartAPIAdapter
│   │   └── macro_feeds.py           # AlphaFX, Databento, Treasury, FRB H.10/G.17, BLS, CFTC, WB
│   ├── ingestion/
│   │   ├── raw_store.py             # Immutable raw Parquet writer & DuckDB queries
│   │   └── quality_gate.py          # Anomaly detection & Block/Degrade evaluator
│   ├── observability/
│   │   ├── tracing.py               # traced_step timing spans & error telemetry
│   │   ├── retry.py                 # retry_transient backoff & dead-letter quarantine
│   │   └── diagnostics.py           # run_diagnostics (cie doctor / /v1/diagnostics)
│   ├── engine/                      # Pluggable Forecast Engine Core (SPI + Registry)
│   │   ├── spi.py                   # ForecastEngine Protocol, EngineCapabilities, EngineOutput
│   │   ├── registry.py              # Plugin loader (config) + Champion/Shadow resolver
│   │   ├── conformal.py             # Shared Volatility-Normalized ACI interval wrapper
│   │   └── plugins/
│   │       ├── baselines.py         # RandomWalkEngine (B0), DriftEngine (B1), SarimaxEngine (B2)
│   │       ├── elastic_net.py       # ElasticNetEngine (M1)
│   │       ├── lightgbm_quantile.py # LightGBMQuantileEngine (M2) + TreeSHAP
│   │       ├── ensemble.py          # EnsembleCombinerEngine (wraps >=2 registered plugins)
│   │       └── external_http.py     # Optional Stage B+ remote/GPU engine adapter
│   ├── quant/
│   │   ├── roll_engine.py           # Deterministic front-month roll & return chaining
│   │   ├── parity_engine.py         # COMEX * USD/INR * PolicyRegime parity calc
│   │   ├── features.py              # Versioned PIT feature builder (v1, 30 features)
│   │   └── walk_forward.py          # Expanding-window CV (20d purge) over ANY ForecastEngine
│   ├── ledger/
│   │   ├── repository.py            # SQLAlchemy append-only Forecast Ledger & defect tracking
│   │   ├── inference_service.py     # Champion + Shadow tournament runner & gate checks
│   │   └── scoring_service.py       # Matured forecast auto-scorer (all roles)
│   ├── api/
│   │   └── main.py                  # FastAPI read-only app + X-Trace-ID middleware + /v1/*
│   ├── ui/
│   │   └── app.py                   # Streamlit 4-screen research workbench
│   └── cli.py                       # Typer CLI: ingest, build-features, backtest, predict, score, doctor, defects
└── tests/
    ├── conftest.py                  # Shared synthetic deterministic fixtures
    ├── unit/test_domain_and_quant.py
    ├── integration/
    │   ├── test_ledger_and_api.py
    │   └── test_observability_and_defects.py
    ├── ml_leakage/test_temporal_leakage.py
    └── e2e/test_pluggable_engine_and_pipeline.py
```

---

## 2. Core Component Responsibilities & Design Patterns

### 2.1 License-Gated Source Adapter Pattern (`adapters/base.py`)
- Every adapter declares a `DataSourcePolicy`:
  - `allow_ml_training: bool`
  - `allow_commercial_display: bool`
  - `allow_redistribution: bool`
  - `max_requests_per_min: int`
- **Hard Guardrail:** `FeaturePipeline` checks `DataSourcePolicy.allow_ml_training == True` for every upstream series before building a training or inference matrix. Any series marked `False` (e.g., if an evaluation-only benchmark were ever loaded) raises a `LicensingPolicyError`.

### 2.2 Deterministic Roll & Return-Chaining Engine (`quant/roll_engine.py`)
- Input: Daily observations across multiple expiry contracts (`GOLD` monthly, `SILVER` bimonthly).
- Logic:
  1. For each MCX trading date $t$, identify the **active front contract** $C_t$ whose `roll_effective_date > t`, where `roll_effective_date = tender_start_date - 2 trading days` (= `expiry_date - 5 trading days`, strictly prior to the 3-day staggered tender window).
  2. Never mix prices across two contract codes in one return calculation:
     $$r_t = \ln\left(\frac{P(C_t, t)}{P(C_t, t-1)}\right)$$
  3. Build a **backward-adjusted continuous price index** solely for visual overlay/charting, while keeping **true forward within-contract returns** as the exact ML target and scoring truth!

### 2.3 India Import-Parity & Duty Engine (`quant/parity_engine.py`)
- Resolves `PolicyRegime` at `session_date` $t$ (`2024-07-23..2026-05-12` = 6% duty + 3% IGST; `>= 2026-05-13` = 15% duty + 3% IGST).
- Computes:
  - `parity_inr`: Theoretical landed INR price per 10g (Gold) or 1kg (Silver).
  - `domestic_basis_pct`: `(MCX_settlement - parity_inr) / parity_inr`.
- **Why this matters:** When CBIC alters customs duty overnight, `domestic_basis_pct` immediately reflects the exact structural jump rather than polluting return features with unexplained price gaps.

### 2.4 Data Quality & Forecast Gate State Machine (`ingestion/quality_gate.py`)

```mermaid
stateDiagram-v2
    [*] --> OK: All primary & macro inputs fresh
    OK --> DEGRADED: Secondary macro/COMEX/FX lagged <= 2 trading days
    OK --> BLOCKED: Primary MCX stale > 0d after cutoff OR roll/OHLC invariant failure
    DEGRADED --> BLOCKED: Secondary stale > 5 trading days OR primary failure
    BLOCKED --> OK: Clean backfill verified & re-validated
    DEGRADED --> OK: Lagged feed catches up
```

- **Policy Actions:**
  - `OK`: Generate forecast normally (`data_quality_flag = "OK"`).
  - `DEGRADED`: Generate forecast with explicit warning banner and list of lagged inputs (`data_quality_flag = "DEGRADED"`), carrying forward last published value with `age_days` preserved.
  - `BLOCKED`: **Abort model inference**; write a `BLOCKED` audit record explaining missing/corrupt inputs; UI displays latest valid prior forecast clearly marked stale alongside the blocker reason.

### 2.5 Volatility-Normalized Adaptive Conformal Calibrator (`engine/conformal.py`)
- Raw quantile models (`LightGBM quantile alpha=0.10, 0.90`) frequently under-cover out-of-sample, and overlapping 5d/20d return windows violate i.i.d. exchangeability.
- **Calibration mechanism (Stage 2 Finalized):**
  1. On a rolling trailing calibration window of $W = 250$ out-of-sample validation forecasts, compute volatility-normalized non-conformity scores using realized 20-day volatility $\hat{\sigma}_{20d, i}$:
     $$s_i = \frac{\max(\hat{q}_{0.10}(x_i) - y_i,\; y_i - \hat{q}_{0.90}(x_i),\; 0)}{\max(\hat{\sigma}_{20d, i},\; \epsilon)}$$
  2. Apply **Adaptive Conformal Inference (ACI)** quantile tracking ($\alpha_{t+1} = \alpha_t + \gamma(\alpha - \text{err}_t)$, $\gamma = 0.05$) to compute the adaptive multiplier $\hat{Q}_t$.
  3. Adjust live prediction intervals: $[\hat{q}_{0.10} - \hat{Q}_t \cdot \hat{\sigma}_{20d,t},\; \hat{q}_{0.90} + \hat{Q}_t \cdot \hat{\sigma}_{20d,t}]$.
  4. For `EnsembleCombinerEngine`, combine constituent **point (`P50`) forecasts first**, then apply `ConformalCalibrator` **post-combination** on ensemble residuals (never average raw constituent quantiles).
  5. Report both **nominal level (80%)** and **realized rolling coverage** on the Scorecard.

### 2.6 Pluggable Forecasting Engine SPI & Shadow Tournament (`cie/engine/`)
To guarantee that CIE can continuously adopt superior forecasting algorithms without touching ingestion, ledger, API, or UI layers:

1. **`ForecastEngine` Protocol (`engine/spi.py`):**
   - `engine_id: str`, `version: str`, `capabilities: EngineCapabilities` (`supports_quantiles`, `supports_explanations`, `required_feature_version`)
   - `fit(train_df: FeatureFrame, target_col: str, horizon_td: int, config: dict) -> EngineArtefact`
   - `predict(feature_row: FeatureFrame, artefact: EngineArtefact) -> EngineOutput` (`p10_ret`, `p50_ret`, `p90_ret`, `dir_prob_up`, `metadata`)
   - `explain(feature_row: FeatureFrame, artefact: EngineArtefact) -> list[DriverAttribution]`
2. **Engine Registry & Config (`config/engines.yaml` + `engine/registry.py`):**
   - Resolves plugins by `engine_plugin_id` (supporting internal plugins, Python `importlib.metadata` entry points, or an `ExternalHTTPForecastEngine` wrapper for future GPU/DL services).
   - Wraps any non-calibrated engine with the shared `ConformalCalibrator` (`engine/conformal.py`) so every plugged-in engine undergoes identical empirical interval calibration.
3. **Champion + Shadow Challenger Tournament (`ledger/inference_service.py`):**
   - Daily inference executes **1 `CHAMPION`** + **all configured `SHADOW` challengers** (including `RandomWalkEngine`) on the exact same `as_of_utc` feature snapshot.
   - All outputs enter the immutable `FORECAST` table tagged by `engine_role` (`CHAMPION | SHADOW | BASELINE`) and are scored identically upon maturity.
   - **Pluggable `EnsembleCombinerEngine`:** Combines outputs of ≥2 registered engines (equal-weight, inverse-MSE, or OOF Ridge) and is promoted only when it beats its best constituent engine out-of-sample.

### 2.7 Model Promotion & Rollback Gate (`ledger/repository.py`)
- Model lifecycle states: `EXPERIMENTAL -> SHADOW -> CHAMPION -> RETIRED`.
- Only **one** `CHAMPION` engine version per `(instrument_id, horizon_td)` drives the primary Overview Dashboard card; `SHADOW` challengers appear side-by-side on the Scorecard.
- Promotion requires passing the automated walk-forward & holdout gate (`MASE < 1.0`, zero leakage tests, calibrated coverage within tolerance) and writing an `AuditLog` entry. Rollback flips `approval_state` pointer without touching historical `Forecast` rows.

---

## 3. Source-Specific Block / Degrade Policy Matrix

| Source | Criticality | `OK` Threshold | `DEGRADED` Threshold (Warn + Carry-Forward) | `BLOCKED` Condition |
|---|---|---|---|---|
| **MCX Bullion (`GOLD`/`SILVER`)** | **Primary** | Present for current MCX trading day | Never carry-forward target price | Missing > 0 MCX trading days after close cutoff, OR `low > high`, OR roll discontinuity |
| **COMEX `GC`/`SI` EOD** | **High** | Lag ≤ 1 trading day (accounting for US/India clock) | Lag 2 trading days (US holiday mismatch) | Lag > 3 trading days or negative settlement |
| **USD/INR FX** | **High** | Lag ≤ 1 business day | Lag 2–3 days (Mumbai bank holiday) | Lag > 5 business days |
| **US Treasury Yields / TIPS** | **Medium** | Lag ≤ 1 US business day | Lag 2–4 days | Lag > 7 days |
| **CFTC COT / BLS / FRB G.17 / World Bank** | **Contextual** | Within cadence + expected lag | Delayed ≤ 1 cadence cycle | Delayed > 2 full cadence cycles (flag feature drift) |

---

## 4. Concurrency, Exception Hierarchy & Diagram

- **Process Concurrency (Stage A):** Ingestion/training/scoring CLI executes as a single writer to DuckDB/Parquet, while FastAPI opens DuckDB in **`read_only=True`** mode and SQLite in **`WAL` mode** (`busy_timeout=5000ms`), preventing lock contention while Streamlit serves queries.
- **Typed Exception Hierarchy (`domain/errors.py`):** `CIEError` → `LicensingPolicyError` (hard stop on `allow_ml_training=False`), `TemporalLeakageError` (hard stop on `published_at_utc > as_of_utc`), `DataQualityBlockedError` (triggers `BLOCKED` audit record), `SourceAdapterTransientError` (triggers exponential backoff retries).
- **Draw.io Visual Diagram:** [04-detailed-application-architecture.drawio](file:///c:/Users/ANIL/Downloads/Antigravity-Play/CommodityPredictionEngine/docs/diagrams/04-detailed-application-architecture.drawio)
