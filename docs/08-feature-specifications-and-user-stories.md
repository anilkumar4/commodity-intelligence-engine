# Commodity Intelligence Engine (CIE) — Feature Specifications & User Stories

**Document ID:** `CIE-SPEC-008`  
**Version:** 1.0  
**Date:** 6 December 2026  
**Traceability:** Derived from PRD v1.0 (`02-requirements-documentation.md`) and Stage 2 Decisions (`07-stage2-expert-and-market-review.md`)

---

## 1. Feature Specifications (`FEAT-01` – `FEAT-08`)

### `FEAT-01`: License-Gated Multi-Source Ingestion
- **Purpose:** Ingest MCX, COMEX, FX, Treasury, FRB, BLS, CFTC, and World Bank datasets idempotently while enforcing ML-training permissions in code.
- **Inputs:** `config/sources.yaml`, `.env` API keys, target date range.
- **Outputs:** Immutable raw files (`data/raw/`), normalized Parquet (`data/normalized/`), `INGESTION_RUN` rows.
- **Business Rules:**
  1. Every adapter validates `DataSourcePolicy.allow_ml_training == True` before writing training-eligible records; violation raises `LicensingPolicyError`.
  2. Retries transient HTTP errors (`429`/`5xx`) with exponential backoff (max 3 retries); respects per-source daily rate quotas (Alpha Vantage `<= 25/day`, BLS `<= 500/day`).
  3. Primary key upserts `(contract_id, session_date)` and `(series_id, observation_date, vintage_id)` guarantee zero duplicate rows on re-runs.

### `FEAT-02`: Exchange Calendar, Tender Roll & Return-Chaining Engine
- **Purpose:** Construct leakage-free continuous series for `MCX:GOLD` and `MCX:SILVER` without price-jump artefacts across contract expiries.
- **Inputs:** `config/instruments.yaml`, `config/calendars.yaml`, contract-level `MARKET_OBSERVATION`.
- **Outputs:** Active contract schedule, `roll_effective_date`, within-contract daily log returns, backward-adjusted display index.
- **Business Rules:**
  1. `roll_effective_date = tender_start_date - 2 MCX trading days` (= `expiry_date - 5 MCX trading days`), strictly prior to the 3-day staggered delivery tender period.
  2. MCX EOD cutoff switches dynamically by US DST (`18:00 UTC` / `23:30 IST` summer vs. `18:25 UTC` / `23:55 IST` winter).
  3. Forward $h$-day return targets ($h \in \{1, 5, 20\}$) use strictly within-contract or chained daily log returns—never subtracting prices of two different contract expiries.

### `FEAT-03`: India Import-Parity & Duty Regime Engine
- **Purpose:** Separate global USD price moves and FX moves from Indian customs-duty/GST shocks (`15% → 6% Jul 2024 → 15% May 2026 + 3% IGST`).
- **Inputs:** COMEX `GC`/`SI` settlement (USD/oz), `USD/INR`, `config/policy_regimes.yaml`, MCX settlement.
- **Outputs:** `CALC:COMEX_INR_PARITY` series and `domestic_basis_pct`.
- **Business Rules:**
  1. Parity is always tagged `CALCULATED_PARITY` and never stored or displayed as an exchange price.
  2. Same-day COMEX winter settlements (`18:30 UTC`) occurring after MCX winter close (`18:25 UTC`) are lagged `t-1` for next-day MCX forecasting.

### `FEAT-04`: Data Quality & Forecast Block/Degrade Gate
- **Purpose:** Prevent silent generation of forecasts from missing, stale, or corrupted inputs.
- **Inputs:** Normalized observations + expected source cadences.
- **Outputs:** `QualityStatus` (`OK` | `DEGRADED` | `BLOCKED`) + `DATA_QUALITY_ISSUE` records.
- **Business Rules:**
  1. Checks: `low <= open, close <= high`, positive settlement/OI, duplicate check, >5σ jump warning flag, staleness check.
  2. Any primary MCX staleness or OHLC/roll invariant failure sets `BLOCKED` and halts inference with a `BLOCKED` ledger/audit record.
  3. Secondary macro/COMEX lag `<= 2` trading days sets `DEGRADED` (generates forecast with explicit warning and `age_days` metadata).

### `FEAT-05`: Point-in-Time Feature Store (`feature_set = v1`)
- **Purpose:** Build deterministic, leakage-free feature vectors for training and live inference.
- **Inputs:** Normalized Parquet tables + DuckDB `ASOF JOIN`.
- **Outputs:** Versioned feature frames (`data/features/feature_set=v1/`).
- **Business Rules:**
  1. Hard filter: `published_at_utc <= as_of_utc` on every macro/FX/COT feature.
  2. CFTC Disaggregated COT (`72hh-3qpy`) Tuesday snapshots are gated to `Friday 20:30 UTC` (`15:30 ET`).
  3. Carried-forward monthly/weekly values persist `feature_age_days`.

### `FEAT-06`: Pluggable Forecasting Engine SPI & Volatility-Normalized ACI
- **Purpose:** Enable hot-swappable forecasting algorithms (`RandomWalk`, `Drift`, `Sarimax`, `ElasticNet`, `LightGBM`, `EnsembleCombiner`, future `ExternalHTTP`) evaluated fairly under shared walk-forward & conformal calibration rules.
- **Inputs:** `config/engines.yaml`, `FeatureFrame`, `WalkForwardConfig` (20d purge gap, 24m untouched holdout).
- **Outputs:** `EngineArtefact`, calibrated `P10`/`P50`/`P90` returns & INR prices, `DriverAttribution`.
- **Business Rules:**
  1. All engines implement `cie.engine.spi.ForecastEngine`.
  2. Intervals calibrated via Volatility-Normalized Adaptive Conformal Inference ($\hat{\sigma}_{20d}$ normalization, $\gamma = 0.05$).
  3. `EnsembleCombinerEngine` combines constituent **`P50`** point estimates first, then applies conformal calibration post-combination.
  4. Promotion gate requires `MASE < 1.0`, zero leakage tests, and `75%–85%` empirical 80% holdout coverage.

### `FEAT-07`: Immutable Forecast Accountability Ledger & Auto-Scorer
- **Purpose:** Record every daily `CHAMPION`, `SHADOW`, and `BASELINE` forecast immutably and score realized errors automatically upon maturity.
- **Inputs:** Daily `EngineOutput`s + matured MCX settlement/returns.
- **Outputs:** Append-only `FORECAST` rows + `FORECAST_OUTCOME` rows.
- **Business Rules:**
  1. DB triggers forbid modifying `pred_*`, `as_of_utc`, or `model_version_id` post-insert.
  2. Auto-scorer transitions `PENDING -> SCORED` when `current_mcx_date >= target_date`, computing `abs_err`, `sq_err`, `pinball_loss_mean`, and `covered_80pct`.

### `FEAT-08`: FastAPI Read Service & 4-Screen Streamlit Workbench
- **Purpose:** Expose reproducible research outputs, driver diffs, tournament scorecards, and pipeline health cleanly on `localhost`.
- **Inputs:** FastAPI `GET /v1/*` reading DuckDB (`read_only=True`) and SQLite WAL.
- **Outputs:** Interactive Overview Dashboard, Forecast Detail, Model Scorecard (with CSV export), Data Health Monitor.

---

## 2. Prioritized Epics & User Stories

| Epic | Story ID | User Story | Dependencies | Acceptance Criteria | Priority |
|---|---|---|---|---|---|
| **EP1: Core Data & Calendar** | `US-001` | As a Quant Researcher, I want MCX `GOLD` and `SILVER` contract calendars and DST close times configured so `as_of_utc` is exact year-round. | None | `calendars.yaml` handles 23:30 IST / 23:55 IST transitions + holidays (`AC-001`). | **P0** |
| **EP1** | `US-002` | As a Quant Researcher, I want roll-adjusted continuous returns built strictly 5 trading days before expiry so tender-period margins never distort targets. | `US-001` | Zero cross-contract price subtractions; unit tests pass on roll dates (`FR-FEAT-01`). | **P0** |
| **EP1** | `US-003` | As a Data Engineer, I want license-gated adapters for MCX Bhavcopy, SmartAPI, Databento `GLBX.MDP3`, Alpha Vantage `FX_DAILY`, Treasury, FRB, BLS, CFTC, and World Bank so all ML inputs are legal and idempotent. | `US-001` | Re-running ingestion produces 0 duplicates; `allow_ml_training=False` raises `LicensingPolicyError` (`DR-011`, `DR-012`). | **P0** |
| **EP1** | `US-004` | As an Analyst, I want CBIC customs-duty regimes (`15% → 6% → 15%`) and COMEX-INR parity calculated separately so policy shocks are isolated from bullion returns. | `US-003` | Parity series tagged `CALCULATED_PARITY`; parity matches manual formula (`AC-009`). | **P0** |
| **EP1** | `US-005` | As an Admin, I want automated quality checks and a `OK/DEGRADED/BLOCKED` gate so stale MCX data never silently generates forecasts. | `US-003` | Missing MCX EOD triggers `BLOCKED` + `503` API error; secondary lag triggers `DEGRADED` (`AC-003`). | **P0** |
| **EP2: PIT Features & Validation** | `US-006` | As a Quant Researcher, I want `feature_set = v1` built via DuckDB `ASOF JOIN` with strict `published_at_utc <= as_of_utc` so backtests have zero look-ahead leakage. | `US-002`, `US-004` | All `ml_leakage` tests pass across CFTC Fri lag and COMEX winter clock (`EV-001`, `FR-FEAT-03`). | **P0** |
| **EP2** | `US-007` | As a Quant Researcher, I want an expanding-window walk-forward runner (20d purge gap + 24m untouched holdout) so models are evaluated rigorously against `B0`/`B1`/`B2`. | `US-006` | Identical metrics reproduced across two runs (`AC-005`, `AC-006`). | **P0** |
| **EP3: Pluggable Engine Core** | `US-008` | As a Solution Owner, I want a `ForecastEngine` SPI and `engines.yaml` registry so I can plug in or swap superior models without editing core app code. | `US-007` | Adding a dummy/new plugin in config runs end-to-end with zero core edits (`AC-011`). | **P0** |
| **EP3** | `US-009` | As a Quant Researcher, I want `ElasticNet`, `LightGBMQuantile`, `EnsembleCombiner`, and `Volatility-Normalized ACI` implemented as SPI plugins so intervals stay ~80% calibrated across volatility regimes. | `US-008` | Holdout coverage within `75%–85%`; ensemble calibrates post-combination (`FR-ML-03`, `FR-ENG-04`). | **P0** |
| **EP3** | `US-010` | As a Quant Researcher, I want `CHAMPION + SHADOW` challengers run daily on identical snapshots and promoted/rolled back via CLI with audit logging. | `US-008`, `US-009` | Promotion enforces gate; rollback restores prior `CHAMPION` without mutating history (`AC-008`). | **P0** |
| **EP4: Ledger & Scoring** | `US-011` | As a Research User, I want every daily forecast stored in an append-only ledger and auto-scored upon `target_date` maturity. | `US-005`, `US-010` | DB update trigger blocks tampering; matured `PENDING` forecasts transition to `SCORED` (`AC-007`, `AC-008`). | **P0** |
| **EP5: API & 4-Screen UI** | `US-012` | As a Research User, I want read-only FastAPI endpoints (`instruments`, `market-data`, `forecasts`, `scorecard`, `engines`, `data-health`) with typed DTOs. | `US-011` | OpenAPI validates; `BLOCKED` returns `503` with `last_valid_forecast_id` (`FR-UI-01`). | **P1** |
| **EP5** | `US-013` | As a Research User, I want Screen 1 (Overview Dashboard) showing `MCX` settlement vs. `Calculated Parity`, `P50 + 80% Interval` cards, and historical fan chart. | `US-012` | Meets `AC-001`, `AC-002`, `AC-009`, `AC-010`. | **P1** |
| **EP5** | `US-014` | As a Research User, I want Screen 2 (Forecast Detail) showing snapshot input diff and non-causal driver attribution (`TreeSHAP` / linear weights). | `US-012` | Snapshot diff matches prior day; attribution disclaimer visible (`Journey B`). | **P1** |
| **EP5** | `US-015` | As a Quant Evaluator, I want Screen 3 (Model Scorecard) showing Champion vs. Shadow tournament metrics and CSV export. | `US-012` | Displays `MAE`, `RMSE`, `MASE`, `Pinball`, `80% Cov`, `Width`, `n`, and exports CSV (`AC-006`). | **P1** |
| **EP5** | `US-016` | As an Admin, I want Screen 4 (Data Health) showing licence tags, freshness lag, and error logs. | `US-012` | Displays every source status and `IngestionRun` failures (`Journey D`). | **P1** |
| **EP6: Ops & CI/CD** | `US-017` | As an Admin, I want daily automated ingestion/scoring/prediction + hot SQLite backups scheduled locally. | `US-011` | Daily Windows/Docker task runs cleanly in `< 2 min` (`NFR-03`). | **P1** |
| **EP6** | `US-018` | As a Developer, I want CI pipelines (`ruff`, `mypy`, `pytest` unit/integration/leakage/e2e, Docker build) automated. | All above | All gates green on PR/push. | **P1** |
