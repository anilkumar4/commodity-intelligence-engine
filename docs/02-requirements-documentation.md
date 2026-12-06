# Commodity Intelligence Engine (CIE) — Requirements Documentation (PRD v0.2)

**Document ID:** `CIE-REQ-002`  
**Version:** 0.2 (Revised from Draft v0.1 after Discovery Review)  
**Date:** 6 December 2026  
**Owner Approval Status:** Discovery Approved (`Technical Feasibility = GO` for personal research); Implementation awaits Stage 2/3 Gate.

---

## 1. Change Log from Draft PRD v0.1

| Area | Draft v0.1 | Revised PRD v0.2 | Rationale |
|---|---|---|---|
| **Macro Data Source** | Proposed FRED API | **Replaced FRED with U.S. Treasury, FRB H.10/H.15, BLS, CFTC, World Bank** | FRED ToS explicitly bans ML/AI training (`stlouisfed.org`). |
| **Target Construction** | Open question (individual vs continuous vs converted) | **MCX `GOLD` & `SILVER` roll-adjusted continuous EOD + separate COMEX/INR parity series** | Eliminates roll jumps and isolates India import-duty shocks (6% vs 15%). |
| **MVP Scope** | Included hints of P1/P2 (News, Regime, Scenario, Copilot) | **Strict Phase 1–2 MVP:** EOD data + baselines/LightGBM + Conformal intervals + Ledger + Data Health + 4-screen Streamlit UI | Smallest credible testable product; avoids premature complexity. |
| **Tech Stack** | Considered React, TimescaleDB, Prefect, MLflow, Spring Boot | **Python 3.11+ (`uv`), Polars/Pandas, Parquet + DuckDB + SQLite/PostgreSQL, FastAPI, Streamlit** | Right-sized for ~5,000 daily rows in Stage A. |
| **Regulatory Guardrail** | General checklist | **Explicit Stage A/B private-research boundary**; SEBI RA/IA gate required prior to any external/paid sharing | Commodity derivatives fall under SEBI RA/IA regulations. |
| **Forecast Engine Pluggability** *(v0.2.1)* | Fixed list of candidate models | **First-class Pluggable `ForecastEngine` SPI, Shadow Challenger Tournament & Pluggable Combiner** | Enables swapping/benchmarking superior engines (GBDT, DL, Foundation, Ensemble) without touching core app. |

---

## 2. Product Positioning & Principles

- **Positioning:** A personal, explainable, India-focused commodity forecasting and quantitative research workbench for **MCX Gold and Silver**.
- **Core Principles:**
  1. **Evidence over confidence:** Every forecast carries uncertainty intervals and benchmark comparisons.
  2. **Time & publication correctness:** Strictly `available_at_utc <= as_of_utc`; never use unlagged revisions or future contract rolls.
  3. **Instrument & unit precision:** Always display venue, contract/continuous rule, quote unit (`INR/10g`, `INR/kg`, `USD/oz`), and timestamp.
  4. **Data rights enforced in code:** Each source carries explicit permission flags (`allow_ml_training`, `allow_display`, `allow_redistribution`).
  5. **Immutability:** Forecasts stored in the ledger are append-only and never mutated by model retraining.

---

## 3. Functional Requirements (MVP)

### 3.1 Data Ingestion & Lineage (`FR-ING`)
- **FR-ING-01:** System shall ingest daily EOD OHLC, Settlement, Volume, and Open Interest for MCX `GOLD` and `SILVER` across active contracts.
- **FR-ING-02:** System shall ingest COMEX `GC` and `SI` EOD settlements (`Databento GLBX.MDP3 ohlcv-1d`), `USD/INR` (`Alpha Vantage FX_DAILY` + `FRB H.10` check), `FRB H.10` Broad Dollar Index, U.S. Treasury Nominal & TIPS Real Yield Curves, `FRB G.17` Industrial Production, `BLS` CPI/Employment releases, `CFTC` Disaggregated COT (`72hh-3qpy`), and World Bank Pink Sheet monthly prices.
- **FR-ING-03:** System shall maintain a time-stamped Indian CBIC customs duty & GST/IGST table (`PolicyRegime`) used to compute international-to-INR parity without hardcoding duty rates.
- **FR-ING-04:** Every ingestion run shall be idempotent (`IngestionRun` ID, timestamps, row counts, status) and retain raw payloads in immutable Parquet/raw storage where licensing permits.

### 3.2 Data Quality & Calendar Engine (`FR-QUAL`)
- **FR-QUAL-01:** System shall maintain separate exchange calendars for MCX (IST) and CME/COMEX & US Treasury/BLS (ET/UTC).
- **FR-QUAL-02:** System shall detect duplicate timestamps, impossible OHLC bounds (`low > high`, negative price/OI), extreme single-day jump outliers (>5σ flagged, not deleted), and stale series.
- **FR-QUAL-03:** System shall enforce a documented **Block / Degrade Policy**:
  - `BLOCKED`: Primary MCX series missing for current MCX trading day after EOD cutoff (`> 0 trading days stale`) or corrupted roll/OHLC boundary → refuse forecast generation and record `BLOCKED` status.
  - `DEGRADED`: Secondary macro/COMEX/FX series delayed `<= 2` trading days (e.g., US/Mumbai holiday mismatch) → generate forecast with prominent degraded warning badge and carry-forward `age_days` logged.

### 3.3 Feature Engineering & Target Construction (`FR-FEAT`)
- **FR-FEAT-01:** System shall compute roll-adjusted continuous log returns strictly within individual contracts before roll boundaries.
- **FR-FEAT-02:** System shall compute versioned features covering domestic MCX microstructure, COMEX/USD-INR parity & basis, US yield curve levels/slopes + TIPS real yields, FRB G.17 industrial production (Silver), and lagged CFTC positioning (strictly gated to Friday 20:30 UTC release).
- **FR-FEAT-03:** Automated leakage tests shall verify zero future `published_at_utc` leakage before any training or inference run.

#### Initial Feature Dictionary (`feature_set = v1`)

| Feature Name | Formula / Definition | Unit | Source | Cadence & Lag Policy |
|---|---|---|---|---|
| `mcx_ret_1d`, `_5d`, `_20d`, `_60d` | Within-contract roll-chained log return | log-ret | MCX | Daily EOD (`t`) |
| `mcx_rv_5d`, `_20d`, `gk_vol_20d` | Realized volatility & Garman-Klass range vol | annualized | MCX | Daily EOD (`t`) |
| `mcx_oi_chg_5d`, `vol_oi_ratio` | 5d open-interest log change & turnover ratio | ratio | MCX | Daily EOD (`t`) |
| `mcx_cal_spread_pct` | `(Next_Contract - Front_Contract) / Front_Contract` | % | MCX | Daily EOD (`t`) |
| `gold_silver_ratio`, `gsr_z20` | `MCX_GOLD_10g / (MCX_SILVER_1kg / 100)` & 20d z-score | ratio | MCX | Daily EOD (`t`) |
| `roll_days_to_expiry` | Trading days remaining until `roll_effective_date` | days | Calendar | Deterministic (`t`) |
| `comex_ret_1d_lag1`, `_5d_lag1` | Lagged COMEX `GC`/`SI` settlement log returns | log-ret | COMEX | Lagged `t-1` when winter settlement > MCX close |
| `usdinr_ret_1d`, `_5d`, `rv_20d` | USD/INR return & realized volatility | log-ret | FRB H.10 / FX API | Strict `published_at_utc <= as_of_utc` |
| `domestic_basis_pct`, `basis_z20` | `(MCX_Settlement - Parity_INR) / Parity_INR` | % | Derived + CBIC | Uses `PolicyRegime` active on date `t` |
| `ust_10y`, `ust_2y`, `ust_10y_2y_slope` | Nominal US Treasury CMT yields & curve slope | % | US Treasury XML | Strict `published_at_utc <= as_of_utc` |
| `tips_10y_real`, `tips_10y_chg_5d` | US 10Y TIPS Real Constant Maturity yield & 5d chg | % | US Treasury XML | Strict `published_at_utc <= as_of_utc` |
| `frb_broad_usd_ret_5d` | FRB Nominal Broad US Dollar Index 5d change | log-ret | FRB H.10 | Carry forward with `age_days` |
| `cftc_mm_net_pct_oi`, `cftc_mm_chg_1w` | `(MM_Long - MM_Short) / Open_Interest` | ratio | CFTC `72hh-3qpy` | **Gated to Friday 20:30 UTC release** |
| `bls_cpi_yoy`, `frb_ip_yoy` | US CPI YoY & G.17 Industrial Production YoY | % | BLS / FRB G.17 | Carried forward post-release; `age_days` tracked |

### 3.4 Quantitative Research & Forecasting (`FR-ML`)
- **FR-ML-01:** System shall evaluate 1-, 5-, and 20-trading-day forward log-return targets separately against `Random Walk (B0)`, `Trailing Drift (B1)`, and `ARIMA/SARIMAX (B2)` baselines.
- **FR-ML-02:** Candidate models (`ElasticNet`, `LightGBM` point + quantile, optional `HAR-RV`/`GARCH` volatility) shall be trained using expanding-window walk-forward CV with a 20-trading-day purge gap and evaluated on an untouched 24-month final holdout.
- **FR-ML-03:** Prediction intervals (`P10`, `P50`, `P90`, nominal 80% coverage) shall be calibrated via **Volatility-Normalized Adaptive Conformal Inference (ACI)** ($s_i = |y_i - \hat{y}_i| / \hat{\sigma}_{20d,i}$) on trailing validation residuals to handle overlapping 5d/20d return autocorrelation and volatility clustering, and explicitly evaluated for empirical coverage and width.
- **FR-ML-04:** Each forecast shall include top feature contributions (linear coefficients or SHAP values) labelled with the explanation method and correlation disclaimer.

### 3.4A Pluggable Forecast Engine & Tournament Requirements (`FR-ENG`)
- **FR-ENG-01 (Pluggable Engine SPI):** All forecasting models (statistical, GBDT, future deep-learning/foundation models, or custom ensembles) shall implement a unified `ForecastEngine` interface (`fit`, `predict`, `explain`, `capabilities`, `engine_metadata`) decoupleable from ingestion, storage, API, and UI layers.
- **FR-ENG-02 (Zero-Core-Edit Registration):** Registering a new engine plugin or switching active engines per `(instrument_id, horizon_td)` shall be driven via declarative config (`engines.yaml`) and the Model Registry without modifying ingestion, ledger, FastAPI, or Streamlit code.
- **FR-ENG-03 (Shadow Challenger Tournament):** On every daily EOD run, the system shall support running **1 `CHAMPION`** engine plus **$N$ `SHADOW` challenger engines** (including mandatory `B0` Random Walk) on the exact same `as_of_utc` snapshot so every engine builds an unbiased, live out-of-sample track record in the Forecast Ledger.
- **FR-ENG-04 (Pluggable Ensemble Combiner):** An `EnsembleEngine` may wrap multiple registered engines using configurable point-combination policies (equal weight, validation-tuned static weight, or out-of-fold stacking) followed by **post-ensemble Adaptive Conformal Calibration**, and shall only be promoted if it outperforms its best individual constituent engine out-of-sample.
- **FR-ENG-05 (External/Isolated Engine Support — Stage B+ Ready):** Engine contracts shall pass strictly typed, serializable DataFrames/DTOs so heavyweight GPU/LLM/external engines can later run behind an out-of-process HTTP/worker adapter behind the same `ForecastEngine` interface.

### 3.5 Forecast Accountability Ledger & Auto-Scoring (`FR-LEDGER`)
- **FR-LEDGER-01:** Every generated forecast shall be persisted as an immutable record containing `forecast_id`, `created_at_utc`, `as_of_utc`, `instrument_id`, `horizon_td`, `target_date`, `ref_price`, quantiles, `model_version_id`, `feature_version`, `data_quality_flag`, and `top_drivers_json`.
- **FR-LEDGER-02:** Upon maturation (`current_mcx_date >= target_date`), the Scoring Service shall automatically match the actual realized MCX settlement/roll-chained return and compute `abs_err`, `sq_err`, `pinball_loss`, and `covered_80pct`.
- **FR-LEDGER-03:** Retraining or promoting a new `ModelVersion` shall never alter historical `Forecast` or `ForecastOutcome` rows.

### 3.6 Research User Interface (`FR-UI`)
- **FR-UI-01:** Desktop-first 4-screen Streamlit web interface: Overview Dashboard, Forecast Detail & Snapshot Diff, Model Scorecard & Ledger Export, Data & Pipeline Health.
- **FR-UI-02:** UI shall visually distinguish `Observed MCX`, `Calculated COMEX-INR Parity`, `Model Forecast`, and `Degraded/Blocked` states using text + accessible badges (never color alone).

---

## 4. Non-Functional Requirements (`NFR`)

- **NFR-01 (Reproducibility):** Any walk-forward backtest or forecast snapshot must be reproducible from recorded git commit, random seed, data cutoff, feature version, and model artefact.
- **NFR-02 (Timezones):** Persist all timestamps in UTC (`*_utc`) alongside explicit exchange `session_date`; render UI in `Asia/Kolkata (IST)` by default.
- **NFR-03 (Performance - Stage A):** Full daily incremental ingestion + feature update + 2×3 inference (Gold/Silver × 3 horizons) shall complete in `< 2 minutes` on a standard local workstation; UI page queries `< 1 second`.
- **NFR-04 (Security):** Credentials stored exclusively via `.env`/OS keyring; never logged or committed; strict read-only FastAPI endpoints in Stage A.
- **NFR-05 (Maintainability):** Python 3.11+ with strict type hints (`mypy`/`pyright`), `ruff` linting, `pytest` unit/integration/leakage suites.

---

## 5. Out-of-Scope / Explicit Exclusions (MVP)

1. Intraday/tick predictions or automated broker order execution.
2. News/LLM Event Intelligence, Scenario Lab, and Natural-Language Copilot (deferred to Phases 3–5).
3. Multi-user auth, public web exposure, paid subscriptions, or marketing accuracy claims (blocked on SEBI RA/IA legal review + commercial vendor contracts).

---

## 6. MVP Acceptance Criteria (`AC-001` – `AC-010`)

- **AC-001:** Selecting Gold or Silver displays exact instrument ID, venue (`MCX`), currency (`INR`), quote unit (`INR/10g` or `INR/kg`), active front contract, and latest source timestamp.
- **AC-002:** Forecasts for 1, 5, and 20 trading days show exact target trading date, reference price, P50 estimate, nominal 80% interval (`P10`–`P90`), and model version.
- **AC-003:** Critical stale/missing primary data triggers `BLOCKED` status (no silent stale forecast); secondary lag triggers `DEGRADED` badge.
- **AC-004:** Every forecast links traceably to `data_snapshot_id`, `feature_version`, `model_version_id`, and `git_commit`.
- **AC-005:** Walk-forward backtest report reproduces identically across two independent runs.
- **AC-006:** Scorecard reports `MAE`, `RMSE`, `MASE`, `Pinball Loss`, `80% Coverage`, `Mean Width`, sample count, period, and comparison vs. `B0` & `B1`.
- **AC-007:** Every generated forecast enters the ledger as `PENDING` and transitions to `SCORED` automatically after `target_date` closes.
- **AC-008:** Historical ledger records remain immutable across model retraining/rollback.
- **AC-009:** UI clearly separates observed MCX prices, calculated COMEX-INR parity, and probabilistic forecasts.
- **AC-010:** Zero broker execution, order routing, or personalized buy/sell advice exists anywhere in code or UI.
- **AC-011:** A new candidate `ForecastEngine` plugin can be registered in config, evaluated via walk-forward CV, executed daily in `SHADOW` mode alongside `CHAMPION`, and promoted/rolled back via CLI without editing ingestion, ledger, FastAPI, or UI code.

---

## 7. Evaluation Metrics & Calibration Definitions

| Metric | Formula / Scope | Success / Guardrail Condition |
|---|---|---|
| **MAE & RMSE** | Computed on $h$-day log returns and mapped INR price error | Must report sample count $n$, horizon $h$, and window |
| **MASE (Mean Absolute Scaled Error)** | $\text{MAE}_{\text{model}} / \text{MAE}_{\text{RandomWalk}}$ | Promotion requires **MASE < 1.0** on walk-forward holdout |
| **Directional Accuracy** | Share of correct `{Up, Flat, Down}` with explicit neutral deadband $\|r\| \le 0.25 \cdot \sigma_{20d}$ | Reported alongside Brier / Log Loss; never used alone |
| **Pinball Loss** | Quantile loss averaged over `P10`, `P50`, `P90` | Must beat empirical historical quantiles of `B0` |
| **Nominal 80% Coverage & Width** | Fraction of realizations inside `[P10, P90]` + mean width | Target **75%–85% realized coverage** on holdout without trivial ultra-wide bounds |

---

## 8. Project Risk Register

| ID | Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|---|
| **RSK-01** | FRED / `yfinance` licensing violation | High if unaddressed | High | Replaced with US Treasury, FRB, BLS, CFTC, World Bank; `allow_ml_training` code gate |
| **RSK-02** | SEBI RA/IA violation via public sharing | High if commercialized | Critical | Stage A/B strictly private; formal Indian legal review required before Stage C |
| **RSK-03** | Customs-duty jump (`15% → 6% → 15%`) confounding INR model | High | High | Time-stamped `PolicyRegime` parity decomposition + 24m holdout spanning both jumps |
| **RSK-04** | Futures roll-gap target leakage | Medium | Critical | Strict within-contract forward log-return targets + roll-boundary unit tests |
| **RSK-05** | CFTC Tuesday / COMEX same-day look-ahead leakage | Medium | Critical | `published_at_utc <= as_of_utc` assertion suite (`ml_leakage` tests) |
| **RSK-06** | Overfitting 20d overlapping return targets | High | High | Expanding CV with `purge_gap = 20` trading days + untouched 24m holdout |
| **RSK-07** | Macro revisions (BLS/G.17) biasing backtests | Medium | Medium | Store `vintage_id` + `published_at_utc`; document revision limitation on Scorecard |
| **RSK-08** | Stale/corrupt MCX Bhavcopy or broker API outage | Medium | Medium | Dual fallback (Bhavcopy + SmartAPI) + strict `BLOCKED` gate |
| **RSK-09** | Misinterpreting statistical bounds as guaranteed targets | High | High | Mandatory uncertainty bounds beside P50 + non-causal wording in UI |
| **RSK-10** | Ledger mutation during model retraining | Low | High | SQLite/PG append-only triggers + `ModelVersion` foreign key separation |
