# Commodity Intelligence Engine (CIE) — Sequence Architecture & User Flows

**Document ID:** `CIE-SEQ-006`  
**Version:** 1.0  
**Date:** 6 December 2026  

---

## 1. Automated Daily Operational Sequences

### 1.1 Sequence 1 — Daily EOD Ingestion, Quality Gate & Outcome Auto-Scoring
Runs daily after MCX EOD Bhavcopy publication (~00:15 IST / 18:45 UTC on MCX trading days).

```mermaid
sequenceDiagram
    autonumber
    participant Sched as Local Scheduler / CLI
    participant Adp as Source Adapters
    participant Raw as Raw Parquet Store
    participant Norm as Normalizer & Calendar
    participant Qual as Quality Gate
    participant Duck as DuckDB / Normalized Store
    participant Score as Outcome Auto-Scorer
    participant Ledg as Forecast Ledger (SQLite/PG)

    Sched->>Adp: Trigger daily EOD ingestion (as_of_date)
    Adp->>Adp: Check DataSourcePolicy & rate limits
    Adp->>Raw: Persist immutable raw payloads (MCX, COMEX, FX, Treasury, FRB, BLS, CFTC)
    Adp->>Norm: Parse & normalize to UTC + explicit units
    Norm->>Qual: Run OHLC invariants, roll check, freshness & outlier rules
    Qual->>Duck: Upsert normalized observations + quality flags
    Qual-->>Ledg: Record IngestionRun & DataQualityIssues

    Sched->>Score: Run score_matured_forecasts(current_mcx_date)
    Score->>Ledg: Fetch Forecasts WHERE status='PENDING' AND target_date <= current_mcx_date
    Score->>Duck: Read realized roll-chained return & settlement price
    Score->>Ledg: Insert ForecastOutcome + update Forecast.status='SCORED'
```

---

### 1.2 Sequence 2 — Point-in-Time Feature Build & Probabilistic Forecast Generation

```mermaid
sequenceDiagram
    autonumber
    participant CLI as Forecast Trigger
    participant Qual as Quality Gate
    participant Feat as PIT Feature Builder
    participant Reg as Model Registry
    participant Inf as Inference & Conformal Calibrator
    participant Exp as Explainer (Linear / SHAP)
    participant Ledg as Forecast Ledger

    CLI->>Qual: Evaluate readiness for (MCX:GOLD, MCX:SILVER)
    alt QualityStatus == BLOCKED
        Qual-->>CLI: Abort inference + log BLOCKED run
    else QualityStatus == OK or DEGRADED
        CLI->>Feat: Build as_of feature vector (strict published_at_utc <= as_of_utc)
        Feat->>Feat: Assert allow_ml_training == True & zero future timestamps
        Feat-->>Inf: Versioned feature row + feature_age_days
        CLI->>Reg: Load CHAMPION + configured SHADOW ForecastEngines
        Inf->>Inf: Run each plugin (P10/P50/P90) + Shared Conformal
        Inf->>Exp: Compute top 5 feature attributions (method labelled)
        Inf->>Ledg: Append immutable Forecasts (role=CHAMPION/SHADOW/BASELINE, status='PENDING')
    end
```

---

### 1.3 Sequence 3 — Walk-Forward Research & Model Promotion Gate

```mermaid
sequenceDiagram
    autonumber
    participant Quant as Owner / Quant CLI
    participant WF as Walk-Forward Engine
    participant Leak as Leakage Test Suite
    participant Base as Baselines (B0, B1, B2)
    participant Cand as Pluggable ForecastEngines (Vol-Norm ACI)
    participant Reg as Model Registry

    Quant->>WF: Run experiment(instrument, horizon_td, cutoff_date)
    WF->>Leak: Execute temporal leakage assertions across full matrix
    Leak-->>WF: Pass (0 violations)
    loop Expanding Windows (2007..T_val, step=20d, purge_gap=20d)
        WF->>Base: Fit & score B0 (Random Walk), B1 (Drift), B2 (SARIMAX)
        WF->>Cand: Fit & calibrate ForecastEngine plugins (Vol-Norm ACI) on strictly past data
    end
    WF->>WF: Freeze hyperparameters -> Evaluate untouched 24-month Holdout
    WF-->>Quant: Emit Experiment Report (MAE, RMSE, MASE, Pinball, 80% Coverage)
    Quant->>Reg: Register passing plugin as SHADOW challenger
    opt Owner approves promotion
        Quant->>Reg: Promote SHADOW -> CHAMPION (atomic pointer update + AuditLog)
    end
```

---

### 1.4 Sequence 4 — Model Rollback & Source Outage Recovery

```mermaid
sequenceDiagram
    autonumber
    participant Mon as Owner / Scorecard Alert
    participant Reg as Model Registry
    participant Audit as AuditLog
    participant Ledg as Forecast Ledger
    participant Adp as Backfill Adapter

    alt Model Degradation Detected (Live MASE > 1.05 or Coverage < 65%)
        Mon->>Reg: Execute cie model rollback --instrument MCX:GOLD --horizon 5
        Reg->>Reg: Switch CHAMPION -> RETIRED; restore prior CHAMPION pointer
        Reg->>Audit: Write ROLLBACK event with reason & timestamp
        Note over Ledg: Historical Forecast & Outcome rows remain untouched
    else Primary Source Outage / Late Bhavcopy
        Adp->>Adp: Retry with backoff -> still missing -> mark QualityStatus=BLOCKED
        Mon->>Adp: Trigger manual backfill once exchange publishes corrected file
        Adp->>Ledg: Re-run Quality Gate -> OK -> generate missed snapshot tagged late_ingested
    end
```

---

## 2. End-User Journeys & Screen Wireframes

### 2.1 User Journey A — View Daily Forecast & Uncertainty (Screen 1: Overview Dashboard)
1. User opens Streamlit workbench (`http://localhost:8501`).
2. User selects Commodity (`MCX:GOLD` or `MCX:SILVER`) and Horizon (`1D`, `5D`, `20D`).
3. UI calls `GET /v1/forecasts/latest` and `GET /v1/market-data/{id}` via FastAPI.
4. Screen renders:
   - **Banner:** `Venue: MCX | Instrument: GOLD (Front Continuous) | Unit: INR/10g | As-Of: 2026-12-06 23:55 IST | Data Health: OK`
   - **Observed vs. Parity Strip:** `MCX Settlement: ₹XX,XXX` | `Calculated COMEX-INR Parity (15% Duty + 3% IGST): ₹YY,YYY` | `Domestic Basis: +Z.Z%` *(explicitly tagged Observed vs. Calculated)*
   - **3 Horizon Cards (1D / 5D / 20D):** Target trading date, P50 expected return & price, **Nominal 80% Prediction Interval (`P10` – `P90`) displayed beside P50**, model version, and trailing realized coverage badge (e.g., *"Realized 80% coverage over last 60 forecasts: 78.3%"*).
   - **Interactive Plotly Chart:** Historical candlestick + shaded forecast fan + clickable link to Forecast Detail & Scorecard.

```text
+----------------------------------------------------------------------------------+
| CIE Workbench  | [MCX:GOLD v]  [Horizon: 1D | 5D | 20D]  | Data Health: [OK]     |
+----------------------------------------------------------------------------------+
| OBSERVED MCX SETTLEMENT       | CALCULATED PARITY (COMEX+FX+15% Duty+3% GST)     |
| ₹ XX,XXX / 10g (Contract: FEB)| ₹ YY,YYY / 10g  | Implied Domestic Basis: +X.XX% |
+-------------------------------+--------------------------------------------------+
| 1-DAY FORECAST (Target: Dec 7)| 5-DAY FORECAST (Target: Dec 11)| 20-DAY FORECAST |
| P50: +0.18% (₹ XX,XXX)        | P50: +0.62% (₹ XX,XXX)         | P50: ...        |
| 80% Interval: [-0.85%, +1.21%]| 80% Interval: [-1.9%, +3.1%]   | 80% Int: [...]  |
| Model: lgbm_v1.2 | [Why? ->]  | Realized 80% cov: 81% (n=100)  | [Scorecard ->]  |
+----------------------------------------------------------------------------------+
| [Historical Candlestick + Forecast Fan Chart (Plotly)]                           |
| [Top 5 Model Drivers (SHAP - Correlation, Not Causation)]                        |
+----------------------------------------------------------------------------------+
```

---

### 2.2 User Journey B — Inspect Forecast Drivers & Snapshot Diff (Screen 2: Forecast Detail)
1. User clicks **Why?** on a forecast card → navigates to Forecast Detail (`GET /v1/forecasts/{id}`).
2. Displays exact `forecast_id`, `as_of_utc`, `model_version_id`, `feature_version`, and `git_commit`.
3. Shows **Snapshot Diff Table**: compares today's input values vs. yesterday's forecast snapshot (e.g., `COMEX GC 1d ret`, `USD/INR 5d chg`, `US 10Y TIPS`, `CFTC Managed Money net`).
4. Clearly states: *"Driver contributions show statistical model attribution under historical correlations, not proven causal effects."*

```text
+----------------------------------------------------------------------------------+
| Forecast Detail: fc_20261206_mcxgold_5d_v1   | Status: PENDING | Quality: OK     |
+----------------------------------------------------------------------------------+
| Ref Price: ₹78,450 | P50: ₹78,772 (+0.41%) | 80% Interval: [₹77,035 .. ₹80,557]  |
| Model: lgbm_conformal_v1.0 | Features: v1  | Git: a1b2c3d | Target: 2026-12-11   |
+----------------------------------------------------------------------------------+
| SNAPSHOT DIFF (vs. Prior Day fc_20261205)  | ATTRIBUTION (TreeSHAP - Non-Causal) |
| - tips_10y_chg_5d:  -0.08% -> -0.14%       |  +0.21%  US 10Y TIPS drop           |
| - usdinr_ret_5d:    +0.12% -> +0.35%       |  +0.15%  INR depreciation           |
| - domestic_basis:   +1.10% -> +0.85%       |  -0.06%  Basis mean-reversion       |
+----------------------------------------------------------------------------------+
```

---

### 2.3 User Journey C — Evaluate Model Accountability (Screen 3: Model Scorecard)
1. User selects Instrument, Horizon, Engine Role (`CHAMPION` / `SHADOW` / `ALL`), and Mode (`Walk-Forward Holdout` vs. `Live Tournament Ledger`).
2. UI calls `GET /v1/scorecard` and `GET /v1/engines`.
3. Renders **Multi-Engine Tournament Leaderboard** (`Champion vs. Shadow Challengers vs. Random Walk B0 & Drift B1`) showing `MAE`, `RMSE`, `MASE`, `Pinball Loss`, `Nominal 80% Coverage`, `Mean Interval Width`, and `Sample Count (n)`.
4. Renders **Calibration & Cumulative Error Chart** + **Immutable Forecast Ledger Table** (`PENDING` / `SCORED` / `BLOCKED`) with one-click CSV export.

```text
+----------------------------------------------------------------------------------+
| Model Scorecard | [MCX:GOLD v] [Horizon: 5D v] [Mode: Walk-Forward | Live Ledger]|
+----------------------------------------------------------------------------------+
| Model                  | MAE (ret) | RMSE   | MASE  | Pinball | 80% Cov | Width  |
| lgbm_conformal_v1.0    | 0.0112    | 0.0148 | 0.91  | 0.0044  | 79.4%   | 0.041  |
| ElasticNet (M1)        | 0.0117    | 0.0153 | 0.95  | 0.0047  | 78.0%   | 0.043  |
| Random Walk (B0)       | 0.0123    | 0.0161 | 1.00  | 0.0051  | 80.2%   | 0.046  |
+----------------------------------------------------------------------------------+
| [Rolling Coverage & Cumulative Squared Error Chart] | [Export Ledger CSV]        |
+----------------------------------------------------------------------------------+
```

---

### 2.4 User Journey D — Inspect Data & Pipeline Health (Screen 4: Data Health)
1. User opens Data Health screen (`GET /v1/data-health`).
2. Displays source matrix: Source Name, Licence Tag (`Public-Domain` / `Personal-Research`), Last Success UTC, Latest Observation Date, Expected Cadence, Lag Days, Status (`OK / DEGRADED / FAILED`), and Open Quality Alerts.
3. Clicking a degraded/failed source reveals `IngestionRun` error logs and which instruments/forecasts are impacted.

```text
+----------------------------------------------------------------------------------+
| Data & Pipeline Health                        | Overall Gate: [OK]               |
+----------------------------------------------------------------------------------+
| Source          | License         | Last Run (UTC)   | Latest Obs | Lag | Status |
| MCX Bhavcopy    | Personal-Only   | 2026-12-06 18:45 | 2026-12-06 | 0d  | [OK]   |
| US Treasury XML | Public Domain   | 2026-12-06 18:46 | 2026-12-05 | 1d  | [OK]   |
| CFTC COT (72hh) | Public Domain   | 2026-12-06 18:46 | 2026-12-01 | 5d* | [OK]   |
| FRED API        | ML-PROHIBITED   | —                | —          | —   | [OFF]  |
+----------------------------------------------------------------------------------+
| *CFTC Tuesday snapshot released Friday 20:30 UTC per PIT rule.                   |
+----------------------------------------------------------------------------------+
```

---

## 3. Draw.io Editable Sequence & Flow Diagram
- [05-sequence-and-user-flows.drawio](file:///c:/Users/ANIL/Downloads/Antigravity-Play/CommodityPredictionEngine/docs/diagrams/05-sequence-and-user-flows.drawio)
