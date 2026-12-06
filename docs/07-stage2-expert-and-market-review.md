# Commodity Intelligence Engine (CIE) — Stage 2 Expert & Market Analysis Review

**Document ID:** `CIE-REV-007`  
**Version:** 1.0 (Finalized Stage 2 Gate Report)  
**Date:** 6 December 2026  
**Review Panels:** Indian Bullion Microstructure, Quantitative Time-Series Research, Data Engineering & Licensing, Solution/Plugin Architecture, Regulatory & Security Compliance

---

## 1. Executive Verdict of Stage 2 Review

Stage 1 documents (`00`–`06` and `diagrams/01`–`05`) were audited against live market mechanics, primary provider documentation, and quantitative statistical guarantees. **Five concrete defects/gaps were identified and resolved directly into the v1.0 documentation suite:**

| ID | Expert Lens | Defect / Gap Found in Stage 1 | Verified Fact / Quantitative Basis | Resolution Applied in v1.0 Docs |
|---|---|---|---|---|
| **S2-01** | **Data Engineering & Market** | **FRB H.10 Weekly Lag Breaks Daily USD/INR Live Inference** | FRB H.10 updates weekly (covering prior days); relying on it alone causes `DEGRADED` flags Thu–Fri. | Added **Alpha Vantage `FX_DAILY` (`USD/INR`)** (1 call/day within 25 req/day free tier; explicitly permits ML/AI) as primary daily FX adapter, cross-checked against FRB H.10. |
| **S2-02** | **Data Cost & Licensing** | **Unclear $0-Subscription Path for Daily COMEX `GC`/`SI` EOD** | Verified on `databento.com`: **`GLBX.MDP3` pay-as-you-go** charges $0/mo subscription for historical & T+1 EOD `ohlcv-1d` (June 2010–present) and includes **$125 free credits**. | Updated `01` & `02` to designate **Databento `GLBX.MDP3` `ohlcv-1d` T+1** as the licensed low/zero-cost Stage A COMEX feed. |
| **S2-03** | **Indian Bullion Microstructure** | **MCX Tender Period Roll-Date Precision** | Current SEBI/MCX rules set Gold/Silver staggered tender period at the **last 3 working days** (legacy was 5d), where delivery margins jump to **max(3% + 5d 99% VaR, 25%)**. Rolling "5d before tender" vs "5d before expiry" differs! | Standardized `roll_effective_date = tender_start_date - 2 trading days` (= **5 MCX trading days prior to expiry**, strictly before the 3-day tender window opens). |
| **S2-04** | **Quantitative Research** | **Exchangeability Violation on 5d/20d Overlapping Conformal Intervals** | Standard Split Conformal assumes i.i.d. residuals; overlapping 5d/20d returns exhibit strong serial correlation and volatility clustering (especially Silver's 1.3–1.8× vol). | Upgraded `engine/conformal.py` spec to **Volatility-Normalized Adaptive Conformal Inference (ACI)** ($s_i = |y_i - \hat{y}_i| / \hat{\sigma}_{20d, i}$) with adaptive quantile updates. |
| **S2-05** | **Pluggable Engine Math** | **Naive Quantile Averaging in `EnsembleCombinerEngine`** | Averaging constituents' P10/P90 quantiles directly breaks nominal 80% coverage guarantees. | Specified **Point-First Combination + Post-Ensemble Conformal Calibration**: blend constituent `P50` predictions, then calibrate ensemble intervals on ensemble out-of-fold standardized residuals. |

---

## 2. Five-Perspective Expert Audit Notes

### 2.1 Indian Bullion Market & Microstructure Review
- **Verified Mechanics:**
  - MCX `GOLD` (1 kg, quoted per 10g, monthly expiry) and `SILVER` (30 kg, quoted per 1 kg, bimonthly expiry) follow compulsory physical delivery with a 3-day staggered tender period.
  - MCX evening close shifts between **23:30 IST** (US DST ON, ~Mar–Nov) and **23:55 IST** (US DST OFF, ~Nov–Mar).
  - Indian customs duty shifted **15% → 6% (July 2024) → 15% (13 May 2026)** plus **3% IGST**.
- **Expert Recommendation (Adopted):** Keep **MCX roll-adjusted log returns** as the primary prediction target, **never** feed raw duty-unadjusted INR price levels into tree/linear splits, and evaluate the 24-month holdout explicitly split into sub-regimes (pre-May-2026 6% duty vs. post-May-2026 15% duty) to prove parity features stabilize errors across tax shocks.

### 2.2 Quantitative Research & Statistical Validation Review
- **Honest Accuracy Expectation:** Short-horizon (1-day) Gold and Silver returns are close to martingale differences; beating `Random Walk (B0)` meaningfully on 1-day point MAE is difficult. Higher signal-to-noise typically appears in **5d/20d conditional volatility, interval sharpness, and parity/macro basis mean-reversion**.
- **Anti-Overfitting Guardrails Confirmed:**
  1. Expanding-window CV with `purge_gap = 20` trading days (`EV-001`–`EV-003`).
  2. Strict untouched 24-month final holdout (`~500` trading days).
  3. **No promotion unless `MASE < 1.0` AND calibrated 80% coverage lies in `75%–85%`**; if 1-day models do not beat `B0`, CIE must surface `B0` transparently rather than promoting an overfit challenger.

### 2.3 Data Engineering & Licensing Review
- **ML-Legal Stack Verified:** Every Stage A training source is now **100% cleared for ML/AI model training** without ToS violations:
  - Domestic MCX: Official MCX Bhavcopy + Angel One SmartAPI (personal research).
  - Global COMEX (`GC`, `SI`): Databento `GLBX.MDP3` `ohlcv-1d` (back to Jun 2010, pay-as-you-go within $125 credit).
  - FX (`USD/INR`): Alpha Vantage `FX_DAILY` (20+ yr history, 1 call/day free, ML permitted) + FRB H.10 audit check.
  - Macro & Positioning: U.S. Treasury Nominal + TIPS Real Yields, FRB H.10 Broad USD, FRB G.17 Industrial Production, BLS v2 CPI/Jobs, CFTC Disaggregated COT (`72hh-3qpy`, Fri 20:30 UTC gated), World Bank Pink Sheet (`CC BY 4.0`).
- **Residual Limitation Documented:** BLS and FRB G.17 revise historical monthly prints; until full vintage archives are ingested in Phase 3+, Scorecard will display a clear **Macro Vintage Limitation Notice** and test ablation sensitivity with vs. without revised monthly series.

### 2.4 Pluggable Engine & System Architecture Review
- **Confirmed Cleanliness:** `cie.engine.spi.ForecastEngine` cleanly isolates model families (`RandomWalkEngine`, `DriftEngine`, `SarimaxEngine`, `ElasticNetEngine`, `LightGBMQuantileEngine`, `EnsembleCombinerEngine`, `ExternalHTTPForecastEngine`).
- **Tournament Fairness:** Running `1 CHAMPION + N SHADOW` challengers on the exact same `as_of_utc` snapshot guarantees apples-to-apples live accountability.

### 2.5 Security, Privacy & SEBI Regulatory Review
- **Stage A/B Clearance:** Local single-user workstation (`127.0.0.1`), `.env`/OS keyring secrets, read-only FastAPI, zero trade execution, zero external signal distribution → **Compliant for personal research**.
- **Stage C Gate (Unchanged):** Any future external sharing, SaaS, or monetization remains **hard-blocked** pending Indian securities counsel review for **SEBI RA/IA registration** and commercial **MCX/TrueData + FBIL** licensing.

---

## 3. Finalized v1.0 Decision Register (All Blocking Decisions Locked for Stage 3–4)

| ID | Decision | Finalized v1.0 Resolution | Status |
|---|---|---|---|
| **DEC-01** | Usage & Deployment Boundary | Stage A local single-user personal daily probabilistic research workbench (`localhost`) | **Locked** |
| **DEC-02** | Primary Forecast Targets | `MCX:GOLD:FRONT_CONTINUOUS` (`INR/10g`) & `MCX:SILVER:FRONT_CONTINUOUS` (`INR/1kg`) roll-adjusted EOD (`roll = expiry - 5 TD`), paired with separate `COMEX + USD/INR + CBIC Duty` parity series | **Locked** |
| **DEC-03** | Stage A Data Stack | MCX Bhavcopy + Angel One SmartAPI + Databento `GLBX.MDP3` EOD (`$125` credit / pay-per-GB) + Alpha Vantage `FX_DAILY` + US Treasury + FRB H.10/G.17 + BLS + CFTC `72hh-3qpy` + World Bank | **Locked** |
| **DEC-04** | Runtime & Packaging | Python 3.11+ (`uv`), Polars/Pandas, Parquet + DuckDB + SQLite (WAL), FastAPI, Streamlit, Docker Compose | **Locked** |
| **DEC-05** | Forecast Horizons & Outputs | `1`, `5`, `20` MCX trading days; log-return `P50` + Volatility-Normalized ACI `P10`–`P90` (nominal 80% coverage) + Driver attribution | **Locked** |
| **DEC-06** | Engine Architecture | Pluggable `ForecastEngine` SPI (`cie.engine`), Champion + Shadow Challenger Tournament, Post-Ensemble Conformal Calibration | **Locked** |

**Stage 2 Exit Gate Result:** **PASSED — Documentation suite finalized at v1.0. Ready to proceed to Stage 3 (Features, Specs, User Stories, Test Scenarios, Developer/Tester/Infra Guides).**
