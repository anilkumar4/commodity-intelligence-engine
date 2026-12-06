# Commodity Intelligence Engine (CIE) — Tester & QA Guide

**Document ID:** `CIE-QA-011`  
**Version:** 1.0  
**Date:** 6 December 2026  

---

## 1. QA Philosophy for Probabilistic Forecasting Systems

Testing a financial forecasting engine goes beyond HTTP 200 status codes. QA must verify **four non-negotiable guarantees**:
1. **Zero Temporal Leakage:** No future price, future contract roll, or unlagged CFTC/COMEX/BLS release can enter past features.
2. **Empirical Calibration Integrity:** Nominal 80% prediction intervals must be verified against realized coverage (`75%–85%`), not assumed calibrated.
3. **Ledger Immutability:** Historical predictions cannot be mutated or erased by retraining or rollbacks.
4. **Safe Failure on Bad Data:** Stale or corrupt primary market data must **block** forecast generation rather than silently emitting stale numbers.

---

## 2. Running the Test Tiers (Offline / Deterministic CI)

All automated tests run strictly offline against deterministic fixtures under `tests/fixtures/`:

```powershell
# Tier 1: Pure unit tests (units, DST calendars, tender roll, duty parity, ACI)
uv run pytest tests/unit -v

# Tier 2: Integration tests (adapters, DuckDB/Parquet idempotency, SQLite triggers, FastAPI)
uv run pytest tests/integration -v

# Tier 3: ML & Temporal Leakage verification suite
uv run pytest tests/ml_leakage -v

# Tier 4: Full E2E pipeline & Pluggable Engine SPI tournament tests
uv run pytest tests/e2e -v
```

---

## 3. Manual & Exploratory QA Playbooks

### Playbook A — Temporal Leakage Audit
1. Pick any historical `as_of_utc` in `data/features/feature_set=v1/`.
2. Verify CFTC columns on **Wednesday/Thursday** do **not** reflect that week's Tuesday snapshot (must wait until after Friday `20:30 UTC`).
3. Verify `COMEX` features on winter MCX days (`18:25 UTC` close) reflect `t-1` COMEX settlement (`18:30 UTC` occurs *after* MCX close).
4. Run `ML-007` (pure Gaussian random walk input) and confirm no ML plugin reports `MASE < 0.85`.

### Playbook B — Fault Injection (`OK → DEGRADED → BLOCKED → OK`)
1. Omit latest MCX Bhavcopy fixture and run `cie predict`:
   - Confirm CLI exits non-zero / records `BLOCKED` status.
   - Confirm `GET /v1/forecasts/latest` returns **HTTP `503`** with `code = "FORECAST_BLOCKED"` and `last_valid_forecast_id`.
   - Confirm Screen 4 (`Data Health`) flags MCX as `BLOCKED` and Screen 1 shows prominent degraded/blocked banner without fabricating a live forecast.
2. Restore Bhavcopy fixture, delay `US Treasury` by `2` trading days, re-run `cie predict`:
   - Confirm `QualityStatus == DEGRADED` forecast generates with `feature_age_days = 2` and visible UI warning.

### Playbook C — Pluggable Engine Tournament & Rollback Verification
1. Register a test `SHADOW` plugin in `config/engines.yaml`.
2. Run `cie predict` for 5 synthetic days → verify `CHAMPION`, `SHADOW`, and `RandomWalk (B0)` all appear with identical `as_of_utc` and `ref_price` in `FORECAST`.
3. Advance fixture dates past `target_date` and run `cie score` → confirm all 3 transition `PENDING → SCORED`.
4. Promote `SHADOW` to `CHAMPION`, generate 1 forecast, then run `cie model rollback` → confirm prior forecast stays intact in Ledger (`AC-008`).

### Playbook D — Reproducibility Audit
Run `cie backtest --instrument MCX:GOLD:FRONT_CONTINUOUS --horizon 5 --seed 42` twice and diff the generated JSON report—output metrics (`MAE`, `RMSE`, `MASE`, `Pinball`, `Coverage`) and prediction hashes must match **100%**.

---

## 4. Stage 4 Release Sign-Off Checklist (`AC-001` – `AC-011`)

| AC ID | Check | Verified By | Status |
|---|---|---|---|
| `AC-001` | Instrument, venue, currency, unit, active contract & timestamp shown | UI + API test | [ ] |
| `AC-002` | 1D / 5D / 20D `P50` + Nominal `80%` interval (`P10`–`P90`) + model version shown | UI + API test | [ ] |
| `AC-003` | Primary stale data triggers `BLOCKED`; secondary lag triggers `DEGRADED` | Fault injection | [ ] |
| `AC-004` | Every forecast traces to data snapshot, feature version, model version, git commit | Ledger audit | [ ] |
| `AC-005` | Walk-forward backtest report 100% reproducible across runs | Playbook D | [ ] |
| `AC-006` | Scorecard reports `MAE`, `RMSE`, `MASE`, `Pinball`, `Coverage`, `Width`, `n` vs `B0/B1` | UI + API test | [ ] |
| `AC-007` | Forecasts enter `PENDING` and auto-transition to `SCORED` after maturity | E2E-002 | [ ] |
| `AC-008` | SQLite triggers block mutations; rollback preserves history | IT-003 / IT-008 | [ ] |
| `AC-009` | UI clearly separates `Observed MCX`, `Calculated Parity`, and `Forecast` | E2E-005 | [ ] |
| `AC-010` | Zero trade execution, broker order routing, or buy/sell advice | Code & UI audit | [ ] |
| `AC-011` | New `ForecastEngine` plugin runs walk-forward + Shadow + Promotion with zero core edits | E2E-001 | [ ] |
