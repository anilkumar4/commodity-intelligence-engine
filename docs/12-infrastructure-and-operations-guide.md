# Commodity Intelligence Engine (CIE) — Infrastructure & Operations Guide

**Document ID:** `CIE-OPS-012`  
**Version:** 1.0  
**Date:** 6 December 2026  

---

## 1. Stage A Deployment Topology (Local Workstation)

All Stage A components run locally on `127.0.0.1` (zero external network exposure):

| Process / Service | Binding / Schedule | Storage Access | Role |
|---|---|---|---|
| **Daily Pipeline CLI (`cie run-daily`)** | Scheduled `00:15 IST` (Mon–Fri) via Windows Task Scheduler or Docker cron | Read/Write DuckDB + Parquet + SQLite WAL | Backup DB → Ingest → Quality Gate → Auto-Score → PIT Features → Predict |
| **FastAPI Service (`uvicorn`)** | `http://127.0.0.1:8000` | DuckDB **`read_only=True`** + SQLite WAL read | Serves `/v1/*` typed JSON DTOs |
| **Streamlit Workbench** | `http://127.0.0.1:8501` | HTTP client to `127.0.0.1:8000` only | 4-Screen Research UI |

*(Optional Docker Compose packages `cie-api`, `cie-ui`, and `cie-scheduler` mounting `./data` and `./config` as volumes.)*

---

## 2. Secrets, Quotas & Rate-Limit Operations

### 2.1 `.env` Configuration (Never Commit)
- `ANGEL_SMARTAPI_KEY`, `ANGEL_CLIENT_ID`, `ANGEL_TOTP_SECRET` (personal read-only/historical usage; **never enable order placement**).
- `DATABENTO_API_KEY` (GLBX.MDP3 `ohlcv-1d` T+1; monitor against $125 free credit via `client.metadata.get_cost()` before large historical pulls).
- `ALPHAVANTAGE_API_KEY` (`FX_DAILY`; strict daily budget **1 call/day** vs. 25 req/day free cap).
- `BLS_API_KEY` (v2 free key; 500 req/day).
- *(Treasury XML, FRB H.10/G.17, CFTC Socrata `72hh-3qpy`, World Bank Excel require no API key.)*

### 2.2 Storage & Retention Sizing (Stage A)
- Raw + Normalized + Features Parquet (~20 years daily Gold/Silver + macro): `< 200 MB`.
- SQLite WAL ledger + 30 daily hot backups: `< 100 MB`.
- Model artefacts + SHAP caches: `< 250 MB`.
- **Total workstation footprint:** `< 1 GB`.

---

## 3. Daily Runbook & Automated Scheduling

### Windows Task Scheduler Command (`00:15 IST` Tue–Sat covering Mon–Fri EOD)
```powershell
uv run cie run-daily --instruments MCX:GOLD:FRONT_CONTINUOUS,MCX:SILVER:FRONT_CONTINUOUS
```
Internal execution sequence:
1. Run hot SQLite `.backup` to `data/backups/db/cie_ledger_YYYYMMDD.db` (prune >30 days old).
2. Ingest incremental EOD feeds (`ingest` — idempotent).
3. Run `QualityGate` (`OK / DEGRADED / BLOCKED`).
4. Auto-score matured `PENDING` forecasts (`score`).
5. Unless `BLOCKED`, build PIT features (`build-features`) and run `CHAMPION + SHADOW` tournament (`predict`).
6. Write structured JSON logs to `logs/cie_YYYYMMDD.jsonl`.

---

## 4. Incident Response & Disaster Recovery

| Incident | Detection | Operator Recovery Action |
|---|---|---|
| **MCX Bhavcopy delayed / format change** | `QualityStatus == BLOCKED`; Screen 4 red alert | Inspect `logs/cie_*.jsonl` + `data/quarantine/`; fallback/cross-verify via `angel_smartapi`, or run `cie ingest --backfill-file ...` then `cie doctor`. |
| **Alpha Vantage rate limit (`429`)** | `IngestionRun.status == FAILED` | `retry_transient` backs off automatically; if exhausted, inspect `cie defects list` and fall back temporarily to FRB H.10 (`DEGRADED`). |
| **Live Champion model degrades (`MASE > 1.05` or coverage `< 65%`)** | Screen 3 Scorecard threshold alert | Execute `cie model rollback --instrument <id> --horizon <h>` (restores prior `CHAMPION`; ledger untouched). |
| **Corrupted `normalized/` or `features/` Parquet** | DuckDB checksum/schema error | Delete `data/normalized/` & `data/features/` and run `cie rebuild-store` from immutable `data/raw/`. |
| **Corrupted SQLite Ledger** | Integrity check failure | Restore latest `data/backups/db/cie_ledger_YYYYMMDD.db` and re-run `cie score` for missing days. |

---

## 5. Stage B & Stage C Promotion Gates (Future Checklist)

- **Stage A → Stage B (Private Single-User VPS):**
  1. Enable HTTPS reverse proxy (Caddy/Nginx) + Tailscale VPN or Basic Auth/SSO.
  2. Switch `cie_ledger.db` to PostgreSQL 16 if multi-process concurrency grows; automate off-machine encrypted backups.
  3. Upgrade `Alpha Vantage` / `Databento` if higher call volume needed.
- **Stage B → Stage C (Any External User / Commercial Launch — HARD GATE):**
  1. **Legal:** Obtain written Indian securities counsel opinion on **SEBI Research Analyst (2014) / Investment Adviser (2013)** registration & AI-tool disclosure compliance.
  2. **Data Licensing:** Replace personal MCX/SmartAPI & FBIL sources with signed commercial **MCX / TrueData / GFDL** vendor redistribution agreements and **Alpha Vantage / CME / IBA** commercial display licences.
  3. **Security:** Multi-tenant RBAC, audit trails, privacy policy, and penetration test.
