# Commodity Intelligence Engine (CIE) — System Architecture

**Document ID:** `CIE-SYS-003`  
**Version:** 1.0  
**Date:** 6 December 2026  

---

## 1. Architectural Strategy

CIE adopts a **Hexagonal Modular Monolith** deployed initially on a **single local workstation (Stage A)** with clean internal boundaries so storage, orchestration, and frontend layers can evolve independently in **Stage B (private cloud)** or **Stage C (post-licensing/SEBI multi-user)** without rewriting quantitative or data-engineering logic.

---

## 2. System Context Diagram (C4 Level 1)

```mermaid
flowchart LR
    Owner["Research Owner (Local Browser)"] -->|"Views forecasts, scorecards, data health"| CIE["CIE Modular Monolith (Local Python + FastAPI + Streamlit)"]

    MCX["MCX India / Angel SmartAPI (Personal Account)"] -->|"Daily EOD Gold & Silver OHLC, OI, Settlement"| CIE
    COMEX["Databento GLBX.MDP3 & Alpha Vantage FX_DAILY"] -->|"COMEX GC/SI EOD & Daily USD/INR"| CIE
    UST["U.S. Treasury XML (Public Domain)"] -->|"Nominal Par & TIPS Real Yield Curves"| CIE
    BLS["FRB H.10/G.17 & U.S. BLS (Public Domain)"] -->|"Broad USD, Industrial Prod, CPI & Jobs"| CIE
    WB["CFTC 72hh-3qpy & World Bank (Public / CC BY 4.0)"] -->|"Disaggregated COT (Fri Lag) & Monthly Context"| CIE
```

---

## 3. Container & Logical Subsystem Architecture (C4 Level 2)

```mermaid
flowchart TD
    subgraph Sources["External Approved Data Providers"]
        S1["MCX Bhavcopy / Angel SmartAPI"]
        S2["Databento COMEX / Alpha Vantage FX / Treasury / FRB / BLS / CFTC / WB"]
    end

    subgraph Ingestion["1. Ingestion & Governance Layer"]
        AD["Source Adapters (Rate-limited, License-tagged)"]
        RAW["Raw Immutable Store (Parquet / Raw Payloads)"]
        NORM["Normalizer & Calendar Engine (UTC + IST DST)"]
        QUAL["Data Quality & Block/Degrade Gate"]
    end

    subgraph Quant["2. Pluggable Engine & Quant Layer"]
        PAR["India Parity & Roll Engine (Expiry - 5 TD)"]
        FEAT["Point-in-Time Feature Store (Versioned v1)"]
        WF["Pluggable ForecastEngine SPI & Walk-Forward (Vol-Norm ACI)"]
        REG["Local Model & Plugin Registry (engines.yaml)"]
        INF["Champion + Shadow Tournament Runner"]
    end

    subgraph Persistence["3. System of Record"]
        DUCK["DuckDB Analytical Store (Normalized + Features)"]
        LEDGER["Relational Ledger (SQLite WAL / PostgreSQL - Append-Only)"]
    end

    subgraph Presentation["4. Delivery & Accountability Layer"]
        API["FastAPI Read-Only Service (localhost:8000)"]
        UI["Streamlit 4-Screen Research Workbench (localhost:8501)"]
        SCORE["Outcome Auto-Scorer"]
    end

    S1 --> AD
    S2 --> AD
    AD --> RAW
    RAW --> NORM
    NORM --> QUAL
    QUAL --> DUCK
    DUCK --> PAR
    PAR --> FEAT
    FEAT --> WF
    WF --> REG
    QUAL --> INF
    FEAT --> INF
    REG --> INF
    INF --> LEDGER
    DUCK --> SCORE
    SCORE --> LEDGER
    DUCK --> API
    LEDGER --> API
    API --> UI
```

---

## 4. Architecture Decision Records (ADRs)

### ADR-001: Modular Monolith vs. Microservices + Distributed Orchestrator
- **Context:** Draft PRD v0.1 considered Prefect/Dagster/Airflow, MLflow servers, Redis, and optional Spring Boot alongside FastAPI.
- **Options:**
  - *Option A (Chosen):* Single Python modular monolith (`cie` package) with scheduled CLI jobs, local file/SQLite/DuckDB persistence, and FastAPI + Streamlit.
  - *Option B (Alternative):* Multi-service Docker stack (FastAPI + Prefect + MLflow + PostgreSQL/TimescaleDB + React).
- **Decision:** **Option A for Stage A MVP.**
- **Rationale:** Daily EOD dataset size is ~5,000 rows per asset (< 15 MB total). Option B introduces container/networking overhead, state synchronization bugs, and slower iteration with zero forecasting accuracy benefit. Clean package interfaces allow swapping DuckDB/SQLite for PostgreSQL or Prefect later.

### ADR-002: Public-Domain Direct Macro Feeds vs. FRED API
- **Context:** Draft PRD v0.1 listed FRED API for US macro/yields/dollar series.
- **Options:**
  - *Option A (Chosen):* Direct public-domain sources: **U.S. Treasury XML/Fiscal Data**, **Federal Reserve Board H.10/H.15**, **BLS v2 API**, **CFTC Socrata (`72hh-3qpy`)**, **World Bank Pink Sheet (CC BY 4.0)**.
  - *Option B (Alternative):* FRED API.
- **Decision:** **Option A (Mandatory).**
- **Rationale:** FRED's Terms of Use explicitly prohibit ML/AI training (`stlouisfed.org`, verified 2026-12-06). Option A removes legal contamination while keeping zero data cost.

### ADR-003: DuckDB + Parquet + SQLite (or PostgreSQL) vs. TimescaleDB
- **Context:** Need fast time-series/as-of joins for feature generation plus strict append-only transactional integrity for the Forecast Ledger.
- **Options:**
  - *Option A (Chosen):* **Parquet + DuckDB** for immutable raw/normalized/feature time-series analytics, paired with **SQLite (WAL mode) or single-node PostgreSQL** for relational metadata, `IngestionRun`, `ModelVersion`, and immutable `Forecast` / `ForecastOutcome` ledger.
  - *Option B (Alternative):* PostgreSQL + TimescaleDB for everything.
- **Decision:** **Option A (DuckDB + Parquet + SQLite/PostgreSQL).**
- **Rationale:** DuckDB reads Parquet directly with zero-server `ASOF JOIN` support ideal for point-in-time macro/COT alignment, while SQLite/PostgreSQL cleanly enforces foreign keys and append-only ledger triggers.

### ADR-004: Streamlit Workbench vs. React/Next.js Frontend in MVP
- **Context:** Need interactive Plotly charts, quantile fan overlays, scorecard tables, and data-health inspection quickly.
- **Options:**
  - *Option A (Chosen):* **Streamlit** talking to **FastAPI** (clean API boundary preserved).
  - *Option B (Alternative):* Custom React / Next.js SPA.
- **Decision:** **Option A for Phase 1–2 MVP; Option B only in Stage B/C if multi-user UI polish is needed.**
- **Rationale:** Cuts frontend build time by ~70% while validating whether models actually beat baselines. Because Streamlit reads via the FastAPI service layer, migrating to React later requires zero backend changes.

### ADR-005: Roll-Adjusted Log Returns + COMEX/INR Decomposition vs. Raw MCX INR Price
- **Context:** MCX Gold/Silver contracts expire monthly/bimonthly, and India customs duty jumped `15% → 6% (Jul 2024) → 15% (May 2026)`.
- **Options:**
  - *Option A (Chosen):* Target within-contract roll-adjusted **log returns** ($h \in \{1, 5, 20\}$ trading days) + explicit **COMEX × USD/INR × Duty** parity features.
  - *Option B (Alternative):* Direct regression on raw unadjusted continuous INR price levels.
- **Decision:** **Option A (Mandatory).**
- **Rationale:** Option B suffers severe non-stationarity, roll discontinuities, and policy-shock confounding.

### ADR-006: Lightweight Relational Experiment Log vs. Standalone MLflow Server
- **Context:** Need full experiment reproducibility (hyperparameters, git commit, dataset cutoff, metrics) without heavy background infrastructure.
- **Options:**
  - *Option A (Chosen):* `EXPERIMENT_RUN` table in SQLite/PostgreSQL + immutable JSON/Parquet evaluation artefacts on disk.
  - *Option B (Alternative):* Dedicated MLflow tracking server + artifact store.
- **Decision:** **Option A for Stage A MVP.**
- **Rationale:** Eliminates another daemon/port while capturing 100% of lineage fields required by `EV-010` and `AC-005`. Can mirror to MLflow in Stage B/C if team collaboration grows.

### ADR-007: Pluggable Forecasting Engine SPI & Shadow Challenger Tournament
- **Context:** The owner requires a superior forecasting engine that remains cleanly pluggable so better algorithms (GBDT, CatBoost, neural/foundation time-series models, or ensembles) can be plugged in or swapped without rewriting the platform.
- **Options:**
  - *Option A (Hardcoded Model Scripts):* Separate scripts per model tightly coupled to feature/ledger code.
  - *Option B (Chosen — In-Process Python `ForecastEngine` SPI + Registry + Shadow Mode):* Define a strict abstract Protocol (`cie.engine.spi.ForecastEngine`) with plugin discovery (`engines.yaml` / Python entry points), shared Conformal Calibration wrapper, and parallel `CHAMPION + SHADOW` daily execution into the immutable ledger.
  - *Option C (Always Out-of-Process Microservice per Model):* Separate Docker container + gRPC/REST server per model.
- **Decision:** **Option B for Stage A/B**, designed with serializable DTO inputs/outputs so a future heavyweight model (e.g., GPU deep learning) can sit behind an `ExternalHTTPForecastEngine` adapter implementing the exact same SPI (bridging to Option C only when needed).
- **Rationale:** Gives true plug-and-play algorithm agility, prevents unfair model comparisons by running Shadow challengers on identical snapshots, and keeps local operational simplicity.

---

## 5. Draw.io Editable Architecture Diagrams

Visual editable source diagrams corresponding to this architecture live in `docs/diagrams/`:
- [01-system-context-c4.drawio](file:///c:/Users/ANIL/Downloads/Antigravity-Play/CommodityPredictionEngine/docs/diagrams/01-system-context-c4.drawio)
- [02-container-system-architecture.drawio](file:///c:/Users/ANIL/Downloads/Antigravity-Play/CommodityPredictionEngine/docs/diagrams/02-container-system-architecture.drawio)

---

## 6. Deployment Stages & Trust Boundaries

| Stage | Hosting | Network Exposure | Permitted Data Feeds | Auth & Compliance |
|---|---|---|---|---|
| **Stage A (Current Target)** | Local Windows/Docker (`127.0.0.1` only) | None (localhost) | MCX Bhavcopy, personal Broker API, Public Domain US/WB feeds | `.env` / OS keyring; strictly private personal research |
| **Stage B (Controlled Single-User)** | Private VPS / Tailscale VPN | Authenticated owner only | Add licensed COMEX/FX tier (e.g., Databento / Alpha Vantage paid) if needed | TLS + basic auth/SSO + encrypted backups |
| **Stage C (External / Commercial)** | Cloud managed | Public internet | **Requires** MCX/TrueData vendor license, FBIL/FX commercial license, **SEBI RA/IA registration & legal sign-off** | Full RBAC, audit logs, SEBI disclaimers, rate limits |
