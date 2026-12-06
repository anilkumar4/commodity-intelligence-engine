# Commodity Intelligence Engine (CIE) — Project Charter & Delivery Roadmap

**Document ID:** `CIE-PM-000`  
**Version:** 1.0  
**Date:** 6 December 2026  
**Project Classification:** Personal Daily Probabilistic Research Platform (Stage A)  
**Target Commodities:** MCX Gold (`GOLD`) & MCX Silver (`SILVER`), India  

---

## 1. Mission & Strategic Framing

The **Commodity Intelligence Engine (CIE)** is a quantitative market-research and probabilistic forecasting workbench for **Indian bullion derivatives (MCX Gold and Silver)**, decomposed against **international USD benchmarks (COMEX), USD/INR FX, U.S. macro/rate drivers, CFTC positioning, and Indian customs/tax policy regimes**.

CIE is explicitly built on **evidence over confidence**:
- It forecasts **log-return distributions and calibrated prediction intervals** across 1, 5, and 20 MCX trading days—not "guaranteed price targets."
- Every production forecast is recorded in an **immutable Forecast Accountability Ledger** and scored automatically once its target trading date matures.
- Every dataset is gated by **strict as-of publication timestamps** and **verified data-licensing rules**.

---

## 2. Master Delivery Lifecycle (Stage-Gate Plan)

Per owner direction, delivery is governed across four sequential stages. Each stage ends with an explicit review gate before advancing.

| Stage | Phase Name | Key Deliverables | Exit Gate | Status |
|---|---|---|---|---|
| **Stage 1** | **Discovery, Requirements & Architecture** | `00` Charter, `01` Discovery, `02` PRD v1.0, `03` System Arch, `04` Technical Arch, `05` Detailed App Arch, `06` Sequence & User Flows + 5 `.drawio` diagrams | Complete documentation suite ready for expert/market critique | **Done** |
| **Stage 2** | **Expert & Market Analysis Review** | `07` Stage 2 Expert Review, microstructure/licensing/conformal refinements, v1.0 decision lock | Frozen PRD v1.0 & Architecture v1.0; all DEC-01..DEC-06 locked | **Done** |
| **Stage 3** | **Specs, Stories & Operational Guides** | `08` Feature Specs & User Stories, `09` Test Scenarios, `10` Dev Guide, `11` Tester/QA Guide, `12` Infra/Ops Guide | Sign-off on backlog, test strategy & implementation approval | **Done** |
| **Stage 4** | **Implementation, Verification & CI/CD** | Python modular monolith, data adapters, pluggable `ForecastEngine` SPI, walk-forward baseline study, FastAPI + Streamlit UI, full E2E/feature test pass, Docker artifacts, GitHub Actions CI/CD | All AC-001..AC-011 pass; reproducible baseline report | **Done** |

---

## 3. Document Index (Stage 1 Suite)

| File | Document | Primary Audience |
|---|---|---|
| [00-project-charter-and-roadmap.md](file:///c:/Users/ANIL/Downloads/Antigravity-Play/CommodityPredictionEngine/docs/00-project-charter-and-roadmap.md) | Project Charter, Governance & Stage-Gate Plan | Owner, PM, Architects |
| [01-discovery-documentation.md](file:///c:/Users/ANIL/Downloads/Antigravity-Play/CommodityPredictionEngine/docs/01-discovery-documentation.md) | Discovery, Competitor Benchmark, Data Licensing & Instrument Spec | Owner, Quant Lead, Data Engineer |
| [02-requirements-documentation.md](file:///c:/Users/ANIL/Downloads/Antigravity-Play/CommodityPredictionEngine/docs/02-requirements-documentation.md) | Product Requirements Document (PRD v0.2) & Acceptance Criteria | PM, Engineers, QA |
| [03-system-architecture.md](file:///c:/Users/ANIL/Downloads/Antigravity-Play/CommodityPredictionEngine/docs/03-system-architecture.md) | System Architecture (C4), ADRs & Trust Boundaries | Solution Architect, Security |
| [04-technical-architecture.md](file:///c:/Users/ANIL/Downloads/Antigravity-Play/CommodityPredictionEngine/docs/04-technical-architecture.md) | Technical Stack, Logical Data Model (ERD) & API Contracts | Data/ML Engineers, Backend |
| [05-detailed-application-architecture.md](file:///c:/Users/ANIL/Downloads/Antigravity-Play/CommodityPredictionEngine/docs/05-detailed-application-architecture.md) | Detailed Module Blueprint, Policy State Machines & Config | Developers, ML Engineers |
| [06-sequence-architecture-and-user-flows.md](file:///c:/Users/ANIL/Downloads/Antigravity-Play/CommodityPredictionEngine/docs/06-sequence-architecture-and-user-flows.md) | Sequence Diagrams, User Journeys & UI Wireframe Specs | Frontend/UX, Backend, QA |
| [07-stage2-expert-and-market-review.md](file:///c:/Users/ANIL/Downloads/Antigravity-Play/CommodityPredictionEngine/docs/07-stage2-expert-and-market-review.md) | Stage 2 Expert Audit, Market Microstructure & v1.0 Decision Lock | All Stakeholders |
| [08-feature-specifications-and-user-stories.md](file:///c:/Users/ANIL/Downloads/Antigravity-Play/CommodityPredictionEngine/docs/08-feature-specifications-and-user-stories.md) | Feature Specifications (`FEAT-01`–`08`) & User Stories (`US-001`–`018`) | PM, Developers, QA |
| [09-test-scenarios-and-qa-matrix.md](file:///c:/Users/ANIL/Downloads/Antigravity-Play/CommodityPredictionEngine/docs/09-test-scenarios-and-qa-matrix.md) | Unit, Integration, ML-Leakage & E2E Test Scenarios | QA, ML Engineers |
| [10-developer-guide.md](file:///c:/Users/ANIL/Downloads/Antigravity-Play/CommodityPredictionEngine/docs/10-developer-guide.md) | Developer Setup, Coding Rules & Pluggable Engine Plugin Guide | Developers |
| [11-tester-qa-guide.md](file:///c:/Users/ANIL/Downloads/Antigravity-Play/CommodityPredictionEngine/docs/11-tester-qa-guide.md) | QA Playbooks, Fault Injection & AC-001–AC-011 Sign-off Checklist | QA / Testers |
| [12-infrastructure-and-operations-guide.md](file:///c:/Users/ANIL/Downloads/Antigravity-Play/CommodityPredictionEngine/docs/12-infrastructure-and-operations-guide.md) | Local/Docker Topology, Scheduling, Backups, Recovery & Stage B/C Gates | Ops / Infra |
| [13-run-guide.md](file:///c:/Users/ANIL/Downloads/Antigravity-Play/CommodityPredictionEngine/docs/13-run-guide.md) | Step-by-Step Installation, Demo, Live Run, UI, Diagnostics & Runbook | All Users |
| [diagrams/01-system-context-c4.drawio](file:///c:/Users/ANIL/Downloads/Antigravity-Play/CommodityPredictionEngine/docs/diagrams/01-system-context-c4.drawio) | Editable Draw.io System Context (C4 Level 1) Diagram | All Stakeholders |
| [diagrams/02-container-system-architecture.drawio](file:///c:/Users/ANIL/Downloads/Antigravity-Play/CommodityPredictionEngine/docs/diagrams/02-container-system-architecture.drawio) | Editable Draw.io Container & Subsystem Architecture (C4 Level 2) | Architects, Engineers |
| [diagrams/03-technical-data-flow-erd.drawio](file:///c:/Users/ANIL/Downloads/Antigravity-Play/CommodityPredictionEngine/docs/diagrams/03-technical-data-flow-erd.drawio) | Editable Draw.io Technical Data Flow, Storage & Logical ERD | Data/ML Engineers |
| [diagrams/04-detailed-application-architecture.drawio](file:///c:/Users/ANIL/Downloads/Antigravity-Play/CommodityPredictionEngine/docs/diagrams/04-detailed-application-architecture.drawio) | Editable Draw.io Detailed Module & Quality-Gate State Architecture | Developers, QA |
| [diagrams/05-sequence-and-user-flows.drawio](file:///c:/Users/ANIL/Downloads/Antigravity-Play/CommodityPredictionEngine/docs/diagrams/05-sequence-and-user-flows.drawio) | Editable Draw.io Multi-Page Sequence & End-User Journey Diagrams | Frontend/UX, Backend, QA |

---

## 4. Finalized v1.0 Decisions Tracker (Locked in Stage 2)

| ID | Decision | Priority | Finalized v1.0 Resolution | Status |
|---|---|---|---|---|
| **DEC-01** | Deployment & Usage Boundary | **Closed** | Personal daily probabilistic research platform (Stage A local) | **Locked** |
| **DEC-02** | Primary Forecast Instrument | **Closed** | `MCX:GOLD` & `MCX:SILVER` continuous roll-adjusted EOD (`roll = expiry - 5 TD`, before 3-day tender window) + separate COMEX/INR/CBIC parity series | **Locked** |
| **DEC-03** | Stage A Data Stack & Budget | **Closed** | MCX Bhavcopy + Angel One SmartAPI + Databento `GLBX.MDP3` `ohlcv-1d` ($125 credit / pay-per-GB) + Alpha Vantage `FX_DAILY` + US Treasury + FRB H.10/G.17 + BLS + CFTC `72hh-3qpy` + World Bank | **Locked** |
| **DEC-04** | Local Runtime Packaging | **Closed** | Python 3.11+ (`uv`) + Docker Compose on Windows | **Locked** |
| **DEC-05** | MVP Horizons & Calibration | **Closed** | 1, 5, and 20 MCX trading days; Volatility-Normalized ACI `P10`–`P90` | **Locked** |
| **DEC-06** | MVP UI & Engine SPI | **Closed** | Streamlit + FastAPI; Pluggable `ForecastEngine` SPI + Shadow Tournament | **Locked** |
