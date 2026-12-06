# Commodity Intelligence Engine (CIE) — Discovery Documentation

**Document ID:** `CIE-DISC-001`  
**Version:** 1.0  
**Discovery Date:** 6 December 2026  
**Scope:** Market & Competitor Benchmark, Data Provider & Licensing Feasibility, Indian Instrument Specification, Historical Sample Sufficiency

---

## 1. Evidence & Uncertainty Classification

- **Verified Facts:** Directly observed from official documentation, regulator circulars, or published terms of service checked on **6 December 2026**.
- **Reasoned Recommendations:** Architectural or quantitative conclusions derived from verified facts.
- **Assumptions:** Working parameters subject to Stage 2 expert review (e.g., personal Stage A deployment, daily cadence).
- **Unknowns:** Vendor quotes that require direct sales inquiry (e.g., TrueData, Global Datafeeds, IBJA commercial API, CME DataMine enterprise).

---

## 2. Competitor Capability Benchmark

### 2.1 Market Landscape Summary (Verified 2026-12-06)

| Platform | Category | Commodities & Geographies | Forecasting Horizon & Outputs | Documented Capabilities (Verified) | Apparent Gaps / Caveats vs. CIE |
|---|---|---|---|---|---|
| **ChAI** (`chaipredict.com`) | AI Raw Material Intelligence | Global Metals, Energy, Plastics, Softs, Agri | 1 day to 1 year; point + fan-chart intervals + hedging/parametric risk | ML ingesting macro, FX, speculator activity, freight, weather, news, satellite imagery; human-readable driver weights & sentiment; publishes annual outlook reviews | Enterprise B2B pricing; **India MCX-specific contract/duty-adjusted INR forecasts & open daily forecast-by-forecast ledger not publicly verified** |
| **Metals Focus** (`metalsfocus.com`) | Precious Metals Consultancy | Global Gold, Silver, PGMs | Medium-term bullion forecasts & supply/demand balances | Authoritative physical mine/recycling/industrial balances; authors *World Silver Survey*; client portal | Institutional consultancy; no self-serve daily MCX probabilistic API or public daily scorecard |
| **Fastmarkets / CRU / Platts / WoodMac** | Price Reporting Agencies (PRAs) & Asset Analytics | Global Energy, Metals, Mining, Battery Materials | Spot assessments, cost curves, short-to-long forecasts | Benchmark physical price authority; deep mine-level cost curves (WoodMac/CRU) | High-cost enterprise licences; geared to institutional physical/procurement desks |
| **Beroe** (`beroeinc.com`) | Procurement Intelligence | 22,500+ global price indices | 18-month procurement forecasts | Cost-breakdown structures, *Inflation Watch*, *Beroe abi* AI analyst, *Beroe DataHub* APIs/MCP | Designed for corporate sourcing/budgeting, not daily Indian bullion futures dynamics |
| **Trading Economics** (`tradingeconomics.com`) | Macro & Financial Data/Forecasts | Global macro (300k+ indicators) + major commodities | Next 4 quarters to 3 years | REST/WebSocket API, Excel add-in, global macro-econometric forecasts | **Per-forecast calibrated prediction-interval scorecard & MCX contract specificity not publicly verified** |
| **TradingView / Investing.com / Moneycontrol** | Retail Charting & Market News | Global + MCX continuous/front-month futures | Live/delayed charts, economic calendars, news (no native ML forecast ledger) | Dominant Indian retail stack for MCX charting, COMEX/USD-INR tracking, FOMC/CPI calendars | Descriptive/manual TA only; no calibrated probabilistic forecasting or historical forecast ledger |
| **Streak / Sensibull** | Indian Retail Algo & Options Analytics | Indian equities + MCX Gold/Silver F&O | Rule-based backtesting (Streak); Options Greeks/IV/OI (Sensibull) | Integrated with Indian brokers for MCX technical backtesting and option payoff analysis | Strategy execution & option chains; **not macro/fundamental price-prediction platforms** |

### 2.2 Strategic Takeaway for CIE
- **Do not compete head-on with ChAI or Metals Focus on proprietary alternative data** (satellite mine tracking or paid field surveys).
- **CIE's defensible niche for personal research (and potential future differentiation):**
  1. **India Instrument & Duty Precision:** Explicit separation of MCX INR futures returns from international USD returns, USD/INR FX moves, and CBIC customs-duty/GST regime shifts.
  2. **Probabilistic Calibration:** Reporting P10/P50/P90 quantile intervals with tested empirical coverage rather than naked point targets.
  3. **Immutable Accountability Ledger:** Recording every daily forecast before maturity and scoring realized errors automatically against Random Walk / Drift baselines.

---

## 3. Data-Provider & Licensing Feasibility Matrix (Checked 2026-12-06)

### 3.1 Critical Licensing Discoveries
1. **FRED API ML Prohibition (`stlouisfed.org`):** FRED Terms of Use explicitly prohibit using FRED Services or Content *"in connection with the development or training of any software program or system or machine learning, including, but not limited to, large language models, deep learning, generative artificial intelligence..."*. **Decision:** Exclude FRED from ML training pipelines; source the underlying US government data directly from public-domain federal agencies.
2. **India Customs Duty Regime Shifts (`mmtcpamp.com`, CBIC notifications):** India slashed Gold/Silver customs duty from **15% to 6%** (5% BCD + 1% AIDC) in July 2024, then hiked it back to **15%** (10% BCD + 5% AIDC) effective **13 May 2026**, on top of **3% GST/IGST**. Any historical INR model without a time-stamped duty regime table will mislearn policy shocks as market volatility.
3. **`yfinance` & Commercial Scraper Prohibition:** `yfinance` relies on undocumented Yahoo endpoints; Yahoo ToS forbids automated scraping and commercial ML extraction. **Decision:** Reject `yfinance`.

### 3.2 Approved & Rejected Source Matrix

| Dataset / Metric | Provider | Official Domain & Endpoint Notes | Access & Auth | Cadence & History | ML Training & Commercial Rights | Cost | Disposition |
|---|---|---|---|---|---|---|---|
| **MCX Bullion Bhavcopy** | MCX India | `mcxindia.com` (`Market Data -> Bhavcopy`) | CSV/ZIP/XLS web download; no official REST API | Daily EOD; history back to **Nov 2003** | Informational/personal research; commercial redistribution/mass scraping restricted | Free | **MVP (Stage A Personal)** |
| **MCX Candles (API)** | Angel One SmartAPI | `angelone.in` (`getCandleData`) | REST + WebSocket; API key + 2FA | 1-min to Daily; multi-year daily | Client personal research/trading; no public redistribution | **Free** | **MVP (Stage A Primary API)** |
| **MCX Candles (Alt)** | Zerodha Kite Connect | `kite.trade` | REST + WebSocket; OAuth | 1-min (60d/call) to Daily | Client personal research/trading; no public redistribution | **₹500/mo** (rebated if brokerage ≥ ₹2k/mo) | **Backup** |
| **MCX Authorized Vendor** | TrueData / GFDL | `truedata.in` / `globaldatafeeds.in` | REST / WebSocket / CSV | Tick, 1-min, EOD; multi-year | Exchange-authorized; commercial SaaS requires MCX reporting | **Quote required** | **Stage B/C Upgrade** |
| **COMEX `GC` / `SI` EOD** | Databento / CME DataMine | `databento.com` (`GLBX.MDP3` `ohlcv-1d`) / `cmegroup.com` | REST / Python `databento` client; T+1 EOD | **Pay-as-you-go ($0/mo sub)** back to **June 2010**; licensed non-display/ML; no raw redistribution | **$0/mo fixed**; pay-per-GB (~$125 free sign-up credit); CME: **Quote** | **MVP Approved** (Stage A low/zero-cost licensed COMEX feed) |
| **Alpha Vantage (`FX_DAILY`)** | Alpha Vantage | `alphavantage.co` (`function=FX_DAILY&outputsize=full`) | REST JSON (free API key) | Daily `USD/INR` (**20+ yr history**); 25 req/day free (needs 1/day) | **Explicitly permits ML/AI workflows**; commercial scale requires paid tier | **Free** (1 call/day) / Paid tiers | **MVP Approved** (Primary daily `USD/INR` feed, cross-checked vs FRB H.10) |
| **US Treasury Par Yield Curve** | U.S. Treasury | `home.treasury.gov/.../pages/xml?data=daily_treasury_yield_curve&field_tdr_date_value=[YYYY]` | Open XML / Fiscal Data REST (no key) | Daily (1m–30y); decades | **Public domain** (U.S. Gov work) — ML & commercial allowed | **Free** | **MVP Approved** |
| **US Treasury Real Yield Curve (TIPS)** | U.S. Treasury | `home.treasury.gov/.../pages/xml?data=daily_treasury_real_yield_curve&field_tdr_date_value=[YYYY]` | Open XML feed (paginated `page=0..N`) | Daily (5y–30y real); **2003–present** | **Public domain** — ML & commercial allowed | **Free** | **MVP Approved** (Primary Gold real-rate driver) |
| **FRB H.10 FX & Broad Dollar Index** | Federal Reserve Board | `federalreserve.gov/releases/h10/` | XML / SDMX / CSV | Daily/Weekly (Broad Dollar Index from 2006) | **Public domain** (17 U.S.C. § 105) — ML & commercial allowed | **Free** | **MVP Approved** (Replaces FRED DXY) |
| **FRB G.17 Industrial Production** | Federal Reserve Board | `federalreserve.gov/releases/g17/current/datapackage/g17_data_all.htm` | CSV / SDMX-XML download | Monthly; multi-decade (revised periodically) | **Public domain** — ML & commercial allowed | **Free** | **MVP Approved** (Silver industrial proxy; log revisions) |
| **US CPI, PPI, Employment** | U.S. BLS | `bls.gov` (API v1/v2) | REST JSON (v2 free key: 500 q/day) | Monthly; multi-decade | **Public domain** (citation + retrieval date + disclaimer required) | **Free** | **MVP Approved** |
| **CFTC COT (Disaggregated)** | U.S. CFTC | `publicreporting.cftc.gov/resource/72hh-3qpy.json` (Futures) / `kh3c-gbw2.json` (Combined) | Socrata SODA REST / CSV | Weekly (Tue snapshot, **released Fri 15:30 ET**) | **Public domain** — ML & commercial allowed | **Free** | **MVP Approved** (Enforce Fri release lag) |
| **World Bank Pink Sheet** | World Bank | `worldbank.org/en/research/commodity-markets` (`CMO-Historical-Data-Monthly.xlsx`) | Direct Excel download | Monthly/Annual back to **1960** | **CC BY 4.0** (commercial & adaptation with attribution) | **Free** | **MVP Approved** |
| **FBIL / RBI USD-INR** | FBIL / RBI / NSE | `fbil.org.in` / `rbi.org.in` | Web UI / CSV (no official REST API) | Daily ~1:30 PM IST; back to **2003** | FBIL prohibits commercial use without written consent | Free (viewing) | **Stage A reference only**; use paid FX API for commercial |
| **IBJA Domestic Spot** | IBJA | `indiagoldratesapi.com` | Paid REST API | Twice daily (AM/PM) | Internal use under paid API; no reselling | **Quote required** | **Phase 4** |
| **LBMA Benchmarks** | IBA / LBMA | `lbma.org.uk` / `ice.com` | ICE Data API | Daily/Twice-daily | Strict commercial IP license required (`iba-licensing@ice.com`) | **Quote required** | **Rejected for MVP** |
| **FRED API / `yfinance` / WGC / Silver Inst.** | St. Louis Fed / Yahoo / WGC / SI | `stlouisfed.org`, `finance.yahoo.com`, `gold.org`, `silverinstitute.org` | Various | Various | **ML training / scraping / commercial prohibited** | Free/Login | **REJECTED for ML pipeline** |

---

### 3.3 Publication Delay, Update Cadence & Revision Risks

| Source | Update Schedule | Publication Delay | Known Quality / Revision Risks |
|---|---|---|---|
| **MCX Bhavcopy / SmartAPI** | Mon–Fri EOD (~00:15 IST next day / post-close) | 15–45 min after close | **DST shift:** Close moves between **23:30 IST** (US DST ON) and **23:55 IST** (US DST OFF); Muhurat/special sessions; occasional provisional vs final OI updates |
| **COMEX EOD (Databento/CME)** | Mon–Fri post-13:30 ET settlement | Near EOD | **Clock overlap:** COMEX winter settlement (`18:30 UTC`) lands *after* MCX winter close (`18:25 UTC`) — must lag same-day COMEX settlement to `t-1` for MCX forecasting |
| **US Treasury Nominal & Real Yields** | US business days ~15:30–18:00 ET | Same US evening (~20:30–23:00 UTC) | US bond holidays differ from MCX holidays; zero post-publication revisions for par/real CMT curves |
| **FRB H.10 FX / Dollar Index** | Weekly release covering prior daily obs | ~1–4 business days lag depending on H.10 weekly cycle | Because H.10 updates weekly, live daily USD/INR & DXY proxy requires daily FX feed (SmartAPI/Alpha Vantage) while H.10 anchors historical public-domain training |
| **BLS CPI / Employment & FRB G.17** | Monthly (~08:30 ET release; G.17 mid-month) | 2–6 weeks after reference month | **Data revisions:** Employment & Industrial Production revise for 2–3 months; MVP must store `published_at_utc` & `vintage_id` and disclose monthly revision caveat |
| **CFTC Disaggregated COT** | Weekly Friday 15:30 ET (`20:30 UTC`) | 3 days after Tuesday open-interest snapshot | **Strict leak hazard:** Never index by Tuesday snapshot date; gate strictly by Friday `20:30 UTC` |
| **World Bank Pink Sheet** | Monthly (early month) | ~1 month | Monthly averages only; unsuitable for 1-day timing, useful for multi-month context |

---

## 4. Recommended Instrument & Price Semantics for India

### 4.1 Verified MCX Contract Specifications (`mcxindia.com`, checked 2026-12-06)

| Contract | Symbol | Lot Size | Quote Unit | Tick Size | Expiry Cycle | Settlement | Hours (IST) |
|---|---|---|---|---|---|---|---|
| **Gold Standard** | `GOLD` | 1 kg | INR per 10 grams | ₹1 (₹100/lot) | Monthly (last business day of expiry month) | Physical delivery | 09:00–23:30 (Summer DST) / **09:00–23:55** (Winter) |
| **Gold Mini** | `GOLDM` | 100 g | INR per 10 grams | ₹1 (₹10/lot) | Monthly | Physical/spec per circular | Same |
| **Silver Standard** | `SILVER` | 30 kg | INR per 1 kg | ₹1 (₹30/lot) | Bimonthly | Physical delivery | Same |
| **Silver Mini** | `SILVERM` | 5 kg | INR per 1 kg | ₹1 (₹5/lot) | Designated cycle | Physical/spec per circular | Same |

*(Pre-market special session runs 08:45–08:59 IST. All `as_of_utc` cutoffs must reference `calendars.yaml` with US DST transition rules.)*

### 4.2 Gold vs. Silver Structural Driver Differences
- **MCX Gold:** Dominated by **US 10Y Real Yields (TIPS)**, **USD strength (Broad Dollar Index)**, **USD/INR exchange rate**, **CFTC Managed Money net positioning**, central-bank/macro safe-haven flows, and **Indian import duty + GST**.
- **MCX Silver:** Exhibits **~1.3×–1.8× higher realized volatility** than Gold (requires wider conformal intervals), tracks Gold strongly, plus carries a major **industrial/manufacturing beta** (solar/electronics proxy via **FRB G.17 Industrial Production** and **Gold/Silver ratio** mean-reversion dynamics).

### 4.2 Target Construction Rules
1. **Primary Tradable Targets:** `MCX:GOLD:FRONT_CONTINUOUS` and `MCX:SILVER:FRONT_CONTINUOUS` built from daily **Settlement prices** (fallback: Close if settlement absent, flagged).
2. **Deterministic Roll Rule (No Roll-Gap Leakage):**
   - MCX bullion follows a **3-working-day staggered delivery tender period** ending on expiry, where delivery margins jump to `max(3% + 5d 99% VaR, 25%)`.
   - Switch from active front-month contract $C_1$ to next contract $C_2$ **2 trading days prior to tender start** (= **5 MCX trading days prior to expiry**), keeping all positions cleanly outside the tender window.
   - Compute daily log return **strictly within the same contract ID**: $r_t = \ln(P_t(C_k) / P_{t-1}(C_k))$. On roll day $t_{\text{roll}}$, $r_{t_{\text{roll}}}$ uses $C_1$ if $P_{t-1}(C_1)$ and $P_t(C_1)$ exist, or $C_2$ using $P_{t-1}(C_2)$ and $P_t(C_2)$ — **never** $\ln(P_t(C_2)/P_{t-1}(C_1))$.
3. **Separate Parity Reference Series (`CALC:COMEX_INR_PARITY`):**
   - Calculated explicitly as:
     $$\text{Parity}_{\text{INR}} = \text{COMEX}_{\text{USD/oz}} \times \frac{\text{Unit Grams}}{31.1034768} \times \text{USD/INR} \times (1 + \text{BCD}_t + \text{AIDC}_t) \times (1 + \text{IGST}_t)$$
   - Always displayed as **Calculated Import Parity** and never conflated with MCX settlement or IBJA retail spot.
   - Enables decomposition of MCX returns into **Global Bullion Factor + FX Factor + Domestic Basis/Duty Factor**.

---

## 5. Historical Sample Sufficiency Assessment

- **MCX Bhavcopy Depth:** Available from **November 2003** (~23 years / ~5,700+ trading days as of Dec 2026).
- **FRB Broad Dollar Index (`DTWEXBGS`):** Available from **2006** (~20 years / ~5,000+ US business days).
- **US Treasury Par Yields & BLS CPI/Employment & CFTC Disaggregated COT:** Multi-decade (CFTC Disaggregated begins 2006; Legacy goes further back).
- **Sufficiency Conclusion:** Using a common aligned window from **January 2007 to December 2026 (~20 years, ~5,000 MCX trading days)** provides:
  - **Initial training window:** 2007–2015 (~2,250 trading days).
  - **Walk-forward validation window:** 2016–2024 (~2,250 trading days).
  - **Untouched final holdout:** **Dec 2024 – Dec 2026 (~500 trading days)**, which spans both the post-July-2024 6% duty era and the May 2026 15% duty hike shock—an ideal stress test.
  - **Statistical constraint:** With ~5,000 daily observations (and only ~250 non-overlapping 20-day blocks), deep neural nets are prone to overfitting; **regularized linear models + gradient-boosted trees (LightGBM) + conformal intervals** are sample-efficient and verifiable.

---

## 6. Operating Cost Estimate (`DISC-014`) & Differentiator Prioritization (`DISC-015`)

### 6.1 Indicative Operating Cost Scenarios (Verified vs. Unknown Quotes)

| Cost Component | Stage A (Local Personal MVP) | Stage B (Private VPS + Clean Feeds) | Stage C (Commercial — Quote Required) |
|---|---|---|---|
| **MCX Data** | ₹0 (Bhavcopy + Angel One SmartAPI) or ₹500/mo (Kite) | ₹0–₹500/mo (personal) | TrueData / GFDL enterprise + MCX vendor fees (**Quote required**) |
| **COMEX & Global Macro/FX** | ₹0 (Treasury, FRB, BLS, CFTC, World Bank) + optional Databento historical pay-per-GB (~$5–$30 one-time EOD) | Paid Alpha Vantage / Twelve Data or Databento historical | CME DataMine + IBA/LBMA + FBIL commercial licences (**Quote required**) |
| **Compute & Storage** | ₹0 (local workstation, < 1 GB storage) | ~₹800–₹2,500/mo ($10–$30/mo single VPS) | Cloud HA + managed PostgreSQL + observability |
| **LLM / News APIs** | ₹0 (deferred to Phase 3/5) | Optional ~$10–$50/mo if Phase 3/5 enabled | Licensed news feed (Dow Jones/Reuters/etc.) + LLM tokens |
| **Legal / SEBI Compliance** | ₹0 (private personal research only) | ₹0 (strictly private single-user) | Indian securities counsel + SEBI RA/IA registration (**Required**) |

### 6.2 Differentiator Prioritization Matrix

| Candidate Differentiator | User Value | Data Dependency & Legal Risk | Validation Experiment | Priority |
|---|---|---|---|---|
| **Immutable Forecast Ledger + Auto-Scorer** | Prevents hindsight bias; proves real edge | Low (internal DB only; zero licence risk) | Verify 100% immutability & zero-drift scoring | **P0 (MVP)** |
| **Data Health & Block/Degrade Monitor** | Prevents garbage-in forecasts | Low (pipeline metadata) | Simulate stale COMEX/MCX feed & verify block | **P0 (MVP)** |
| **India Duty/FX/COMEX Parity Decomposition** | Explains local vs global moves (`6%` vs `15%` duty) | Medium (CBIC duty table + FX + COMEX) | Ablation: features with vs without parity/basis | **P0 (MVP)** |
| **Conformal Prediction Intervals** | Honest uncertainty bounds (`P10`–`P90`) | Low (rolling residuals) | Check 80% empirical coverage on 24m holdout | **P0 (MVP)** |
| **Market Regime Intelligence** | Explains volatility regimes | Medium (risk of regime overfitting) | Offline HMM/vol-bucket test vs static weights | **P1 (Phase 3)** |
| **Event Intelligence (News/LLM)** | Explains sudden geopolitical spikes | High (news copyright + LLM hallucination risk) | Ablation: event features vs price+macro-only | **P1 (Phase 3)** |
| **Scenario Lab** | Conditional macro stress testing | High (OOD & causal misinterpretation risk) | Sensitivity & OOD guardrail verification | **P1 (Phase 4)** |
| **Research Copilot** | Natural-language Q&A over ledger | Medium (prompt injection & tool-grounding) | Grounded SQL/tool test suite | **P2 (Phase 5)** |
