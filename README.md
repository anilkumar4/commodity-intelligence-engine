# Commodity Intelligence Engine (CIE)

India-focused probabilistic commodity forecasting and quantitative research workbench for **MCX Gold & Silver**, decomposed against **COMEX (`GC`/`SI`), `USD/INR` (Frankfurter ECB / Alpha Vantage), U.S. Treasury nominal & TIPS real yields, FRB Dollar/Industrial Production, BLS macro releases, CFTC Disaggregated COT, MCX Options (`OPTFUT`) Put-Call Ratio, and Indian CBIC duty regimes**.

- **Architecture & Docs:** See [docs/00-project-charter-and-roadmap.md](docs/00-project-charter-and-roadmap.md), [docs/13-run-guide.md](docs/13-run-guide.md), and [docs/diagrams/](docs/diagrams/).
- **Features & Workbench:**
  - **7 Pluggable Forecast Engines:** `lgbm_quantile_m2` (Champion, ACI), `hgb_quantile_m4` (`feature_set=v2`), `ensemble_m3`, `elastic_net_m1`, `sarimax_b2`, `drift_b1`, `random_walk_b0`.
  - **6-Page Streamlit Research Workbench:** Overview & Signal (with OHLC Candlesticks, Technical Indicators & MCX Lot/Margin Risk Calculator), Live Data & Pipeline, TradingView-style Strategy & Indicator Lab (AST Pine-like formula backtester), Forecast Drivers, Models & Daily Performance (Directional Hit Rate, 80% Coverage, Brier Score, Replay Scoring), and Health & Defects.
- **Stage A Usage:** Local single-user research workbench (`127.0.0.1`). Zero trade execution or automated brokerage order placement.

## Quick Start
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
cie db init
pytest -v
```
