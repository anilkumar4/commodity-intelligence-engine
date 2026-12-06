# Commodity Intelligence Engine (CIE)

India-focused probabilistic commodity forecasting and quantitative research workbench for **MCX Gold & Silver**, decomposed against **COMEX (`GC`/`SI`), `USD/INR`, U.S. Treasury nominal & TIPS real yields, FRB Dollar/Industrial Production, BLS macro releases, CFTC Disaggregated COT, and Indian CBIC duty regimes**.

- **Architecture & Docs:** See [docs/00-project-charter-and-roadmap.md](docs/00-project-charter-and-roadmap.md), [docs/13-run-guide.md](docs/13-run-guide.md), and [docs/diagrams/](docs/diagrams/).
- **Stage A Usage:** Local single-user research workbench (`127.0.0.1`). Zero trade execution or automated brokerage order placement.

## Quick Start
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
cie db init
pytest
```
