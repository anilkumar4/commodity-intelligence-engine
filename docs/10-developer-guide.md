# Commodity Intelligence Engine (CIE) — Developer Guide

**Document ID:** `CIE-DEV-010`  
**Version:** 1.0  
**Date:** 6 December 2026  

---

## 1. Local Environment Setup (Stage A)

### Prerequisites
- **Python:** `3.11+`
- **Package Manager:** `uv` (deterministic lockfile `uv.lock`)
- **OS:** Windows 10/11 (PowerShell 5.1+) or Linux/macOS / Docker Desktop

### Setup Commands (Windows PowerShell `.venv` or `uv`)
```powershell
# 1. Create virtual environment & install pinned project + dev tools
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
# (Alternative if uv is installed: uv sync --all-extras)

# 2. Configure local secrets (never commit .env)
Copy-Item .env.example .env

# 3. Initialize SQLite WAL ledger & verify schema
cie db init

# 4. Run full local verification suite
ruff check src tests
mypy src
pytest -v
```

---

## 2. Engineering Conventions & Coding Standards

1. **Strict Layer Boundaries:**
   - `domain/` must have **zero** imports from `adapters/`, `api/`, `ui/`, or `sqlalchemy`.
   - `engine/` must have **zero** imports from `adapters/`, `api/`, or `ui/`; it consumes pure `FeatureFrame` DTOs.
   - `ui/` communicates **exclusively** via FastAPI client DTOs (`api/`)—never query DuckDB or SQLite directly inside Streamlit pages.
2. **Time & Unit Discipline:**
   - Every timestamp persisted to disk or DB **must be timezone-aware UTC** (`*_utc`). Convert to `Asia/Kolkata` only at the UI edge.
   - Never pass unlabeled floats across boundaries; always pair values with `quote_unit` (`INR/10g`, `INR/kg`, `USD/oz`).
3. **Type Safety & Linting:** All public functions require full PEP 484 type annotations (`mypy --strict` on `domain/`, `engine/`, `ledger/`).

---

## 3. How to Plug In a New `ForecastEngine` (Zero-Core-Edit Guide)

CIE's core strength is its **pluggable `ForecastEngine` SPI** (`src/cie/engine/spi.py`). Follow these 4 steps to introduce a new model (e.g., CatBoost, TFT, Foundation Time-Series, or a custom Ensemble):

### Step 1: Implement the `ForecastEngine` Protocol
Create a new plugin module under `src/cie/engine/plugins/<my_engine>.py`:

```python
from cie.engine.spi import DriverAttribution, EngineArtefact, EngineCapabilities, EngineOutput, ForecastEngine

class MySuperiorEngine(ForecastEngine):
    engine_id = "my_superior_v1"
    version = "1.0.0"
    capabilities = EngineCapabilities(
        supports_quantiles=False,       # False -> CIE wraps with Volatility-Normalized ACI automatically
        supports_explanations=True,
        required_feature_version="v1",
    )

    def fit(self, train_df, target_col: str, horizon_td: int, config: dict) -> EngineArtefact:
        ... # Train strictly on train_df (already PIT-gated & purged)

    def predict(self, feature_row, artefact: EngineArtefact) -> EngineOutput:
        ... # Return p50_ret (plus p10_ret/p90_ret if supports_quantiles=True)

    def explain(self, feature_row, artefact: EngineArtefact) -> list[DriverAttribution]:
        ... # Return top contributors with explanation_method label
```

### Step 2: Register in `config/engines.yaml`
```yaml
engines:
  - engine_plugin_id: my_superior_v1
    class_path: cie.engine.plugins.my_superior:MySuperiorEngine
    instruments: [MCX:GOLD:FRONT_CONTINUOUS, MCX:SILVER:FRONT_CONTINUOUS]
    horizons: [1, 5, 20]
    default_role: SHADOW   # Always start in SHADOW mode alongside CHAMPION!
```

### Step 3: Validate in Walk-Forward + Shadow Mode
```powershell
# Run leakage check + expanding-window CV + 24-month holdout
uv run cie backtest --engine my_superior_v1 --instrument MCX:GOLD:FRONT_CONTINUOUS --horizon 5 --seed 42
```

### Step 4: Promote Only After Passing Gate
```powershell
# Atomic pointer promotion (logs AUDIT_LOG; historical Forecast rows untouched)
uv run cie model promote --model-version-id <id> --instrument MCX:GOLD:FRONT_CONTINUOUS --horizon 5
```

> **Note on Heavyweight / GPU Models (Stage B+):** Implement a remote worker serving `POST /fit` and `POST /predict` and point `ExternalHTTPForecastEngine` in `engines.yaml` to it—the rest of CIE stays unchanged.

---

## 4. How to Add a New Data Source Adapter

1. Add source metadata & **verified legal rights** to `config/sources.yaml` (`allow_ml_training`, `allow_commercial_display`, `allow_redistribution`, `expected_cadence`, `max_requests_per_min`).
2. Implement `SourceAdapter` in `src/cie/adapters/<source>.py`:
   - Archive verbatim payload via `RawStore` before parsing.
   - Populate `published_at_utc` accurately (never substitute `observation_date` when a release lag exists, e.g., CFTC or monthly BLS).
3. Add fixture data + unit/integration/leakage tests under `tests/`.

---

## 5. Ledger & Schema Migration Rules

- All SQLite/PostgreSQL schema changes use **Alembic** migrations (`migrations/`).
- **Never** alter or drop SQLite `BEFORE UPDATE` immutability triggers on `FORECAST` without an explicit `AUDIT_LOG` migration rationale.
- Never backfill historical `FORECAST` rows after a model change; backfills apply strictly to `MARKET_OBSERVATION` / `MACRO_OBSERVATION` with `IngestionRun` lineage.

---

## 6. Canonical Typer CLI & CI/CD Reference

| Command | Purpose |
|---|---|
| `uv run cie db init` | Apply Alembic migrations & install SQLite `FORECAST` immutability triggers |
| `uv run cie ingest [--backfill --date YYYY-MM-DD]` | Run license-gated adapters, archive raw Parquet, normalize & evaluate `QualityGate` |
| `uv run cie build-features` | Build versioned `feature_set=v1` Parquet via DuckDB `ASOF JOIN` + leakage checks |
| `uv run cie backtest --engine <id> --instrument <id> --horizon <1|5|20> --seed 42` | Run expanding-window walk-forward CV (20d purge) + 24m holdout report |
| `uv run cie predict` | Run `CHAMPION + SHADOW + BASELINE` tournament for today's `as_of_utc` (aborts if `BLOCKED`) |
| `uv run cie score` | Auto-score all matured `PENDING` forecasts into `FORECAST_OUTCOME` |
| `uv run cie run-daily` | Execute full `00:15 IST` daily workflow: Backup → Ingest → Score → Features → Predict |
| `uv run cie doctor` | Run non-destructive diagnostics (configs, SQLite triggers, DuckDB/Parquet, masked secrets, open defects) |
| `uv run cie defects list / resolve <id>` | Inspect or resolve open quality/ingestion defects (`AUDIT_LOG` tracked) |
| `cie model promote -m <id>` / `cie model rollback -i <inst> -h <1|5|20>` | Atomic `SHADOW <-> CHAMPION` pointer transition + `AUDIT_LOG` entry |
| `uv run cie rebuild-store` | Deterministically rebuild `normalized/` and `features/` from immutable `data/raw/` |

- **CI Pipeline (`.github/workflows/ci.yml`):** Runs `ruff check`, `mypy src`, all 4 `pytest` tiers (`unit`, `integration`, `ml_leakage`, `e2e`) offline on fixtures, and `docker build` verification.
