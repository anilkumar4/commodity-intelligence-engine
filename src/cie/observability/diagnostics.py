"""Automated system diagnostics (`cie doctor` and `/v1/diagnostics`)."""

from __future__ import annotations

import platform
import sys
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd
from sqlalchemy import text

from cie.config import (
    CIESettings,
    load_calendars,
    load_engine_configs,
    load_instruments,
    load_policy_regimes,
    load_source_policies,
)
from cie.engine.registry import EngineRegistry
from cie.ledger.repository import LedgerRepository


def run_diagnostics(cfg: CIESettings) -> dict[str, Any]:
    """Run non-destructive health, schema, trigger, plugin, Parquet, and defect checks."""
    checks: list[dict[str, str]] = []

    # 1. Config & Engine SPI check
    try:
        policies = load_source_policies(cfg.config_dir)
        insts = load_instruments(cfg.config_dir)
        load_calendars(cfg.config_dir)
        load_policy_regimes(cfg.config_dir)
        registry = EngineRegistry.from_configs(load_engine_configs(cfg.config_dir))
        fred_blocked = not policies["fred_api_prohibited"].allow_ml_training
        checks.append(
            {
                "check": "config_and_plugins",
                "status": "PASS" if fred_blocked else "FAIL",
                "detail": (
                    f"instruments={len(insts)}, engines={len(registry.all_engines())}, fred_ml_blocked={fred_blocked}"
                ),
            }
        )
    except Exception as exc:
        checks.append({"check": "config_and_plugins", "status": "FAIL", "detail": str(exc)})

    # 2. SQLite WAL & Immutability Triggers check
    try:
        repo = LedgerRepository(cfg.cie_db_path)
        repo.init_db()
        with repo.engine.connect() as conn:
            trgs = [
                r[0]
                for r in conn.execute(
                    text("SELECT name FROM sqlite_master WHERE type='trigger' ORDER BY name;")
                ).fetchall()
            ]
            wal = conn.execute(text("PRAGMA journal_mode;")).scalar()
        expected = {
            "trg_audit_no_delete",
            "trg_audit_no_update",
            "trg_forecast_immutable_update",
            "trg_forecast_no_delete",
        }
        ok = expected.issubset(set(trgs)) and str(wal).lower() == "wal"
        checks.append(
            {
                "check": "sqlite_wal_and_triggers",
                "status": "PASS" if ok else "FAIL",
                "detail": f"journal_mode={wal}, triggers={len(trgs)}",
            }
        )
    except Exception as exc:
        checks.append({"check": "sqlite_wal_and_triggers", "status": "FAIL", "detail": str(exc)})

    # 3. Parquet / DuckDB readability check
    mkt_pq = cfg.normalized_dir / "market_observations.parquet"
    macro_pq = cfg.normalized_dir / "macro_observations.parquet"
    try:
        con = duckdb.connect(database=":memory:")
        mkt_row = con.execute(f"SELECT COUNT(*) FROM '{mkt_pq.as_posix()}'").fetchone() if mkt_pq.exists() else None
        macro_row = (
            con.execute(f"SELECT COUNT(*) FROM '{macro_pq.as_posix()}'").fetchone() if macro_pq.exists() else None
        )
        mkt_n = int(mkt_row[0]) if mkt_row else 0
        macro_n = int(macro_row[0]) if macro_row else 0
        con.close()
        checks.append(
            {
                "check": "duckdb_parquet_store",
                "status": "PASS" if mkt_n > 0 else "WARN",
                "detail": f"market_rows={mkt_n}, macro_rows={macro_n}",
            }
        )
    except Exception as exc:
        checks.append({"check": "duckdb_parquet_store", "status": "FAIL", "detail": str(exc)})

    # 4. Secrets presence check (boolean only — never reveal values)
    secret_flags = {
        "angel_smartapi_key": bool(cfg.angel_smartapi_key.get_secret_value()),
        "databento_api_key": bool(cfg.databento_api_key.get_secret_value()),
        "alphavantage_api_key": bool(cfg.alphavantage_api_key.get_secret_value()),
        "bls_api_key": bool(cfg.bls_api_key.get_secret_value()),
    }
    checks.append(
        {
            "check": "api_keys_configured",
            "status": "PASS",
            "detail": ", ".join(f"{k}={'SET' if v else 'UNSET'}" for k, v in secret_flags.items()),
        }
    )

    # 5. Open defects & quarantine count
    open_defects = repo.list_open_defects() if cfg.cie_db_path.exists() else []
    q_dir = cfg.cie_data_dir / "quarantine"
    q_count = len(list(q_dir.rglob("defect_*.dat"))) if q_dir.exists() else 0
    checks.append(
        {
            "check": "open_defects_and_quarantine",
            "status": "WARN" if (open_defects or q_count) else "PASS",
            "detail": f"open_defects={len(open_defects)}, quarantined_payloads={q_count}",
        }
    )

    overall = (
        "FAIL"
        if any(c["status"] == "FAIL" for c in checks)
        else "WARN"
        if any(c["status"] == "WARN" for c in checks)
        else "PASS"
    )
    return {
        "overall_status": overall,
        "runtime": {"python": sys.version.split()[0], "platform": platform.platform(), "pandas": pd.__version__},
        "checks": checks,
        "logs_dir": str(Path("logs").resolve()),
    }
