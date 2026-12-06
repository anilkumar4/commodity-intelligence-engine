"""Configuration and settings loader for CIE (YAML contracts + environment secrets)."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any

import yaml
from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

from cie.domain.calendar import ExchangeCalendar
from cie.domain.models import DataSourcePolicy, InstrumentSpec, PolicyRegime


class CIESettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    cie_env: str = "stage_a_local"
    cie_root_dir: Path = Path(".")
    cie_data_dir: Path = Path("data")
    cie_db_path: Path = Path("data/db/cie_ledger.db")
    cie_api_url: str = "http://127.0.0.1:8000"

    angel_smartapi_key: SecretStr = SecretStr("")
    angel_client_id: SecretStr = SecretStr("")
    angel_totp_secret: SecretStr = SecretStr("")
    databento_api_key: SecretStr = SecretStr("")
    alphavantage_api_key: SecretStr = SecretStr("")
    bls_api_key: SecretStr = SecretStr("")

    @property
    def config_dir(self) -> Path:
        return self.cie_root_dir / "config"

    @property
    def raw_dir(self) -> Path:
        return self.cie_data_dir / "raw"

    @property
    def normalized_dir(self) -> Path:
        return self.cie_data_dir / "normalized"

    @property
    def features_dir(self) -> Path:
        return self.cie_data_dir / "features"

    @property
    def artefacts_dir(self) -> Path:
        return self.cie_data_dir / "artefacts"

    @property
    def backups_dir(self) -> Path:
        return self.cie_data_dir / "backups" / "db"


def _load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        return dict(yaml.safe_load(fh) or {})


def load_source_policies(config_dir: Path) -> dict[str, DataSourcePolicy]:
    raw = _load_yaml(config_dir / "sources.yaml").get("sources", {})
    return {sid: DataSourcePolicy(source_id=sid, **vals) for sid, vals in raw.items()}


def load_instruments(config_dir: Path) -> dict[str, InstrumentSpec]:
    raw = _load_yaml(config_dir / "instruments.yaml").get("instruments", {})
    return {iid: InstrumentSpec(instrument_id=iid, **vals) for iid, vals in raw.items()}


def load_calendars(config_dir: Path) -> dict[str, ExchangeCalendar]:
    raw = _load_yaml(config_dir / "calendars.yaml").get("calendars", {})
    out: dict[str, ExchangeCalendar] = {}
    for name, body in raw.items():
        holidays = {date.fromisoformat(d) for d in body.get("holidays", [])}
        out[name] = ExchangeCalendar(holidays=holidays)
    return out


def load_policy_regimes(config_dir: Path) -> list[PolicyRegime]:
    rows = _load_yaml(config_dir / "policy_regimes.yaml").get("policy_regimes", [])
    return [PolicyRegime(**row) for row in rows]


def load_engine_configs(config_dir: Path) -> list[dict[str, Any]]:
    return list(_load_yaml(config_dir / "engines.yaml").get("engines", []))
