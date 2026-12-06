"""Pure domain models, enums, and licensing contracts for CIE."""

from __future__ import annotations

from datetime import date, datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field


class QualityStatus(StrEnum):
    OK = "OK"
    DEGRADED = "DEGRADED"
    BLOCKED = "BLOCKED"


class EngineRole(StrEnum):
    CHAMPION = "CHAMPION"
    SHADOW = "SHADOW"
    BASELINE = "BASELINE"


class ApprovalState(StrEnum):
    EXPERIMENTAL = "EXPERIMENTAL"
    SHADOW = "SHADOW"
    CHAMPION = "CHAMPION"
    RETIRED = "RETIRED"


class ForecastStatus(StrEnum):
    PENDING = "PENDING"
    SCORED = "SCORED"
    INVALIDATED = "INVALIDATED"
    BLOCKED = "BLOCKED"


class DataSourcePolicy(BaseModel):
    source_id: str
    provider_name: str
    criticality: str
    access_method: str
    expected_cadence: str
    allow_ml_training: bool
    allow_commercial_display: bool
    allow_redistribution: bool
    max_requests_per_min: int = Field(ge=0)
    stale_degrade_days: int = Field(ge=0)
    stale_block_days: int = Field(ge=0)


class InstrumentSpec(BaseModel):
    instrument_id: str
    commodity: str
    venue: str
    symbol: str
    quote_unit: str
    unit_grams: float = Field(gt=0)
    lot_size_grams: int = Field(gt=0)
    tick_size_inr: float = Field(gt=0)
    currency: str
    expiry_cycle: str
    tender_days: int = Field(default=3, ge=1)
    roll_before_tender_days: int = Field(default=2, ge=1)
    roll_before_expiry_days: int = Field(default=5, ge=1)
    roll_rule_version: str
    horizons_td: list[int] = Field(default_factory=lambda: [1, 5, 20])


class PolicyRegime(BaseModel):
    regime_id: str
    commodities: list[str]
    effective_from: date
    effective_to: date
    bcd_pct: float = Field(ge=0.0)
    aidc_pct: float = Field(ge=0.0)
    igst_pct: float = Field(ge=0.0)
    notification_ref: str

    @property
    def total_customs_pct(self) -> float:
        return self.bcd_pct + self.aidc_pct


class MarketObservation(BaseModel):
    obs_id: str
    contract_id: str
    instrument_id: str
    expiry_date: date
    session_date: date
    open: float
    high: float
    low: float
    close: float
    settlement: float
    volume: int = Field(ge=0)
    open_interest: int = Field(ge=0)
    source_id: str
    quality_flag: QualityStatus = QualityStatus.OK
    ingested_at_utc: datetime


class MacroObservation(BaseModel):
    macro_id: str
    series_id: str
    observation_date: date
    published_at_utc: datetime
    vintage_id: str = "v0"
    value: float
    source_id: str


class DriverAttribution(BaseModel):
    feature: str
    contribution: float
    method: str


class ForecastRecord(BaseModel):
    forecast_id: str
    created_at_utc: datetime
    as_of_utc: datetime
    instrument_id: str
    horizon_td: int
    target_date: date
    ref_price: float
    pred_log_ret_p10: float
    pred_log_ret_p50: float
    pred_log_ret_p90: float
    pred_price_p10: float
    pred_price_p50: float
    pred_price_p90: float
    dir_prob_up: float | None = None
    model_version_id: str
    engine_role: EngineRole
    data_quality_flag: QualityStatus
    top_drivers: list[DriverAttribution] = Field(default_factory=list)
    status: ForecastStatus = ForecastStatus.PENDING
    metadata: dict[str, Any] = Field(default_factory=dict)
