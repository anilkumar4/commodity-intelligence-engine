"""Pluggable ForecastEngine SPI (Service Provider Interface) contracts."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

import pandas as pd

from cie.domain.models import DriverAttribution


@dataclass(frozen=True)
class EngineCapabilities:
    supports_quantiles: bool = False
    supports_explanations: bool = True
    required_feature_version: str = "v1"


@dataclass
class EngineArtefact:
    engine_id: str
    version: str
    horizon_td: int
    feature_cols: list[str]
    payload: Any
    conformal_state: dict[str, Any] = field(default_factory=dict)


@dataclass
class EngineOutput:
    p50_ret: float
    p10_ret: float | None = None
    p90_ret: float | None = None
    dir_prob_up: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class ForecastEngine(Protocol):
    """Unified pluggable interface implemented by every baseline, ML, DL, or ensemble engine."""

    engine_id: str
    version: str
    capabilities: EngineCapabilities

    def fit(
        self,
        train_df: pd.DataFrame,
        target_col: str,
        horizon_td: int,
        feature_cols: list[str],
        config: dict[str, Any],
    ) -> EngineArtefact:
        """Fit engine strictly on PIT training rows."""

    def predict(self, feature_row: pd.DataFrame, artefact: EngineArtefact) -> EngineOutput:
        """Produce point (and optional raw quantile) return forecast for 1 row."""

    def explain(self, feature_row: pd.DataFrame, artefact: EngineArtefact) -> list[DriverAttribution]:
        """Return top feature contributions labelled with explanation method."""
