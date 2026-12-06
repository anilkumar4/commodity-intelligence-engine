"""Stage B+ adapter skeleton for external out-of-process / GPU ForecastEngine microservices."""

from __future__ import annotations

from typing import Any

import httpx
import pandas as pd

from cie.domain.errors import EnginePluginError
from cie.domain.models import DriverAttribution
from cie.engine.spi import EngineArtefact, EngineCapabilities, EngineOutput


class ExternalHTTPForecastEngine:
    """Bridges an external HTTP model worker behind the local ForecastEngine SPI."""

    engine_id = "external_http"
    version = "1.0.0"
    capabilities = EngineCapabilities(supports_quantiles=True, supports_explanations=True)

    def fit(
        self,
        train_df: pd.DataFrame,
        target_col: str,
        horizon_td: int,
        feature_cols: list[str],
        config: dict[str, Any],
    ) -> EngineArtefact:
        endpoint = str(config.get("endpoint_url", ""))
        if not endpoint:
            raise EnginePluginError("ExternalHTTPForecastEngine requires 'endpoint_url' in params.")
        return EngineArtefact(
            engine_id=self.engine_id,
            version=self.version,
            horizon_td=horizon_td,
            feature_cols=feature_cols,
            payload={"endpoint_url": endpoint},
        )

    def predict(self, feature_row: pd.DataFrame, artefact: EngineArtefact) -> EngineOutput:
        url = f"{artefact.payload['endpoint_url'].rstrip('/')}/predict"
        payload = {
            "horizon_td": artefact.horizon_td,
            "features": feature_row[artefact.feature_cols].iloc[0].to_dict(),
        }
        try:
            with httpx.Client(timeout=15.0) as client:
                resp = client.post(url, json=payload)
                resp.raise_for_status()
                body = resp.json()
                return EngineOutput(
                    p50_ret=float(body["p50_ret"]),
                    p10_ret=float(body["p10_ret"]) if body.get("p10_ret") is not None else None,
                    p90_ret=float(body["p90_ret"]) if body.get("p90_ret") is not None else None,
                    dir_prob_up=float(body["dir_prob_up"]) if body.get("dir_prob_up") is not None else None,
                )
        except Exception as exc:
            raise EnginePluginError(f"External engine call failed: {exc}") from exc

    def explain(self, feature_row: pd.DataFrame, artefact: EngineArtefact) -> list[DriverAttribution]:
        return []
