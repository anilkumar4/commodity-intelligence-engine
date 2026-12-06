"""Pluggable EnsembleCombinerEngine: combines constituent P50s first, calibrated post-combination."""

from __future__ import annotations

from typing import Any

import pandas as pd

from cie.domain.errors import EnginePluginError
from cie.domain.models import DriverAttribution
from cie.engine.spi import EngineArtefact, EngineCapabilities, EngineOutput


class EnsembleCombinerEngine:
    engine_id = "ensemble_m3"
    version = "1.0.0"
    # supports_quantiles=False ensures post-combination Volatility-Normalized ACI calibrates bounds!
    capabilities = EngineCapabilities(supports_quantiles=False, supports_explanations=True)

    def __init__(self) -> None:
        self._registry: Any = None

    def set_registry(self, registry: Any) -> None:
        self._registry = registry

    def fit(
        self,
        train_df: pd.DataFrame,
        target_col: str,
        horizon_td: int,
        feature_cols: list[str],
        config: dict[str, Any],
    ) -> EngineArtefact:
        if self._registry is None:
            raise EnginePluginError("EnsembleCombinerEngine requires an attached EngineRegistry.")
        constituents: list[str] = list(config.get("constituents", []))
        weights: list[float] = list(config.get("weights", []))
        if not constituents:
            raise EnginePluginError("EnsembleCombinerEngine requires non-empty 'constituents'.")
        if not weights:
            weights = [1.0 / len(constituents)] * len(constituents)
        total_w = sum(weights)
        norm_weights = [float(w / total_w) for w in weights]

        sub_artefacts: list[tuple[Any, EngineArtefact, float]] = []
        for cid, w in zip(constituents, norm_weights, strict=True):
            reg_entry = self._registry.get(cid)
            art = reg_entry.engine.fit(train_df, target_col, horizon_td, feature_cols, reg_entry.params)
            sub_artefacts.append((reg_entry.engine, art, w))

        return EngineArtefact(
            engine_id=self.engine_id,
            version=self.version,
            horizon_td=horizon_td,
            feature_cols=feature_cols,
            payload={"constituents": sub_artefacts},
        )

    def predict(self, feature_row: pd.DataFrame, artefact: EngineArtefact) -> EngineOutput:
        p50_blend = 0.0
        prob_blend = 0.0
        prob_weight = 0.0
        for eng, sub_art, w in artefact.payload["constituents"]:
            out: EngineOutput = eng.predict(feature_row, sub_art)
            p50_blend += w * out.p50_ret
            if out.dir_prob_up is not None:
                prob_blend += w * out.dir_prob_up
                prob_weight += w
        return EngineOutput(
            p50_ret=float(p50_blend),
            p10_ret=None,
            p90_ret=None,
            dir_prob_up=float(prob_blend / prob_weight) if prob_weight > 0 else None,
            metadata={"model": "point_first_ensemble"},
        )

    def explain(self, feature_row: pd.DataFrame, artefact: EngineArtefact) -> list[DriverAttribution]:
        agg: dict[str, float] = {}
        for eng, sub_art, w in artefact.payload["constituents"]:
            for d in eng.explain(feature_row, sub_art):
                agg[d.feature] = agg.get(d.feature, 0.0) + w * d.contribution
        drivers = [
            DriverAttribution(
                feature=feat,
                contribution=val,
                method="Weighted Ensemble Attribution (correlation, not causation)",
            )
            for feat, val in agg.items()
        ]
        return sorted(drivers, key=lambda d: abs(d.contribution), reverse=True)[:5]
