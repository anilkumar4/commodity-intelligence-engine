"""Baseline ForecastEngine plugins: RandomWalk (B0), Drift (B1), and SARIMAX (B2)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX

from cie.domain.models import DriverAttribution
from cie.engine.spi import EngineArtefact, EngineCapabilities, EngineOutput


class RandomWalkEngine:
    engine_id = "random_walk_b0"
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
        lookback = int(config.get("lookback_days", 250))
        y = train_df[target_col].dropna().astype(float).iloc[-lookback:]
        q10 = float(np.quantile(y, 0.10)) if len(y) > 5 else -0.02
        q90 = float(np.quantile(y, 0.90)) if len(y) > 5 else 0.02
        return EngineArtefact(
            engine_id=self.engine_id,
            version=self.version,
            horizon_td=horizon_td,
            feature_cols=[],
            payload={"q10": q10, "q90": q90},
        )

    def predict(self, feature_row: pd.DataFrame, artefact: EngineArtefact) -> EngineOutput:
        return EngineOutput(
            p50_ret=0.0,
            p10_ret=float(artefact.payload["q10"]),
            p90_ret=float(artefact.payload["q90"]),
            dir_prob_up=0.50,
            metadata={"baseline": "random_walk"},
        )

    def explain(self, feature_row: pd.DataFrame, artefact: EngineArtefact) -> list[DriverAttribution]:
        return [
            DriverAttribution(
                feature="random_walk_zero_drift",
                contribution=0.0,
                method="RandomWalk baseline (zero expected return)",
            )
        ]


class DriftEngine:
    engine_id = "drift_b1"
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
        lookback = int(config.get("lookback_days", 250))
        y = train_df[target_col].dropna().astype(float).iloc[-lookback:]
        mu = float(y.median()) if len(y) > 0 else 0.0
        q10 = float(np.quantile(y, 0.10)) if len(y) > 5 else mu - 0.02
        q90 = float(np.quantile(y, 0.90)) if len(y) > 5 else mu + 0.02
        prob_up = float((y > 0).mean()) if len(y) > 0 else 0.5
        return EngineArtefact(
            engine_id=self.engine_id,
            version=self.version,
            horizon_td=horizon_td,
            feature_cols=[],
            payload={"mu": mu, "q10": q10, "q90": q90, "prob_up": prob_up},
        )

    def predict(self, feature_row: pd.DataFrame, artefact: EngineArtefact) -> EngineOutput:
        return EngineOutput(
            p50_ret=float(artefact.payload["mu"]),
            p10_ret=float(artefact.payload["q10"]),
            p90_ret=float(artefact.payload["q90"]),
            dir_prob_up=float(artefact.payload["prob_up"]),
            metadata={"baseline": "trailing_median_drift"},
        )

    def explain(self, feature_row: pd.DataFrame, artefact: EngineArtefact) -> list[DriverAttribution]:
        return [
            DriverAttribution(
                feature="trailing_median_drift",
                contribution=float(artefact.payload["mu"]),
                method="Drift baseline (trailing empirical median)",
            )
        ]


class SarimaxEngine:
    engine_id = "sarimax_b2"
    version = "1.0.0"
    capabilities = EngineCapabilities(supports_quantiles=False, supports_explanations=True)

    def fit(
        self,
        train_df: pd.DataFrame,
        target_col: str,
        horizon_td: int,
        feature_cols: list[str],
        config: dict[str, Any],
    ) -> EngineArtefact:
        order = tuple(int(x) for x in config.get("order", [1, 0, 1]))
        y = train_df[target_col].dropna().astype(float).iloc[-750:]
        exog_cols = [c for c in ("comex_ret_1d_lag", "usdinr_ret_1d") if c in train_df.columns]
        exog = train_df.loc[y.index, exog_cols].fillna(0.0) if exog_cols else None
        try:
            fit_res = SARIMAX(
                y.to_numpy(),
                exog=exog.to_numpy() if exog is not None else None,
                order=order,
                enforce_stationarity=False,
                enforce_invertibility=False,
            ).fit(disp=False, maxiter=50)
            last_pred = float(fit_res.fittedvalues[-1]) if len(fit_res.fittedvalues) else 0.0
            params = {col: float(val) for col, val in zip(exog_cols, fit_res.params[: len(exog_cols)], strict=False)}
            intercept = float(y.mean()) if len(y) else 0.0
        except Exception:
            last_pred = float(y.mean()) if len(y) else 0.0
            params = {c: 0.0 for c in exog_cols}
            intercept = last_pred
        return EngineArtefact(
            engine_id=self.engine_id,
            version=self.version,
            horizon_td=horizon_td,
            feature_cols=exog_cols,
            payload={"params": params, "intercept": intercept, "fallback": last_pred},
        )

    def predict(self, feature_row: pd.DataFrame, artefact: EngineArtefact) -> EngineOutput:
        p = artefact.payload
        est = float(p["intercept"])
        for col, coef in p["params"].items():
            if col in feature_row.columns:
                est += coef * float(feature_row[col].iloc[0])
        return EngineOutput(p50_ret=est, metadata={"model": "sarimax_exog"})

    def explain(self, feature_row: pd.DataFrame, artefact: EngineArtefact) -> list[DriverAttribution]:
        p = artefact.payload
        out = [
            DriverAttribution(
                feature=col,
                contribution=float(coef * float(feature_row[col].iloc[0])) if col in feature_row.columns else 0.0,
                method="SARIMAX exogenous coefficient (correlation, not causation)",
            )
            for col, coef in p["params"].items()
        ]
        return sorted(out, key=lambda d: abs(d.contribution), reverse=True)[:5]
