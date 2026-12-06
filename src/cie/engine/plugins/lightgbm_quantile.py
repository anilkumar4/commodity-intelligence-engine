"""LightGBM Point + Quantile (P10/P50/P90) ForecastEngine plugin with native TreeSHAP."""

from __future__ import annotations

from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd

from cie.domain.models import DriverAttribution
from cie.engine.spi import EngineArtefact, EngineCapabilities, EngineOutput


class LightGBMQuantileEngine:
    engine_id = "lgbm_quantile_m2"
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
        valid = train_df[train_df[target_col].notna()].copy()
        cols = [c for c in feature_cols if c in valid.columns]
        x_df = valid[cols].astype(float).fillna(0.0)
        y_vec = valid[target_col].astype(float).to_numpy()

        common: dict[str, Any] = {
            "n_estimators": int(config.get("n_estimators", 120)),
            "learning_rate": float(config.get("learning_rate", 0.03)),
            "num_leaves": int(config.get("num_leaves", 15)),
            "min_child_samples": int(config.get("min_child_samples", 25)),
            "subsample": float(config.get("subsample", 0.8)),
            "colsample_bytree": float(config.get("colsample_bytree", 0.8)),
            "random_state": int(config.get("random_state", 42)),
            "n_jobs": 1,
            "verbose": -1,
        }

        models: dict[str, lgb.LGBMRegressor] = {}
        for label, alpha in (("p10", 0.10), ("p50", 0.50), ("p90", 0.90)):
            m = lgb.LGBMRegressor(objective="quantile", alpha=alpha, **common)
            m.fit(x_df, y_vec)
            models[label] = m

        resid_std = float(np.std(y_vec - models["p50"].predict(x_df))) if len(y_vec) > 5 else 0.01
        return EngineArtefact(
            engine_id=self.engine_id,
            version=self.version,
            horizon_td=horizon_td,
            feature_cols=cols,
            payload={"models": models, "resid_std": max(resid_std, 1e-4)},
        )

    def predict(self, feature_row: pd.DataFrame, artefact: EngineArtefact) -> EngineOutput:
        cols = artefact.feature_cols
        x_row = feature_row[cols].astype(float).fillna(0.0)
        models: dict[str, lgb.LGBMRegressor] = artefact.payload["models"]
        p10 = float(models["p10"].predict(x_row)[0])
        p50 = float(models["p50"].predict(x_row)[0])
        p90 = float(models["p90"].predict(x_row)[0])
        # Enforce non-crossing quantiles
        lo, mid, hi = sorted((p10, p50, p90))
        from math import erf, sqrt

        resid_std = float(artefact.payload["resid_std"])
        prob_up = 0.5 * (1.0 + erf(mid / (resid_std * sqrt(2.0))))
        return EngineOutput(
            p50_ret=mid,
            p10_ret=lo,
            p90_ret=hi,
            dir_prob_up=float(prob_up),
            metadata={"model": "lightgbm_quantile"},
        )

    def explain(self, feature_row: pd.DataFrame, artefact: EngineArtefact) -> list[DriverAttribution]:
        cols = artefact.feature_cols
        x_row = feature_row[cols].astype(float).fillna(0.0)
        m50: lgb.LGBMRegressor = artefact.payload["models"]["p50"]
        # Native LightGBM TreeSHAP (last column is bias term)
        contribs_raw = m50.predict(x_row, pred_contrib=True)[0]
        drivers = [
            DriverAttribution(
                feature=col,
                contribution=float(val),
                method="TreeSHAP (LightGBM P50, correlation not causation)",
            )
            for col, val in zip(cols, contribs_raw[:-1], strict=False)
        ]
        return sorted(drivers, key=lambda d: abs(d.contribution), reverse=True)[:5]
