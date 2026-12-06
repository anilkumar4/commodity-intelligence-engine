"""Scikit-learn HistGradientBoosting Quantile (`hgb_quantile_m4`) ForecastEngine plugin on `feature_set = v2`."""

from __future__ import annotations

from math import erf, sqrt
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from cie.domain.models import DriverAttribution
from cie.engine.spi import EngineArtefact, EngineCapabilities, EngineOutput


class HistGBRQuantileEngine:
    engine_id = "hgb_quantile_m4"
    version = "1.0.0"
    capabilities = EngineCapabilities(
        supports_quantiles=True,
        supports_explanations=True,
        required_feature_version="v2",
    )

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
        x_mat = valid[cols].astype(float).fillna(0.0).to_numpy()
        y_vec = valid[target_col].astype(float).to_numpy()

        common: dict[str, Any] = {
            "max_iter": int(config.get("max_iter", 150)),
            "learning_rate": float(config.get("learning_rate", 0.03)),
            "max_leaf_nodes": int(config.get("max_leaf_nodes", 15)),
            "min_samples_leaf": int(config.get("min_samples_leaf", 25)),
            "l2_regularization": float(config.get("l2_regularization", 1.0)),
            "random_state": int(config.get("random_state", 42)),
        }

        models: dict[str, HistGradientBoostingRegressor] = {}
        for label, q in (("p10", 0.10), ("p50", 0.50), ("p90", 0.90)):
            m = HistGradientBoostingRegressor(loss="quantile", quantile=q, **common)
            m.fit(x_mat, y_vec)
            models[label] = m

        resid_std = float(np.std(y_vec - models["p50"].predict(x_mat))) if len(y_vec) > 5 else 0.01
        col_means = np.mean(x_mat, axis=0) if len(x_mat) else np.zeros(len(cols))
        col_stds = np.std(x_mat, axis=0) if len(x_mat) else np.ones(len(cols))
        return EngineArtefact(
            engine_id=self.engine_id,
            version=self.version,
            horizon_td=horizon_td,
            feature_cols=cols,
            payload={
                "models": models,
                "resid_std": max(resid_std, 1e-4),
                "col_means": col_means,
                "col_stds": np.where(col_stds > 1e-9, col_stds, 1.0),
            },
        )

    def predict(self, feature_row: pd.DataFrame, artefact: EngineArtefact) -> EngineOutput:
        cols = artefact.feature_cols
        x_mat = feature_row[cols].astype(float).fillna(0.0).to_numpy()
        models: dict[str, HistGradientBoostingRegressor] = artefact.payload["models"]
        p10 = float(models["p10"].predict(x_mat)[0])
        p50 = float(models["p50"].predict(x_mat)[0])
        p90 = float(models["p90"].predict(x_mat)[0])
        lo, mid, hi = sorted((p10, p50, p90))
        resid_std = float(artefact.payload["resid_std"])
        prob_up = 0.5 * (1.0 + erf(mid / (resid_std * sqrt(2.0))))
        return EngineOutput(
            p50_ret=mid,
            p10_ret=lo,
            p90_ret=hi,
            dir_prob_up=float(prob_up),
            metadata={"model": "hist_gbr_quantile_v2"},
        )

    def explain(self, feature_row: pd.DataFrame, artefact: EngineArtefact) -> list[DriverAttribution]:
        cols = artefact.feature_cols
        x_vec = feature_row[cols].astype(float).fillna(0.0).to_numpy()[0]
        means: np.ndarray = artefact.payload["col_means"]
        stds: np.ndarray = artefact.payload["col_stds"]
        p50_model: HistGradientBoostingRegressor = artefact.payload["models"]["p50"]
        base_pred = float(p50_model.predict(x_vec.reshape(1, -1))[0])
        # Local baseline-substitution sensitivity for exact feature impact
        attrs: list[DriverAttribution] = []
        for idx, c in enumerate(cols):
            x_pert = x_vec.copy()
            x_pert[idx] = means[idx]
            alt_pred = float(p50_model.predict(x_pert.reshape(1, -1))[0])
            contrib = base_pred - alt_pred
            if abs(contrib) < 1e-9:
                z = (x_vec[idx] - means[idx]) / stds[idx]
                contrib = float(z * 1e-5)
            attrs.append(
                DriverAttribution(
                    feature=c,
                    contribution=float(contrib),
                    method="Local baseline sensitivity (v2)",
                )
            )
        attrs.sort(key=lambda d: abs(d.contribution), reverse=True)
        return attrs[:8]
