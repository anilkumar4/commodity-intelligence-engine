"""Regularized ElasticNet ForecastEngine plugin (interpretable feature baseline)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler

from cie.domain.models import DriverAttribution
from cie.engine.spi import EngineArtefact, EngineCapabilities, EngineOutput


class ElasticNetEngine:
    engine_id = "elastic_net_m1"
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
        valid = train_df[train_df[target_col].notna()].copy()
        cols = [c for c in feature_cols if c in valid.columns]
        x_mat = valid[cols].astype(float).to_numpy()
        y_vec = valid[target_col].astype(float).to_numpy()

        pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", RobustScaler()),
                (
                    "model",
                    ElasticNet(
                        alpha=float(config.get("alpha", 0.01)),
                        l1_ratio=float(config.get("l1_ratio", 0.3)),
                        max_iter=2000,
                        random_state=int(config.get("random_state", 42)),
                    ),
                ),
            ]
        )
        pipe.fit(x_mat, y_vec)
        resid_std = float(np.std(y_vec - pipe.predict(x_mat))) if len(y_vec) > 5 else 0.01
        return EngineArtefact(
            engine_id=self.engine_id,
            version=self.version,
            horizon_td=horizon_td,
            feature_cols=cols,
            payload={"pipeline": pipe, "resid_std": max(resid_std, 1e-4)},
        )

    def predict(self, feature_row: pd.DataFrame, artefact: EngineArtefact) -> EngineOutput:
        cols = artefact.feature_cols
        x_mat = feature_row[cols].astype(float).to_numpy()
        pipe: Pipeline = artefact.payload["pipeline"]
        pred = float(pipe.predict(x_mat)[0])
        resid_std = float(artefact.payload["resid_std"])
        # Smooth normal-CDF proxy probability
        from math import erf, sqrt

        prob_up = 0.5 * (1.0 + erf(pred / (resid_std * sqrt(2.0))))
        return EngineOutput(p50_ret=pred, dir_prob_up=float(prob_up), metadata={"model": "elastic_net"})

    def explain(self, feature_row: pd.DataFrame, artefact: EngineArtefact) -> list[DriverAttribution]:
        cols = artefact.feature_cols
        pipe: Pipeline = artefact.payload["pipeline"]
        x_raw = feature_row[cols].astype(float).to_numpy()
        x_imp = pipe.named_steps["imputer"].transform(x_raw)
        x_scl = pipe.named_steps["scaler"].transform(x_imp)[0]
        coefs = pipe.named_steps["model"].coef_
        contribs = [
            DriverAttribution(
                feature=col,
                contribution=float(c * val),
                method="ElasticNet standardized contribution (correlation, not causation)",
            )
            for col, c, val in zip(cols, coefs, x_scl, strict=False)
        ]
        return sorted(contribs, key=lambda d: abs(d.contribution), reverse=True)[:5]
