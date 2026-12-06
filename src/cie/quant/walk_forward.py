"""Expanding-window walk-forward evaluation with 20d purge gap & untouched 24m holdout."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from cie.domain.errors import TemporalLeakageError
from cie.engine.conformal import calibrate_aci_from_residuals
from cie.engine.registry import RegisteredEngine


@dataclass
class WalkForwardMetrics:
    engine_id: str
    horizon_td: int
    n_samples: int
    mae: float
    rmse: float
    mase: float
    pinball_loss: float
    coverage_80pct: float
    mean_width: float
    passed_gate: bool
    brier_score: float = 0.25
    directional_accuracy_pct: float = 50.0


def _pinball(y: np.ndarray, q_hat: np.ndarray, alpha: float) -> float:
    diff = y - q_hat
    return float(np.mean(np.maximum(alpha * diff, (alpha - 1.0) * diff)))


def run_walk_forward(
    feature_df: pd.DataFrame,
    reg_engine: RegisteredEngine,
    feature_cols: list[str],
    horizon_td: int,
    min_train_rows: int = 250,
    step_days: int = 20,
    purge_gap_days: int = 20,
    holdout_rows: int = 250,
    seed: int = 42,
) -> tuple[WalkForwardMetrics, pd.DataFrame, dict[str, Any]]:
    """Evaluate a pluggable ForecastEngine strictly chronologically with purged CV + untouched holdout."""
    np.random.seed(seed)
    target_col = f"target_ret_{horizon_td}d"
    df = feature_df[feature_df[target_col].notna()].sort_values("session_date").reset_index(drop=True)
    if len(df) < min_train_rows + purge_gap_days + 40:
        raise ValueError(f"Insufficient rows ({len(df)}) for walk-forward with horizon={horizon_td}")

    # Enforce strict chronological split: reserve tail `holdout_rows` (capped cleanly on small test sets)
    holdout_n = min(holdout_rows, max(20, len(df) // 5))
    cv_end = len(df) - holdout_n

    preds_p50: list[float] = []
    preds_p10_raw: list[float] = []
    preds_p90_raw: list[float] = []
    prob_ups: list[float] = []
    y_vals: list[float] = []
    sigmas: list[float] = []
    dates: list[Any] = []
    splits: list[str] = []

    def _score_range(start_idx: int, end_idx: int, split_label: str) -> None:
        # Walk forward in blocks of `step_days`, always purging `purge_gap_days` before test fold
        for t in range(start_idx, end_idx, step_days):
            train_end = t - purge_gap_days
            if train_end < min_train_rows:
                continue
            train_slice = df.iloc[:train_end]
            # Leakage assertion: strictly earlier dates only
            if train_slice["session_date"].max() >= df.iloc[t]["session_date"]:
                raise TemporalLeakageError("Walk-forward train slice overlaps evaluation date.")

            art = reg_engine.engine.fit(train_slice, target_col, horizon_td, feature_cols, reg_engine.params)
            fold_end = min(t + step_days, end_idx)
            for k in range(t, fold_end):
                row_df = df.iloc[k : k + 1]
                out = reg_engine.engine.predict(row_df, art)
                preds_p50.append(out.p50_ret)
                preds_p10_raw.append(out.p10_ret if out.p10_ret is not None else out.p50_ret)
                preds_p90_raw.append(out.p90_ret if out.p90_ret is not None else out.p50_ret)
                fallback_prob = 0.5 if out.p50_ret == 0 else (0.6 if out.p50_ret > 0 else 0.4)
                prob_ups.append(float(out.dir_prob_up) if out.dir_prob_up is not None else fallback_prob)
                y_vals.append(float(row_df[target_col].iloc[0]))
                sigmas.append(float(row_df["mcx_rv_20d"].iloc[0]) if "mcx_rv_20d" in row_df else 0.15)
                dates.append(row_df["session_date"].iloc[0])
                splits.append(split_label)

    _score_range(min_train_rows + purge_gap_days, cv_end, "cv")
    _score_range(cv_end, len(df), "holdout")

    y_arr = np.asarray(y_vals, dtype=float)
    p50_arr = np.asarray(preds_p50, dtype=float)
    p10_raw = np.asarray(preds_p10_raw, dtype=float)
    p90_raw = np.asarray(preds_p90_raw, dtype=float)
    prob_arr = np.asarray(prob_ups, dtype=float)
    sig_arr = np.asarray(sigmas, dtype=float)

    use_raw = reg_engine.engine.capabilities.supports_quantiles
    cal_p10, cal_p90, aci_state = calibrate_aci_from_residuals(
        y_true=y_arr,
        p50_pred=p50_arr,
        sigma_20d=sig_arr,
        p10_raw=p10_raw if use_raw else None,
        p90_raw=p90_raw if use_raw else None,
        horizon_td=horizon_td,
    )

    out_df = pd.DataFrame(
        {
            "session_date": dates,
            "split": splits,
            "y_true": y_arr,
            "p10": cal_p10,
            "p50": p50_arr,
            "p90": cal_p90,
            "prob_up": prob_arr,
        }
    )

    eval_df = out_df[out_df["split"] == "holdout"]
    if eval_df.empty:
        eval_df = out_df

    ey = eval_df["y_true"].to_numpy()
    ep50 = eval_df["p50"].to_numpy()
    ep10 = eval_df["p10"].to_numpy()
    ep90 = eval_df["p90"].to_numpy()
    eprob = eval_df["prob_up"].to_numpy()

    mae = float(np.mean(np.abs(ey - ep50)))
    rmse = float(np.sqrt(np.mean((ey - ep50) ** 2)))
    rw_mae = float(np.mean(np.abs(ey)))  # Random walk predicts 0.0 return
    mase = mae / rw_mae if rw_mae > 1e-12 else 1.0
    pinball = float(np.mean([_pinball(ey, ep10, 0.10), _pinball(ey, ep50, 0.50), _pinball(ey, ep90, 0.90)]))
    cov = float(np.mean((ey >= ep10) & (ey <= ep90)))
    width = float(np.mean(ep90 - ep10))
    brier = float(np.mean(((ey >= 0.0).astype(float) - eprob) ** 2))
    dir_acc_pct = float(np.mean((ey >= 0.0) == (ep50 >= 0.0)) * 100.0)
    passed = (mase < 1.0 or reg_engine.engine_plugin_id == "random_walk_b0") and (0.70 <= cov <= 0.90)

    metrics = WalkForwardMetrics(
        engine_id=reg_engine.engine_plugin_id,
        horizon_td=horizon_td,
        n_samples=len(eval_df),
        mae=mae,
        rmse=rmse,
        mase=mase,
        pinball_loss=pinball,
        coverage_80pct=cov,
        mean_width=width,
        passed_gate=passed,
        brier_score=brier,
        directional_accuracy_pct=dir_acc_pct,
    )
    return metrics, out_df, aci_state.to_dict()
