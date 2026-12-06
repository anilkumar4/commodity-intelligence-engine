"""Volatility-Normalized Adaptive Conformal Inference (ACI) for calibrated prediction intervals."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class ACIConformalState:
    alpha_target: float = 0.20  # 80% nominal coverage
    gamma: float = 0.05
    alpha_t: float = 0.20
    q_hat: float = 1.28  # ~80% standard normal quantile fallback
    window_scores: list[float] | None = None

    def to_dict(self) -> dict:
        return {
            "alpha_target": self.alpha_target,
            "gamma": self.gamma,
            "alpha_t": self.alpha_t,
            "q_hat": self.q_hat,
            "window_scores": list(self.window_scores or []),
        }

    @classmethod
    def from_dict(cls, raw: dict) -> ACIConformalState:
        return cls(
            alpha_target=float(raw.get("alpha_target", 0.20)),
            gamma=float(raw.get("gamma", 0.05)),
            alpha_t=float(raw.get("alpha_t", 0.20)),
            q_hat=float(raw.get("q_hat", 1.28)),
            window_scores=list(raw.get("window_scores", [])),
        )


def calibrate_aci_from_residuals(
    y_true: np.ndarray,
    p50_pred: np.ndarray,
    sigma_20d: np.ndarray,
    p10_raw: np.ndarray | None = None,
    p90_raw: np.ndarray | None = None,
    alpha_target: float = 0.20,
    gamma: float = 0.05,
    window: int = 250,
    horizon_td: int = 1,
) -> tuple[np.ndarray, np.ndarray, ACIConformalState]:
    """Run online Volatility-Normalized ACI over validation sequence and return calibrated bounds + state."""
    n = len(y_true)
    eps = 1e-4
    scale = np.maximum(sigma_20d * np.sqrt(horizon_td / 252.0), eps)

    lo_base = p50_pred if p10_raw is None else np.minimum(p10_raw, p50_pred)
    hi_base = p50_pred if p90_raw is None else np.maximum(p90_raw, p50_pred)

    alpha_t = alpha_target
    scores: list[float] = []
    cal_lo = np.zeros(n, dtype=float)
    cal_hi = np.zeros(n, dtype=float)

    for i in range(n):
        if len(scores) >= 20:
            q_level = float(np.clip(1.0 - alpha_t, 0.05, 0.99))
            q_hat = float(np.quantile(scores[-window:], q_level))
        else:
            q_hat = 1.28 if p10_raw is None else 0.50

        cal_lo[i] = lo_base[i] - q_hat * scale[i]
        cal_hi[i] = hi_base[i] + q_hat * scale[i]

        err = 1.0 if (y_true[i] < cal_lo[i] or y_true[i] > cal_hi[i]) else 0.0
        nonconf = max(lo_base[i] - y_true[i], y_true[i] - hi_base[i], 0.0) / scale[i]
        scores.append(float(nonconf))
        alpha_t = float(np.clip(alpha_t + gamma * (alpha_target - err), 0.01, 0.50))

    final_q = float(np.quantile(scores[-window:], np.clip(1.0 - alpha_t, 0.05, 0.99))) if len(scores) >= 20 else 1.28
    state = ACIConformalState(
        alpha_target=alpha_target,
        gamma=gamma,
        alpha_t=alpha_t,
        q_hat=final_q,
        window_scores=scores[-window:],
    )
    return cal_lo, cal_hi, state


def apply_aci_bounds(
    p50: float,
    sigma_20d_annual: float,
    horizon_td: int,
    state: ACIConformalState,
    p10_raw: float | None = None,
    p90_raw: float | None = None,
) -> tuple[float, float]:
    """Apply calibrated ACI multiplier to a single live forecast."""
    scale = max(sigma_20d_annual * float(np.sqrt(horizon_td / 252.0)), 1e-4)
    lo_base = p50 if p10_raw is None else min(p10_raw, p50)
    hi_base = p50 if p90_raw is None else max(p90_raw, p50)
    return float(lo_base - state.q_hat * scale), float(hi_base + state.q_hat * scale)
