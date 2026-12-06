"""TradingView-style custom rule & AST formula backtester with MCX transaction costs."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from cie.quant.indicators import evaluate_formula

STRATEGY_PRESETS: dict[str, dict[str, str]] = {
    "ema_cross": {
        "label": "EMA 9 / 21 Trend Crossover",
        "entry_expr": "ema(close, 9) > ema(close, 21)",
        "exit_expr": "ema(close, 9) < ema(close, 21)",
        "description": "Enters long when 9-day EMA crosses above 21-day EMA and exits on cross below.",
    },
    "supertrend": {
        "label": "SuperTrend (10, 3.0) Follow",
        "entry_expr": "supertrend_dir > 0",
        "exit_expr": "supertrend_dir < 0",
        "description": "Long when ATR SuperTrend flips bullish; exits cleanly on bearish flip.",
    },
    "rsi_reversion": {
        "label": "RSI (14) Pullback Reversion",
        "entry_expr": "rsi(close, 14) < 35",
        "exit_expr": "rsi(close, 14) > 65",
        "description": "Buys short-term oversold pullbacks (RSI < 35) and takes profit above RSI 65.",
    },
    "parity_discount_trend": {
        "label": "MCX Import Parity Discount + Trend",
        "entry_expr": "domestic_basis_pct < -0.002 and ema(close, 9) > ema(close, 21)",
        "exit_expr": "domestic_basis_pct > 0.012 or ema(close, 9) < ema(close, 21)",
        "description": "Combines physical MCX discount vs landed COMEX parity with positive short-term momentum.",
    },
}


def run_strategy_backtest(
    market_df: pd.DataFrame,
    *,
    preset: str = "ema_cross",
    entry_expr: str | None = None,
    exit_expr: str | None = None,
    custom_indicator_expr: str | None = None,
    cost_bps_per_leg: float = 4.0,
    initial_capital_inr: float = 100000.0,
) -> dict[str, Any]:
    """Run strictly causal (t-1 signal -> t return) long/flat backtest over OHLCV series."""
    if market_df.empty or len(market_df) < 10:
        raise ValueError("Need at least 10 market rows to run a strategy backtest.")

    df = market_df.sort_values("session_date").reset_index(drop=True).copy()
    if preset in STRATEGY_PRESETS and (not entry_expr or preset != "custom"):
        e_expr = entry_expr.strip() if (entry_expr and entry_expr.strip()) else STRATEGY_PRESETS[preset]["entry_expr"]
        x_expr = exit_expr.strip() if (exit_expr and exit_expr.strip()) else STRATEGY_PRESETS[preset]["exit_expr"]
    else:
        e_expr = (entry_expr or "").strip()
        x_expr = (exit_expr or "").strip()

    if not e_expr or not x_expr:
        raise ValueError("Both entry_expr and exit_expr must be provided.")

    entry_sig = evaluate_formula(e_expr, df).fillna(False).astype(bool).to_numpy()
    exit_sig = evaluate_formula(x_expr, df).fillna(False).astype(bool).to_numpy()

    custom_vals: list[float | None] | None = None
    if custom_indicator_expr and custom_indicator_expr.strip():
        ind_s = evaluate_formula(custom_indicator_expr.strip(), df)
        custom_vals = [round(float(v), 4) if pd.notna(v) else None for v in ind_s.tolist()]

    n = len(df)
    pos = np.zeros(n, dtype=float)
    in_pos = False
    for i in range(n):
        if not in_pos and entry_sig[i]:
            in_pos = True
        elif in_pos and exit_sig[i]:
            in_pos = False
        pos[i] = 1.0 if in_pos else 0.0

    # Strictly causal shift: signal observed at bar t applies to bar t+1 close-to-close return
    active_pos = pd.Series(pos).shift(1).fillna(0.0).to_numpy()
    prices = df["settlement"].astype(float).to_numpy()
    dates = df["session_date"].astype(str).tolist()
    asset_ret = np.zeros(n, dtype=float)
    asset_ret[1:] = (prices[1:] / np.maximum(prices[:-1], 1e-9)) - 1.0

    turnover = np.abs(np.diff(active_pos, prepend=0.0))
    fee = turnover * (float(cost_bps_per_leg) / 10000.0)
    strat_ret = active_pos * asset_ret - fee

    strat_eq = initial_capital_inr * np.cumprod(1.0 + strat_ret)
    bh_eq = initial_capital_inr * np.cumprod(1.0 + asset_ret)

    peak = np.maximum.accumulate(strat_eq)
    dd = (strat_eq / np.maximum(peak, 1e-9)) - 1.0
    max_dd_pct = float(abs(float(np.min(dd))) * 100.0)

    mean_r = float(np.mean(strat_ret))
    std_r = float(np.std(strat_ret))
    down_r = strat_ret[strat_ret < 0.0]
    down_std = float(np.std(down_r)) if len(down_r) > 1 else 0.0
    sharpe = (mean_r / std_r * np.sqrt(252.0)) if std_r > 1e-12 else 0.0
    sortino = (mean_r / down_std * np.sqrt(252.0)) if down_std > 1e-12 else 0.0

    # Extract completed & open trades based on executed `active_pos`
    trades: list[dict[str, Any]] = []
    entry_markers: list[dict[str, Any]] = []
    exit_markers: list[dict[str, Any]] = []
    open_idx: int | None = None
    for i in range(1, n):
        if active_pos[i] > 0.5 and active_pos[i - 1] <= 0.5:
            open_idx = i
            entry_markers.append({"date": dates[i], "price": float(prices[i])})
        elif active_pos[i] <= 0.5 and active_pos[i - 1] > 0.5 and open_idx is not None:
            ep = float(prices[open_idx])
            xp = float(prices[i])
            gross_pct = (xp / ep - 1.0) * 100.0
            net_pct = gross_pct - (2.0 * float(cost_bps_per_leg) / 100.0)
            trades.append(
                {
                    "entry_date": dates[open_idx],
                    "exit_date": dates[i],
                    "entry_price": round(ep, 2),
                    "exit_price": round(xp, 2),
                    "holding_bars": i - open_idx,
                    "net_pnl_pct": round(net_pct, 3),
                }
            )
            exit_markers.append({"date": dates[i], "price": float(prices[i])})
            open_idx = None

    if open_idx is not None:
        ep = float(prices[open_idx])
        xp = float(prices[-1])
        net_pct = (xp / ep - 1.0) * 100.0 - (float(cost_bps_per_leg) / 100.0)
        trades.append(
            {
                "entry_date": dates[open_idx],
                "exit_date": f"{dates[-1]} (open)",
                "entry_price": round(ep, 2),
                "exit_price": round(xp, 2),
                "holding_bars": (n - 1) - open_idx,
                "net_pnl_pct": round(net_pct, 3),
            }
        )

    wins = [t["net_pnl_pct"] for t in trades if t["net_pnl_pct"] > 0]
    losses = [abs(t["net_pnl_pct"]) for t in trades if t["net_pnl_pct"] < 0]
    win_rate = (len(wins) / len(trades) * 100.0) if trades else 0.0
    profit_factor = (sum(wins) / sum(losses)) if losses and sum(losses) > 1e-9 else (99.0 if wins else 0.0)

    net_ret_pct = (strat_eq[-1] / initial_capital_inr - 1.0) * 100.0
    bh_ret_pct = (bh_eq[-1] / initial_capital_inr - 1.0) * 100.0

    curve = []
    for i in range(n):
        row = {
            "date": dates[i],
            "strategy_equity": round(float(strat_eq[i]), 2),
            "buy_hold_equity": round(float(bh_eq[i]), 2),
            "position": int(active_pos[i]),
            "custom_indicator": custom_vals[i] if custom_vals is not None else None,
        }
        curve.append(row)

    return {
        "summary": {
            "preset": preset,
            "entry_expr": e_expr,
            "exit_expr": x_expr,
            "cost_bps_per_leg": float(cost_bps_per_leg),
            "n_bars": n,
            "net_return_pct": round(float(net_ret_pct), 2),
            "buy_hold_return_pct": round(float(bh_ret_pct), 2),
            "excess_return_pct": round(float(net_ret_pct - bh_ret_pct), 2),
            "sharpe_ratio": round(float(sharpe), 2),
            "sortino_ratio": round(float(sortino), 2),
            "max_drawdown_pct": round(float(max_dd_pct), 2),
            "win_rate_pct": round(float(win_rate), 1),
            "profit_factor": round(float(profit_factor), 2),
            "total_trades": len(trades),
            "in_market_pct": round(float(active_pos.mean() * 100.0), 1),
        },
        "equity_curve": curve,
        "trades": trades,
        "entry_markers": entry_markers,
        "exit_markers": exit_markers,
    }
