"""Deterministic MCX front-month contract roll & within-contract return chaining."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from cie.domain.calendar import ExchangeCalendar
from cie.domain.models import InstrumentSpec


def compute_roll_effective_date(
    expiry_date: date,
    calendar: ExchangeCalendar,
    roll_before_expiry_days: int = 5,
) -> date:
    """Return roll cutoff `roll_before_expiry_days` MCX trading days before expiry (outside 3d tender)."""
    return calendar.add_trading_days(expiry_date, -roll_before_expiry_days)


def build_roll_adjusted_series(
    market_df: pd.DataFrame,
    instrument: InstrumentSpec,
    calendar: ExchangeCalendar,
) -> pd.DataFrame:
    """Select active front-month contract per session date and compute strictly within-contract log returns.

    Guarantees:
    - Never computes returns across two different expiry contracts on a roll boundary.
    - Builds a backward-adjusted continuous price series for visualization while keeping exact
      unadjusted active contract settlement as `ref_price` for forecasting & scoring.
    """
    sub = market_df[market_df["instrument_id"] == instrument.instrument_id].copy()
    if sub.empty:
        return pd.DataFrame()

    sub["session_date"] = pd.to_datetime(sub["session_date"]).dt.date
    sub["expiry_date"] = pd.to_datetime(sub["expiry_date"]).dt.date
    sub = sub.sort_values(["contract_id", "session_date"]).reset_index(drop=True)

    # Strictly within-contract 1-day log return
    sub["within_contract_ret_1d"] = sub.groupby("contract_id")["settlement"].transform(
        lambda s: np.log(s.astype(float) / s.astype(float).shift(1))
    )

    # Precompute roll_effective_date per contract
    roll_map = {
        exp: compute_roll_effective_date(exp, calendar, instrument.roll_before_expiry_days)
        for exp in sub["expiry_date"].unique()
    }
    sub["roll_effective_date"] = sub["expiry_date"].map(roll_map)

    # Pick earliest expiry whose roll_effective_date > session_date (fallback >= session_date)
    selected_rows: list[pd.Series] = []
    for s_date, grp in sub.groupby("session_date", sort=True):
        eligible = grp[grp["roll_effective_date"] > s_date].sort_values("expiry_date")
        if eligible.empty:
            eligible = grp[grp["expiry_date"] >= s_date].sort_values("expiry_date")
        if eligible.empty:
            eligible = grp.sort_values("expiry_date", ascending=False)
        chosen = eligible.iloc[0].copy()

        # Next active contract for calendar spread feature
        later = grp[grp["expiry_date"] > chosen["expiry_date"]].sort_values("expiry_date")
        chosen["next_contract_settlement"] = (
            float(later.iloc[0]["settlement"]) if not later.empty else float(chosen["settlement"])
        )
        chosen["days_to_roll"] = calendar.trading_days_between(s_date, chosen["roll_effective_date"])

        # Fallback if chosen contract started trading today and has NaN within-contract return
        if pd.isna(chosen["within_contract_ret_1d"]):
            prev_c = grp[grp["within_contract_ret_1d"].notna()].sort_values("expiry_date")
            chosen["within_contract_ret_1d"] = (
                float(prev_c.iloc[0]["within_contract_ret_1d"]) if not prev_c.empty else 0.0
            )
        selected_rows.append(chosen)

    cont = pd.DataFrame(selected_rows).sort_values("session_date").reset_index(drop=True)
    cont["log_ret_1d"] = cont["within_contract_ret_1d"].fillna(0.0).astype(float)

    # Build backward-adjusted continuous price index anchored to latest active settlement
    latest_px = float(cont["settlement"].iloc[-1])
    rev_rets = cont["log_ret_1d"].iloc[::-1].shift(1, fill_value=0.0).to_numpy(dtype=float)
    cum_rev = np.cumsum(rev_rets)[::-1]
    cont["continuous_adj_price"] = latest_px * np.exp(-cum_rev)
    cont["cal_spread_pct"] = (cont["next_contract_settlement"] - cont["settlement"]) / cont["settlement"]
    return cont
