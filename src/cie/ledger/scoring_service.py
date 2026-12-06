"""Outcome Auto-Scorer: matches matured PENDING forecasts to realized roll-chained returns."""

from __future__ import annotations

from datetime import UTC, date, datetime

import numpy as np
import pandas as pd
from sqlalchemy import select

from cie.domain.calendar import ExchangeCalendar
from cie.domain.models import ForecastStatus, InstrumentSpec
from cie.ledger.repository import ForecastOutcomeRow, ForecastRow, LedgerRepository
from cie.quant.roll_engine import build_roll_adjusted_series


def _pinball_mean(y: float, q10: float, q50: float, q90: float) -> float:
    vals = []
    for q_hat, alpha in ((q10, 0.10), (q50, 0.50), (q90, 0.90)):
        diff = y - q_hat
        vals.append(max(alpha * diff, (alpha - 1.0) * diff))
    return float(np.mean(vals))


def score_matured_forecasts(
    market_df: pd.DataFrame,
    instruments: dict[str, InstrumentSpec],
    mcx_calendar: ExchangeCalendar,
    repo: LedgerRepository,
    current_mcx_date: date | None = None,
) -> int:
    """Transition matured PENDING forecasts to SCORED and persist ForecastOutcome rows."""
    if market_df.empty:
        return 0

    # Precompute continuous roll-chained series per instrument
    cont_by_inst: dict[str, pd.DataFrame] = {}
    for iid, inst in instruments.items():
        cont = build_roll_adjusted_series(market_df, inst, mcx_calendar)
        if not cont.empty:
            cont_by_inst[iid] = cont.set_index("session_date")

    latest_avail = current_mcx_date or pd.to_datetime(market_df["session_date"]).dt.date.max()
    scored_count = 0
    now_utc = datetime.now(UTC)

    with repo.get_session() as sess:
        pending = sess.scalars(
            select(ForecastRow).where(
                ForecastRow.status == ForecastStatus.PENDING.value,
                ForecastRow.target_date <= latest_avail,
            )
        ).all()

        for fc in pending:
            cont = cont_by_inst.get(fc.instrument_id)
            if cont is None:
                continue
            as_of_d = fc.as_of_utc.date()
            if fc.target_date not in cont.index or as_of_d not in cont.index:
                continue

            # Exact cumulative roll-chained log return strictly after as_of_d up to target_date
            window = cont.loc[(cont.index > as_of_d) & (cont.index <= fc.target_date)]
            if len(window) < fc.horizon_td:
                continue

            actual_ret = float(window["log_ret_1d"].sum())
            actual_price = float(cont.loc[fc.target_date, "settlement"])
            abs_err = abs(actual_ret - fc.pred_log_ret_p50)
            sq_err = (actual_ret - fc.pred_log_ret_p50) ** 2
            pinball = _pinball_mean(actual_ret, fc.pred_log_ret_p10, fc.pred_log_ret_p50, fc.pred_log_ret_p90)
            covered = fc.pred_log_ret_p10 <= actual_ret <= fc.pred_log_ret_p90

            sess.add(
                ForecastOutcomeRow(
                    forecast_id=fc.forecast_id,
                    scored_at_utc=now_utc,
                    actual_price=actual_price,
                    actual_log_ret=actual_ret,
                    abs_err=abs_err,
                    sq_err=sq_err,
                    pinball_loss_mean=pinball,
                    covered_80pct=covered,
                )
            )
            fc.status = ForecastStatus.SCORED.value
            scored_count += 1
        sess.commit()
    return scored_count
