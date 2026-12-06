"""Data quality invariants, outlier flagging, and OK/DEGRADED/BLOCKED forecast gate."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Any

import numpy as np
import pandas as pd

from cie.domain.calendar import ExchangeCalendar
from cie.domain.models import DataSourcePolicy, QualityStatus


@dataclass
class QualityIssue:
    source_id: str
    rule_code: str
    severity: str  # WARN | DEGRADE | BLOCK
    detail: str
    session_date: date | None = None


@dataclass
class QualityGateResult:
    status: QualityStatus
    issues: list[QualityIssue] = field(default_factory=list)
    lagged_sources: dict[str, int] = field(default_factory=dict)


class QualityGate:
    """Evaluates OHLC invariants, jump outliers, and per-source freshness against Block/Degrade rules."""

    def __init__(
        self,
        policies: dict[str, DataSourcePolicy],
        mcx_calendar: ExchangeCalendar,
        us_calendar: ExchangeCalendar | None = None,
    ) -> None:
        self.policies = policies
        self.mcx_calendar = mcx_calendar
        self.us_calendar = us_calendar or ExchangeCalendar()

    def validate_market_df(self, df: pd.DataFrame) -> list[QualityIssue]:
        issues: list[QualityIssue] = []
        if df.empty:
            issues.append(QualityIssue("mcx_bhavcopy", "EMPTY_MARKET_DATA", "BLOCK", "No market observations found."))
            return issues

        # OHLC structural invariants
        bad_ohlc = df[
            (df["low"] > df["high"])
            | (df["low"] > df["open"])
            | (df["low"] > df["close"])
            | (df["high"] < df["open"])
            | (df["high"] < df["close"])
            | (df["settlement"] <= 0)
            | (df["open_interest"] < 0)
        ]
        for _, row in bad_ohlc.iterrows():
            issues.append(
                QualityIssue(
                    source_id=str(row.get("source_id", "mcx_bhavcopy")),
                    rule_code="OHLC_INVARIANT_FAIL",
                    severity="BLOCK",
                    detail=f"Invalid OHLC/settlement on {row['contract_id']} {row['session_date']}",
                    session_date=row["session_date"],
                )
            )

        # > 5 sigma return jump warning (flag, do not delete)
        for cid, grp in df.sort_values("session_date").groupby("contract_id"):
            if len(grp) < 25:
                continue
            rets = np.log(grp["settlement"].astype(float) / grp["settlement"].astype(float).shift(1)).dropna()
            std = float(rets.std())
            if std > 0:
                outliers = rets[rets.abs() > 5.0 * std]
                for idx, val in outliers.items():
                    dt = grp.loc[idx, "session_date"]
                    issues.append(
                        QualityIssue(
                            source_id="mcx_bhavcopy",
                            rule_code="RETURN_OUTLIER_5SIGMA",
                            severity="WARN",
                            detail=f"Extreme log return {val:.4f} on {cid} {dt}",
                            session_date=dt,
                        )
                    )
        return issues

    def evaluate_gate(
        self,
        as_of_date: date,
        market_df: pd.DataFrame,
        macro_df: pd.DataFrame | None = None,
        instrument_id: str | None = None,
    ) -> QualityGateResult:
        issues: list[QualityIssue] = []
        lagged_sources: dict[str, int] = {}

        sub_mkt = market_df if instrument_id is None else market_df[market_df["instrument_id"] == instrument_id]
        issues.extend(self.validate_market_df(sub_mkt))

        if not sub_mkt.empty:
            latest_mcx = pd.to_datetime(sub_mkt["session_date"]).dt.date.max()
            mcx_lag = self.mcx_calendar.trading_days_between(latest_mcx, as_of_date)
            lagged_sources["mcx_bhavcopy"] = mcx_lag
            mcx_pol = self.policies.get("mcx_bhavcopy")
            block_thresh = mcx_pol.stale_block_days if mcx_pol else 0
            if mcx_lag > block_thresh:
                issues.append(
                    QualityIssue(
                        source_id="mcx_bhavcopy",
                        rule_code="MCX_PRIMARY_STALE",
                        severity="BLOCK",
                        detail=f"MCX latest {latest_mcx} is {mcx_lag} trading days behind {as_of_date}.",
                        session_date=as_of_date,
                    )
                )

        if macro_df is not None and not macro_df.empty:
            for source_id, grp in macro_df.groupby("source_id"):
                pol = self.policies.get(str(source_id))
                if pol is None or pol.criticality == "disabled":
                    continue
                latest_obs = pd.to_datetime(grp["observation_date"]).dt.date.max()
                cal = (
                    self.us_calendar
                    if str(source_id) in {"comex_databento", "us_treasury", "cftc_cot"}
                    else self.mcx_calendar
                )
                lag = cal.trading_days_between(latest_obs, as_of_date)
                lagged_sources[str(source_id)] = lag
                if lag > pol.stale_block_days:
                    issues.append(
                        QualityIssue(
                            source_id=str(source_id),
                            rule_code="SECONDARY_SOURCE_BLOCKED",
                            severity="BLOCK",
                            detail=f"{source_id} latest {latest_obs} lagged {lag}d > block {pol.stale_block_days}d.",
                            session_date=as_of_date,
                        )
                    )
                elif lag > pol.stale_degrade_days:
                    issues.append(
                        QualityIssue(
                            source_id=str(source_id),
                            rule_code="SECONDARY_SOURCE_DEGRADED",
                            severity="DEGRADE",
                            detail=f"{source_id} latest {latest_obs} lagged {lag}d (> {pol.stale_degrade_days}d).",
                            session_date=as_of_date,
                        )
                    )

        severities = {iss.severity for iss in issues}
        if "BLOCK" in severities:
            status = QualityStatus.BLOCKED
        elif "DEGRADE" in severities:
            status = QualityStatus.DEGRADED
        else:
            status = QualityStatus.OK
        return QualityGateResult(status=status, issues=issues, lagged_sources=lagged_sources)


def summarize_issues(issues: list[QualityIssue]) -> list[dict[str, Any]]:
    return [
        {
            "source_id": iss.source_id,
            "rule_code": iss.rule_code,
            "severity": iss.severity,
            "detail": iss.detail,
            "session_date": iss.session_date.isoformat() if iss.session_date else None,
        }
        for iss in issues
    ]
