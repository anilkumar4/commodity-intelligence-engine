"""India import-parity & CBIC customs-duty decomposition engine."""

from __future__ import annotations

from datetime import date

import pandas as pd

from cie.domain.models import InstrumentSpec, PolicyRegime
from cie.domain.units import usd_per_oz_to_inr_per_unit


def resolve_policy_regime(
    session_date: date,
    commodity: str,
    regimes: list[PolicyRegime],
) -> PolicyRegime:
    """Resolve the active CBIC duty + IGST regime for `commodity` on `session_date`."""
    for reg in regimes:
        if commodity in reg.commodities and reg.effective_from <= session_date <= reg.effective_to:
            return reg
    # Fallback default if date precedes earliest table entry
    matching = [r for r in regimes if commodity in r.commodities]
    if not matching:
        raise ValueError(f"No PolicyRegime configured for commodity={commodity}")
    return sorted(matching, key=lambda r: r.effective_from)[0]


def compute_parity_series(
    cont_df: pd.DataFrame,
    comex_series: pd.DataFrame,
    fx_series: pd.DataFrame,
    instrument: InstrumentSpec,
    regimes: list[PolicyRegime],
) -> pd.DataFrame:
    """Join lagged COMEX & USD/INR as-of MCX session close and compute India landed parity + basis."""
    if cont_df.empty:
        return cont_df
    df = cont_df.copy()
    df["as_of_utc"] = pd.to_datetime(df["as_of_utc"], utc=True)

    if not comex_series.empty:
        cx = comex_series[["published_at_utc", "value"]].rename(columns={"value": "comex_usd_oz"}).copy()
        cx["published_at_utc"] = pd.to_datetime(cx["published_at_utc"], utc=True)
        cx = cx.sort_values("published_at_utc")
        df = pd.merge_asof(
            df.sort_values("as_of_utc"),
            cx,
            left_on="as_of_utc",
            right_on="published_at_utc",
            direction="backward",
        ).drop(columns=["published_at_utc"])
    else:
        df["comex_usd_oz"] = float("nan")

    if not fx_series.empty:
        fx = fx_series[["published_at_utc", "value"]].rename(columns={"value": "usdinr"}).copy()
        fx["published_at_utc"] = pd.to_datetime(fx["published_at_utc"], utc=True)
        fx = fx.sort_values("published_at_utc")
        df = pd.merge_asof(
            df.sort_values("as_of_utc"),
            fx,
            left_on="as_of_utc",
            right_on="published_at_utc",
            direction="backward",
        ).drop(columns=["published_at_utc"])
    else:
        df["usdinr"] = float("nan")

    parities: list[float] = []
    retail_parities: list[float] = []
    duties: list[float] = []
    igsts: list[float] = []
    for _, row in df.iterrows():
        reg = resolve_policy_regime(row["session_date"], instrument.commodity, regimes)
        duties.append(reg.total_customs_pct)
        igsts.append(reg.igst_pct)
        cx_val = row["comex_usd_oz"]
        fx_val = row["usdinr"]
        if pd.notna(cx_val) and pd.notna(fx_val) and cx_val > 0 and fx_val > 0:
            # MCX futures & spot quotes are ex-Ahmedabad excluding 3% GST (customs duty only).
            parities.append(
                usd_per_oz_to_inr_per_unit(
                    float(cx_val),
                    float(fx_val),
                    instrument.unit_grams,
                    bcd_pct=reg.bcd_pct,
                    aidc_pct=reg.aidc_pct,
                    igst_pct=0.0,
                )
            )
            retail_parities.append(
                usd_per_oz_to_inr_per_unit(
                    float(cx_val),
                    float(fx_val),
                    instrument.unit_grams,
                    bcd_pct=reg.bcd_pct,
                    aidc_pct=reg.aidc_pct,
                    igst_pct=reg.igst_pct,
                )
            )
        else:
            parities.append(float("nan"))
            retail_parities.append(float("nan"))

    df["customs_duty_pct"] = duties
    df["calculated_parity_inr"] = parities
    df["retail_parity_incl_gst_inr"] = retail_parities
    df["est_retail_incl_gst_inr"] = df["settlement"].astype(float) * (1.0 + pd.Series(igsts, index=df.index))
    df["domestic_basis_pct"] = (df["settlement"] - df["calculated_parity_inr"]) / df["calculated_parity_inr"]
    return df
