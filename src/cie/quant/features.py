"""Point-in-time feature store (`feature_set = v1`) with strict leakage assertions."""

from __future__ import annotations

import numpy as np
import pandas as pd

from cie.adapters.base import assert_ml_training_allowed
from cie.domain.calendar import ExchangeCalendar
from cie.domain.errors import TemporalLeakageError
from cie.domain.models import DataSourcePolicy, InstrumentSpec, PolicyRegime
from cie.quant.parity_engine import compute_parity_series
from cie.quant.roll_engine import build_roll_adjusted_series

FEATURE_COLUMNS_V1: list[str] = [
    "mcx_ret_1d",
    "mcx_ret_5d",
    "mcx_ret_20d",
    "mcx_ret_60d",
    "mcx_rv_5d",
    "mcx_rv_20d",
    "gk_vol_20d",
    "mcx_oi_chg_5d",
    "vol_oi_ratio",
    "mcx_cal_spread_pct",
    "gold_silver_ratio",
    "gsr_z20",
    "roll_days_to_expiry",
    "comex_ret_1d_lag",
    "comex_ret_5d_lag",
    "usdinr_ret_1d",
    "usdinr_ret_5d",
    "usdinr_rv_20d",
    "domestic_basis_pct",
    "basis_z20",
    "ust_10y",
    "ust_2y",
    "ust_10y_2y_slope",
    "tips_10y_real",
    "tips_10y_chg_5d",
    "frb_broad_usd_ret_5d",
    "cftc_mm_net_pct_oi",
    "cftc_mm_chg_1w",
    "bls_cpi_yoy",
    "frb_ip_yoy",
]

FEATURE_COLUMNS_V2: list[str] = FEATURE_COLUMNS_V1 + [
    "breakeven_10y",
    "breakeven_chg_5d",
    "rsi_14",
    "macd_hist",
    "atr_14_pct",
    "bb_pct_b",
    "gsr_ret_5d",
    "mcx_opt_pcr_oi",
    "festive_demand_window",
    "policy_duty_shock",
]


def _asof_join_series(
    df: pd.DataFrame,
    macro_df: pd.DataFrame,
    series_id: str,
    col_name: str,
    policies: dict[str, DataSourcePolicy],
    check_leakage: bool = True,
) -> pd.DataFrame:
    sub = macro_df[macro_df["series_id"] == series_id].copy()
    if sub.empty:
        df[col_name] = 0.0
        df[f"{col_name}_age_days"] = 999.0
        return df

    for sid in sub["source_id"].unique():
        if sid in policies:
            assert_ml_training_allowed(policies[str(sid)])

    sub["published_at_utc"] = pd.to_datetime(sub["published_at_utc"], utc=True)
    sub = sub.sort_values("published_at_utc")[["published_at_utc", "value"]].rename(
        columns={"value": col_name, "published_at_utc": "_pub_ts"}
    )
    merged = pd.merge_asof(
        df.sort_values("as_of_utc"),
        sub,
        left_on="as_of_utc",
        right_on="_pub_ts",
        direction="backward",
    )
    if check_leakage:
        viol = merged[merged["_pub_ts"].notna() & (merged["_pub_ts"] > merged["as_of_utc"])]
        if not viol.empty:
            raise TemporalLeakageError(f"Temporal leakage detected in series {series_id}")

    merged[f"{col_name}_age_days"] = ((merged["as_of_utc"] - merged["_pub_ts"]).dt.total_seconds() / 86400.0).fillna(
        999.0
    )
    merged[col_name] = merged[col_name].ffill().fillna(0.0)
    return merged.drop(columns=["_pub_ts"])


def _compute_gold_silver_ratio(
    df: pd.DataFrame,
    market_df: pd.DataFrame,
    calendar: ExchangeCalendar,
) -> pd.DataFrame:
    """Compute cross-metal MCX Gold/Silver ratio (Gold 10g / (Silver 1kg / 100)) + 20d z-score."""
    g_sub = market_df[market_df["instrument_id"] == "MCX:GOLD:FRONT_CONTINUOUS"]
    s_sub = market_df[market_df["instrument_id"] == "MCX:SILVER:FRONT_CONTINUOUS"]
    if g_sub.empty or s_sub.empty:
        df["gold_silver_ratio"] = 80.0
        df["gsr_z20"] = 0.0
        return df

    g_inst = InstrumentSpec(
        instrument_id="MCX:GOLD:FRONT_CONTINUOUS",
        commodity="GOLD",
        venue="MCX",
        symbol="GOLD",
        quote_unit="INR/10g",
        unit_grams=10.0,
        lot_size_grams=1000,
        tick_size_inr=1.0,
        currency="INR",
        expiry_cycle="monthly",
        roll_rule_version="mcx_pre_tender_v1",
    )
    s_inst = InstrumentSpec(
        instrument_id="MCX:SILVER:FRONT_CONTINUOUS",
        commodity="SILVER",
        venue="MCX",
        symbol="SILVER",
        quote_unit="INR/1kg",
        unit_grams=1000.0,
        lot_size_grams=30000,
        tick_size_inr=1.0,
        currency="INR",
        expiry_cycle="bimonthly",
        roll_rule_version="mcx_pre_tender_v1",
    )
    g_cont = build_roll_adjusted_series(market_df, g_inst, calendar)[["session_date", "settlement"]].rename(
        columns={"settlement": "_g_px"}
    )
    s_cont = build_roll_adjusted_series(market_df, s_inst, calendar)[["session_date", "settlement"]].rename(
        columns={"settlement": "_s_px"}
    )
    merged = df.merge(g_cont, on="session_date", how="left").merge(s_cont, on="session_date", how="left")
    g_s = merged["_g_px"].ffill()
    s_s = (merged["_s_px"].ffill() / 100.0).replace(0.0, np.nan)
    gsr = (g_s / s_s).fillna(80.0)
    gsr_mean = gsr.rolling(20, min_periods=5).mean().fillna(gsr)
    gsr_std = gsr.rolling(20, min_periods=5).std().replace(0.0, np.nan).fillna(1.0)
    merged["gold_silver_ratio"] = gsr
    merged["gsr_z20"] = ((gsr - gsr_mean) / gsr_std).clip(-5.0, 5.0).fillna(0.0)
    return merged.drop(columns=["_g_px", "_s_px"])


def build_feature_frame_v1(
    market_df: pd.DataFrame,
    macro_df: pd.DataFrame,
    instrument: InstrumentSpec,
    calendar: ExchangeCalendar,
    regimes: list[PolicyRegime],
    policies: dict[str, DataSourcePolicy],
) -> pd.DataFrame:
    """Build strictly point-in-time feature matrix & forward roll-chained targets for `1, 5, 20` td."""
    for sid in market_df["source_id"].unique():
        if sid in policies:
            assert_ml_training_allowed(policies[str(sid)])

    cont = build_roll_adjusted_series(market_df, instrument, calendar)
    if cont.empty:
        return pd.DataFrame()

    cont["as_of_utc"] = pd.to_datetime([ExchangeCalendar.mcx_close_utc(d) for d in cont["session_date"]], utc=True)

    comex_sid = f"COMEX_{instrument.commodity}_USD_OZ"
    comex_sub = macro_df[macro_df["series_id"] == comex_sid] if not macro_df.empty else pd.DataFrame()
    fx_sub = macro_df[macro_df["series_id"] == "USDINR_DAILY"] if not macro_df.empty else pd.DataFrame()
    for df_sub in (comex_sub, fx_sub):
        if not df_sub.empty:
            for sid in df_sub["source_id"].unique():
                if sid in policies:
                    assert_ml_training_allowed(policies[str(sid)])

    df = compute_parity_series(cont, comex_sub, fx_sub, instrument, regimes)

    # Domestic MCX features
    r1 = df["log_ret_1d"]
    df["mcx_ret_1d"] = r1
    df["mcx_ret_5d"] = r1.rolling(5, min_periods=1).sum()
    df["mcx_ret_20d"] = r1.rolling(20, min_periods=1).sum()
    df["mcx_ret_60d"] = r1.rolling(60, min_periods=1).sum()
    df["mcx_rv_5d"] = r1.rolling(5, min_periods=2).std().fillna(0.0) * np.sqrt(252.0)
    df["mcx_rv_20d"] = r1.rolling(20, min_periods=5).std().fillna(0.01) * np.sqrt(252.0)

    hl = np.log(df["high"].astype(float) / df["low"].astype(float).clip(lower=1e-6))
    co = np.log(df["close"].astype(float) / df["open"].astype(float).clip(lower=1e-6))
    gk_daily = 0.5 * (hl**2) - (2.0 * np.log(2.0) - 1.0) * (co**2)
    df["gk_vol_20d"] = np.sqrt(gk_daily.clip(lower=0.0).rolling(20, min_periods=5).mean().fillna(0.0) * 252.0)

    oi = df["open_interest"].astype(float).replace(0.0, np.nan)
    df["mcx_oi_chg_5d"] = np.log(oi / oi.shift(5)).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    df["vol_oi_ratio"] = (df["volume"].astype(float) / oi).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    df["mcx_cal_spread_pct"] = df["cal_spread_pct"].fillna(0.0)
    df["roll_days_to_expiry"] = df["days_to_roll"].astype(float)

    df = _compute_gold_silver_ratio(df, market_df, calendar)

    # COMEX & FX features (already PIT-joined via published_at_utc <= as_of_utc)
    cx = df["comex_usd_oz"].astype(float).ffill().replace(0.0, np.nan)
    df["comex_ret_1d_lag"] = np.log(cx / cx.shift(1)).fillna(0.0)
    df["comex_ret_5d_lag"] = np.log(cx / cx.shift(5)).fillna(0.0)

    fx = df["usdinr"].astype(float).ffill().replace(0.0, np.nan)
    fx_r1 = np.log(fx / fx.shift(1)).fillna(0.0)
    df["usdinr_ret_1d"] = fx_r1
    df["usdinr_ret_5d"] = np.log(fx / fx.shift(5)).fillna(0.0)
    df["usdinr_rv_20d"] = fx_r1.rolling(20, min_periods=5).std().fillna(0.0) * np.sqrt(252.0)

    basis = df["domestic_basis_pct"].fillna(0.0)
    b_mean = basis.rolling(20, min_periods=5).mean().fillna(0.0)
    b_std = basis.rolling(20, min_periods=5).std().replace(0.0, np.nan).fillna(0.01)
    df["domestic_basis_pct"] = basis
    df["basis_z20"] = ((basis - b_mean) / b_std).clip(-5.0, 5.0)

    # PIT-joined Macro & CFTC COT
    if macro_df.empty:
        macro_df = pd.DataFrame(columns=["series_id", "observation_date", "published_at_utc", "value", "source_id"])

    df = _asof_join_series(df, macro_df, "UST_10Y", "ust_10y", policies)
    df = _asof_join_series(df, macro_df, "UST_2Y", "ust_2y", policies)
    df["ust_10y_2y_slope"] = df["ust_10y"] - df["ust_2y"]
    df = _asof_join_series(df, macro_df, "TIPS_10Y_REAL", "tips_10y_real", policies)
    df["tips_10y_chg_5d"] = (df["tips_10y_real"] - df["tips_10y_real"].shift(5)).fillna(0.0)

    df = _asof_join_series(df, macro_df, "FRB_BROAD_USD", "_frb_broad_usd", policies)
    usd_idx = df["_frb_broad_usd"].replace(0.0, np.nan)
    df["frb_broad_usd_ret_5d"] = np.log(usd_idx / usd_idx.shift(5)).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    df = df.drop(columns=["_frb_broad_usd"])

    cot_sid = f"CFTC_MM_NET_PCT_OI_{instrument.commodity}"
    df = _asof_join_series(df, macro_df, cot_sid, "cftc_mm_net_pct_oi", policies)
    df["cftc_mm_chg_1w"] = (df["cftc_mm_net_pct_oi"] - df["cftc_mm_net_pct_oi"].shift(5)).fillna(0.0)

    df = _asof_join_series(df, macro_df, "BLS_CPI_YOY", "bls_cpi_yoy", policies)
    df = _asof_join_series(df, macro_df, "FRB_IP_YOY", "frb_ip_yoy", policies)

    # Forward roll-chained targets for 1, 5, 20 trading days
    for h in instrument.horizons_td:
        fwd = sum(df["log_ret_1d"].shift(-k) for k in range(1, h + 1))
        df[f"target_ret_{h}d"] = fwd
        df[f"target_date_{h}d"] = df["session_date"].shift(-h)

    return df


def build_feature_frame_v2(
    market_df: pd.DataFrame,
    macro_df: pd.DataFrame,
    instrument: InstrumentSpec,
    calendar: ExchangeCalendar,
    regimes: list[PolicyRegime],
    policies: dict[str, DataSourcePolicy],
) -> pd.DataFrame:
    """Build PIT `feature_set = v2` extending v1 with technicals, breakeven inflation, options PCR & seasonality."""
    df = build_feature_frame_v1(market_df, macro_df, instrument, calendar, regimes, policies)
    if df.empty:
        return df

    from cie.quant.indicators import atr, bollinger_bands, macd, rsi

    # Zero-cost derived US breakeven inflation (Nominal 10Y - TIPS 10Y Real)
    df["breakeven_10y"] = (df["ust_10y"] - df["tips_10y_real"]).fillna(0.0)
    df["breakeven_chg_5d"] = (df["breakeven_10y"] - df["breakeven_10y"].shift(5)).fillna(0.0)

    # Technical momentum, volatility & band positioning (strictly trailing causal)
    close_s = df["settlement"].astype(float)
    high_s = df["high"].astype(float)
    low_s = df["low"].astype(float)
    df["rsi_14"] = rsi(close_s, 14)
    df["macd_hist"] = macd(close_s, 12, 26, 9)[2] / close_s.replace(0.0, np.nan)
    df["macd_hist"] = df["macd_hist"].fillna(0.0)
    df["atr_14_pct"] = (atr(high_s, low_s, close_s, 14) / close_s.replace(0.0, np.nan)).fillna(0.0)
    bb_u, _, bb_l = bollinger_bands(close_s, 20, 2.0)
    bb_span = (bb_u - bb_l).replace(0.0, np.nan)
    df["bb_pct_b"] = ((close_s - bb_l) / bb_span).clip(-0.5, 1.5).fillna(0.5)

    # Cross-metal Gold/Silver momentum
    gsr_s = df["gold_silver_ratio"].replace(0.0, np.nan)
    df["gsr_ret_5d"] = np.log(gsr_s / gsr_s.shift(5)).replace([np.inf, -np.inf], np.nan).fillna(0.0)

    # MCX Options Put-Call Ratio (PIT joined via published_at_utc <= as_of_utc)
    if macro_df.empty:
        df["mcx_opt_pcr_oi"] = 1.0
    else:
        pcr_sid = f"MCX_OPT_PCR_OI_{instrument.commodity}"
        df = _asof_join_series(df, macro_df, pcr_sid, "mcx_opt_pcr_oi", policies)
        df.loc[df["mcx_opt_pcr_oi"] == 0.0, "mcx_opt_pcr_oi"] = 1.0

    # Seasonal Indian demand (Oct-Nov Dhanteras/Diwali, Apr-May Akshaya Tritiya)
    s_dates = pd.to_datetime(df["session_date"])
    df["festive_demand_window"] = s_dates.dt.month.isin([4, 5, 10, 11]).astype(float)

    # Customs duty regime change shock within trailing 20 sessions
    duty_series = df["customs_duty_pct"].astype(float)
    df["policy_duty_shock"] = (duty_series.diff().abs().rolling(20, min_periods=1).max() > 0.001).astype(float)
    return df


def feature_columns_for_version(version: str) -> list[str]:
    return FEATURE_COLUMNS_V2 if version == "v2" else FEATURE_COLUMNS_V1
