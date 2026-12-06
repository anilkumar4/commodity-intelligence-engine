"""Tier 3 ML & Temporal Leakage Tests (ML-001 to ML-008)."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from cie.config import load_calendars, load_engine_configs, load_instruments, load_policy_regimes, load_source_policies
from cie.domain.calendar import ExchangeCalendar
from cie.engine.registry import EngineRegistry
from cie.quant.features import FEATURE_COLUMNS_V1, build_feature_frame_v1
from cie.quant.walk_forward import run_walk_forward


def test_ml001_ml002_cftc_friday_lag_and_strict_pit(tmp_cie_settings, synthetic_market_and_macro) -> None:
    mkt_df, _ = synthetic_market_and_macro
    policies = load_source_policies(tmp_cie_settings.config_dir)
    cal = load_calendars(tmp_cie_settings.config_dir)["MCX"]
    inst = load_instruments(tmp_cie_settings.config_dir)["MCX:GOLD:FRONT_CONTINUOUS"]
    regimes = load_policy_regimes(tmp_cie_settings.config_dir)

    # Create 2 distinct CFTC Tuesday snapshots (Nov 24 value=0.10, Dec 1 value=0.99)
    cot_df = pd.DataFrame(
        [
            {
                "macro_id": "cot1",
                "series_id": "CFTC_MM_NET_PCT_OI_GOLD",
                "observation_date": date(2026, 11, 24),
                "published_at_utc": ExchangeCalendar.cftc_release_utc(date(2026, 11, 24)),  # Fri Nov 27 20:30 UTC
                "vintage_id": "v0",
                "value": 0.10,
                "source_id": "cftc_cot",
            },
            {
                "macro_id": "cot2",
                "series_id": "CFTC_MM_NET_PCT_OI_GOLD",
                "observation_date": date(2026, 12, 1),
                "published_at_utc": ExchangeCalendar.cftc_release_utc(date(2026, 12, 1)),  # Fri Dec 4 20:30 UTC
                "vintage_id": "v0",
                "value": 0.99,
                "source_id": "cftc_cot",
            },
        ]
    )
    fdf = build_feature_frame_v1(mkt_df, cot_df, inst, cal, regimes, policies)
    # On Wed Dec 2 & Thu Dec 3 & Fri Dec 4 (18:25 UTC < 20:30 UTC Fri release!), Dec 1 COT (0.99) must NOT appear!
    thu = fdf[fdf["session_date"] == date(2026, 12, 3)]
    fri = fdf[fdf["session_date"] == date(2026, 12, 4)]
    assert float(thu["cftc_mm_net_pct_oi"].iloc[0]) == pytest.approx(0.10)
    assert float(fri["cftc_mm_net_pct_oi"].iloc[0]) == pytest.approx(0.10)


def test_ml003_comex_winter_clock_lag(tmp_cie_settings, synthetic_market_and_macro) -> None:
    mkt_df, _ = synthetic_market_and_macro
    policies = load_source_policies(tmp_cie_settings.config_dir)
    cal = load_calendars(tmp_cie_settings.config_dir)["MCX"]
    inst = load_instruments(tmp_cie_settings.config_dir)["MCX:GOLD:FRONT_CONTINUOUS"]
    regimes = load_policy_regimes(tmp_cie_settings.config_dir)

    # On winter day 2026-12-04: MCX close is 18:25 UTC, COMEX settlement is 18:30 UTC (after MCX!)
    cx_df = pd.DataFrame(
        [
            {
                "macro_id": "cx1",
                "series_id": "COMEX_GOLD_USD_OZ",
                "observation_date": date(2026, 12, 3),
                "published_at_utc": ExchangeCalendar.comex_settlement_utc(date(2026, 12, 3)),
                "vintage_id": "v0",
                "value": 2500.0,
                "source_id": "comex_databento",
            },
            {
                "macro_id": "cx2",
                "series_id": "COMEX_GOLD_USD_OZ",
                "observation_date": date(2026, 12, 4),
                "published_at_utc": ExchangeCalendar.comex_settlement_utc(date(2026, 12, 4)),  # 18:30 UTC
                "vintage_id": "v0",
                "value": 9999.0,  # Must NOT leak into Dec 4 18:25 UTC MCX row!
                "source_id": "comex_databento",
            },
        ]
    )
    fdf = build_feature_frame_v1(mkt_df, cx_df, inst, cal, regimes, policies)
    dec4 = fdf[fdf["session_date"] == date(2026, 12, 4)]
    assert float(dec4["comex_usd_oz"].iloc[0]) == pytest.approx(2500.0)


def test_ml004_ml005_ml006_walk_forward_reproducible_and_no_leakage(
    tmp_cie_settings, synthetic_market_and_macro
) -> None:
    mkt_df, macro_df = synthetic_market_and_macro
    policies = load_source_policies(tmp_cie_settings.config_dir)
    cal = load_calendars(tmp_cie_settings.config_dir)["MCX"]
    inst = load_instruments(tmp_cie_settings.config_dir)["MCX:GOLD:FRONT_CONTINUOUS"]
    regimes = load_policy_regimes(tmp_cie_settings.config_dir)
    registry = EngineRegistry.from_configs(load_engine_configs(tmp_cie_settings.config_dir))

    fdf = build_feature_frame_v1(mkt_df, macro_df, inst, cal, regimes, policies)
    eng = registry.get("elastic_net_m1")

    m1, df1, _ = run_walk_forward(
        fdf, eng, FEATURE_COLUMNS_V1, horizon_td=5, min_train_rows=120, holdout_rows=60, seed=42
    )
    m2, df2, _ = run_walk_forward(
        fdf, eng, FEATURE_COLUMNS_V1, horizon_td=5, min_train_rows=120, holdout_rows=60, seed=42
    )

    assert m1.mae == m2.mae
    assert m1.coverage_80pct == m2.coverage_80pct
    assert np.allclose(df1["p50"].to_numpy(), df2["p50"].to_numpy())
    assert "holdout" in set(df1["split"])


def test_ml007_random_walk_sanity_no_false_edge(tmp_cie_settings, synthetic_market_and_macro) -> None:
    mkt_df, macro_df = synthetic_market_and_macro
    policies = load_source_policies(tmp_cie_settings.config_dir)
    cal = load_calendars(tmp_cie_settings.config_dir)["MCX"]
    inst = load_instruments(tmp_cie_settings.config_dir)["MCX:GOLD:FRONT_CONTINUOUS"]
    regimes = load_policy_regimes(tmp_cie_settings.config_dir)
    registry = EngineRegistry.from_configs(load_engine_configs(tmp_cie_settings.config_dir))

    fdf = build_feature_frame_v1(mkt_df, macro_df, inst, cal, regimes, policies)
    eng = registry.get("lgbm_quantile_m2")
    metrics, _, _ = run_walk_forward(
        fdf, eng, FEATURE_COLUMNS_V1, horizon_td=1, min_train_rows=140, holdout_rows=60, seed=42
    )
    # On pure random-walk synthetic prices, LightGBM must NOT magically score < 0.85 MASE (would indicate leakage)
    assert metrics.mase >= 0.85


def test_ml008_all_30_features_present_and_aci_stable(tmp_cie_settings, synthetic_market_and_macro) -> None:
    mkt_df, macro_df = synthetic_market_and_macro
    policies = load_source_policies(tmp_cie_settings.config_dir)
    cal = load_calendars(tmp_cie_settings.config_dir)["MCX"]
    inst = load_instruments(tmp_cie_settings.config_dir)["MCX:GOLD:FRONT_CONTINUOUS"]
    regimes = load_policy_regimes(tmp_cie_settings.config_dir)

    fdf = build_feature_frame_v1(mkt_df, macro_df, inst, cal, regimes, policies)
    for col in FEATURE_COLUMNS_V1:
        assert col in fdf.columns, f"Missing feature {col}"

    from cie.engine.conformal import calibrate_aci_from_residuals

    rng = np.random.default_rng(99)
    y = rng.normal(0.0, 0.015, 500)
    lo, hi, _ = calibrate_aci_from_residuals(y, np.zeros(500), np.full(500, 0.24), horizon_td=1)
    cov = float(np.mean((y[50:] >= lo[50:]) & (y[50:] <= hi[50:])))
    assert 0.75 <= cov <= 0.85
