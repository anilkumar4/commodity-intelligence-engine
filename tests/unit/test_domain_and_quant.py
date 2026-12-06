"""Tier 1 Unit Tests (UT-001 to UT-012)."""

from __future__ import annotations

from datetime import UTC, date, datetime

import numpy as np
import pandas as pd
import pytest

from cie.adapters.base import assert_ml_training_allowed
from cie.config import load_calendars, load_instruments, load_policy_regimes, load_source_policies
from cie.domain.calendar import ExchangeCalendar
from cie.domain.errors import LicensingPolicyError
from cie.domain.models import EngineRole, QualityStatus
from cie.domain.units import TROY_OUNCE_IN_GRAMS, usd_per_oz_to_inr_per_unit
from cie.engine.conformal import calibrate_aci_from_residuals
from cie.engine.plugins.baselines import RandomWalkEngine
from cie.engine.plugins.elastic_net import ElasticNetEngine
from cie.engine.plugins.ensemble import EnsembleCombinerEngine
from cie.engine.registry import EngineRegistry, RegisteredEngine
from cie.ingestion.quality_gate import QualityGate
from cie.quant.parity_engine import resolve_policy_regime
from cie.quant.roll_engine import build_roll_adjusted_series, compute_roll_effective_date


def test_ut001_unit_conversion() -> None:
    inr = usd_per_oz_to_inr_per_unit(2650.0, 84.50, 10.0, bcd_pct=0.10, aidc_pct=0.05, igst_pct=0.03)
    expected = 2650.0 * (10.0 / TROY_OUNCE_IN_GRAMS) * 84.50 * 1.15 * 1.03
    assert inr == pytest.approx(expected, rel=1e-9)


def test_ut002_mcx_dst_close_times() -> None:
    summer_utc = ExchangeCalendar.mcx_close_utc(date(2026, 7, 15))
    winter_utc = ExchangeCalendar.mcx_close_utc(date(2026, 12, 15))
    assert (summer_utc.hour, summer_utc.minute) == (18, 0)
    assert (winter_utc.hour, winter_utc.minute) == (18, 25)


def test_ut003_trading_calendar_holidays(tmp_cie_settings) -> None:
    cal = load_calendars(tmp_cie_settings.config_dir)["MCX"]
    # 2026-10-02 is Gandhi Jayanti holiday in calendars.yaml
    nxt = cal.add_trading_days(date(2026, 10, 1), 1)
    assert nxt == date(2026, 10, 5)


def test_ut004_ut005_roll_date_and_no_jump_leakage(tmp_cie_settings) -> None:
    cal = load_calendars(tmp_cie_settings.config_dir)["MCX"]
    inst = load_instruments(tmp_cie_settings.config_dir)["MCX:GOLD:FRONT_CONTINUOUS"]
    exp1 = date(2026, 11, 30)
    roll_d = compute_roll_effective_date(exp1, cal, inst.roll_before_expiry_days)
    assert cal.trading_days_between(roll_d, exp1) == 5

    # Construct 2 contracts where Contract 2 trades 2000 INR higher than Contract 1
    days = [cal.add_trading_days(roll_d, k) for k in range(-3, 4)]
    rows = []
    for d in days:
        for cid, exp, base in (("C1", exp1, 75000.0), ("C2", date(2026, 12, 31), 77000.0)):
            rows.append(
                {
                    "obs_id": f"{cid}:{d}",
                    "contract_id": cid,
                    "instrument_id": inst.instrument_id,
                    "expiry_date": exp,
                    "session_date": d,
                    "open": base,
                    "high": base,
                    "low": base,
                    "close": base,
                    "settlement": base,
                    "volume": 1000,
                    "open_interest": 1000,
                    "source_id": "mcx_bhavcopy",
                    "ingested_at_utc": datetime.now(UTC),
                }
            )
    cont = build_roll_adjusted_series(pd.DataFrame(rows), inst, cal)
    # Zero price change within each contract => max abs log_ret_1d must be 0.0 even across roll!
    assert float(cont["log_ret_1d"].abs().max()) == pytest.approx(0.0, abs=1e-12)


def test_ut006_cbic_policy_regimes(tmp_cie_settings) -> None:
    regimes = load_policy_regimes(tmp_cie_settings.config_dir)
    assert resolve_policy_regime(date(2024, 7, 20), "GOLD", regimes).total_customs_pct == pytest.approx(0.15)
    assert resolve_policy_regime(date(2024, 8, 1), "GOLD", regimes).total_customs_pct == pytest.approx(0.06)
    assert resolve_policy_regime(date(2026, 5, 15), "SILVER", regimes).total_customs_pct == pytest.approx(0.15)


def test_ut007_licensing_guardrail_blocks_fred(tmp_cie_settings) -> None:
    policies = load_source_policies(tmp_cie_settings.config_dir)
    with pytest.raises(LicensingPolicyError):
        assert_ml_training_allowed(policies["fred_api_prohibited"])


def test_ut008_to_ut010_quality_gate(tmp_cie_settings) -> None:
    policies = load_source_policies(tmp_cie_settings.config_dir)
    cal = load_calendars(tmp_cie_settings.config_dir)["MCX"]
    gate = QualityGate(policies, cal, cal)

    good_mkt = pd.DataFrame(
        [
            {
                "obs_id": "1",
                "contract_id": "C1",
                "instrument_id": "MCX:GOLD:FRONT_CONTINUOUS",
                "expiry_date": date(2026, 12, 31),
                "session_date": date(2026, 12, 4),
                "open": 78000.0,
                "high": 78200.0,
                "low": 77900.0,
                "close": 78100.0,
                "settlement": 78100.0,
                "volume": 1000,
                "open_interest": 2000,
                "source_id": "mcx_bhavcopy",
            }
        ]
    )
    # UT-009: Secondary COMEX lagged 2 days -> DEGRADED
    lagged_macro = pd.DataFrame(
        [
            {
                "series_id": "COMEX_GOLD_USD_OZ",
                "observation_date": date(2026, 12, 2),
                "source_id": "comex_databento",
            }
        ]
    )
    res_deg = gate.evaluate_gate(date(2026, 12, 4), good_mkt, lagged_macro)
    assert res_deg.status == QualityStatus.DEGRADED

    # UT-010: Primary MCX stale 1 day -> BLOCKED
    res_blk = gate.evaluate_gate(date(2026, 12, 7), good_mkt, None)
    assert res_blk.status == QualityStatus.BLOCKED

    # UT-008: Invalid OHLC (low > high) -> BLOCKED
    bad_mkt = good_mkt.copy()
    bad_mkt.loc[0, "low"] = 79000.0
    assert gate.evaluate_gate(date(2026, 12, 4), bad_mkt, None).status == QualityStatus.BLOCKED


def test_ut011_aci_adapts_to_heteroskedastic_vol() -> None:
    rng = np.random.default_rng(7)
    n = 400
    sig = np.concatenate([np.full(200, 0.10), np.full(200, 0.30)])
    y = rng.normal(0.0, sig * np.sqrt(1.0 / 252.0))
    p50 = np.zeros(n)
    lo, hi, state = calibrate_aci_from_residuals(y, p50, sig, horizon_td=1)
    assert (hi[-50:] - lo[-50:]).mean() > (hi[50:100] - lo[50:100]).mean() * 1.8
    cov = float(np.mean((y[40:] >= lo[40:]) & (y[40:] <= hi[40:])))
    assert 0.72 <= cov <= 0.88


def test_ut012_ensemble_point_first_post_calibration() -> None:
    rng = np.random.default_rng(11)
    df = pd.DataFrame({"f1": rng.normal(0, 1, 80), "target_ret_1d": rng.normal(0, 0.01, 80)})
    reg = EngineRegistry(
        [
            RegisteredEngine("random_walk_b0", RandomWalkEngine(), EngineRole.BASELINE, set(), {1}, {}),
            RegisteredEngine("elastic_net_m1", ElasticNetEngine(), EngineRole.SHADOW, set(), {1}, {"alpha": 0.01}),
        ]
    )
    ens = EnsembleCombinerEngine()
    ens.set_registry(reg)
    assert ens.capabilities.supports_quantiles is False  # Ensures post-combination ACI wraps output!
    art = ens.fit(
        df, "target_ret_1d", 1, ["f1"], {"constituents": ["random_walk_b0", "elastic_net_m1"], "weights": [0.5, 0.5]}
    )
    out = ens.predict(df.iloc[:1], art)
    assert out.p10_ret is None and out.p90_ret is None
