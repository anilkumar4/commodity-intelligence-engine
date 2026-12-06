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


def test_ut013_research_signal_bias_and_edge_guardrails() -> None:
    from cie.quant.signal_summary import DISCLAIMER_TEXT, compute_research_signal

    sig_bull = compute_research_signal(
        ref_price=78000.0,
        pred_p10_ret=-0.005,
        pred_p50_ret=0.012,
        pred_p90_ret=0.025,
        pred_p10_price=77611.0,
        pred_p50_price=78942.0,
        pred_p90_price=79975.0,
        dir_prob_up=0.68,
        quote_unit="INR/10g",
        data_quality_flag="OK",
        snapshot_inputs={"domestic_basis_pct": -0.008, "comex_ret_1d_lag": 0.006},
        top_drivers=[{"feature": "comex_ret_1d_lag", "contribution": 0.0042, "method": "linear"}],
        mase=0.88,
        basis_z20=-1.35,
    )
    assert sig_bull["bias_label"] == "Bullish Research Bias"
    assert sig_bull["has_historical_edge"] is True
    assert sig_bull["parity_stance"] == "Discount to Import Parity"
    assert sig_bull["disclaimer"] == DISCLAIMER_TEXT
    assert sig_bull["driver_takeaways"]

    sig_weak = compute_research_signal(
        ref_price=78000.0,
        pred_p10_ret=-0.01,
        pred_p50_ret=0.01,
        pred_p90_ret=0.02,
        pred_p10_price=77224.0,
        pred_p50_price=78784.0,
        pred_p90_price=79575.0,
        dir_prob_up=0.62,
        quote_unit="INR/10g",
        data_quality_flag="OK",
        mase=1.15,
    )
    assert sig_weak["has_historical_edge"] is False
    assert "Low" in sig_weak["conviction"]

    sig_blk = compute_research_signal(
        ref_price=78000.0,
        pred_p10_ret=0.0,
        pred_p50_ret=0.0,
        pred_p90_ret=0.0,
        pred_p10_price=78000.0,
        pred_p50_price=78000.0,
        pred_p90_price=78000.0,
        dir_prob_up=0.5,
        quote_unit="INR/10g",
        data_quality_flag="BLOCKED",
    )
    assert sig_blk["bias_label"] == "Blocked by Quality Gate"


def test_ut014_indicators_formula_safety_and_strategy_backtest() -> None:
    from cie.quant.indicators import compute_technical_overlay_frame, evaluate_formula
    from cie.quant.risk_sizing import compute_position_risk
    from cie.quant.strategy_backtest import run_strategy_backtest

    n = 90
    dates = pd.date_range("2026-01-01", periods=n, freq="B").date
    px = np.linspace(72000.0, 78000.0, n) + np.sin(np.arange(n) * 0.4) * 500.0
    df = pd.DataFrame(
        {
            "session_date": dates,
            "open": px - 120.0,
            "high": px + 260.0,
            "low": px - 240.0,
            "close": px,
            "settlement": px,
            "volume": 10000,
            "open_interest": 22000,
            "domestic_basis_pct": -0.004,
        }
    )
    ov = compute_technical_overlay_frame(df)
    for col in ("ema_9", "ema_21", "sma_50", "bb_upper", "bb_lower", "supertrend", "rsi_14", "macd_hist", "atr_14"):
        assert col in ov.columns

    sig = evaluate_formula("ema(close, 9) > ema(close, 21) and rsi(close, 14) < 85", df)
    assert len(sig) == n and sig.dtype == bool

    # Security guardrail: unsafe attribute/import access must raise ValueError cleanly
    with pytest.raises(ValueError):
        evaluate_formula("__import__('os').system('echo x')", df)
    with pytest.raises(ValueError):
        evaluate_formula("close.__class__", df)

    bt = run_strategy_backtest(df, preset="ema_cross", cost_bps_per_leg=4.0)
    assert len(bt["equity_curve"]) == n
    assert bt["summary"]["total_trades"] >= 1

    risk_goldm = compute_position_risk(
        variant_id="GOLDM",
        spot_price=78000.0,
        p10_price=76500.0,
        atr_14=600.0,
        max_risk_budget_inr=30000.0,
    )
    assert risk_goldm["notional_per_lot_inr"] == pytest.approx(780000.0)
    assert risk_goldm["pnl_per_1_point_inr"] == pytest.approx(10.0)
    assert risk_goldm["suggested_max_lots"] == 2


def test_ut015_feature_set_v2_and_events(tmp_cie_settings, synthetic_market_and_macro) -> None:
    from cie.config import load_calendars, load_instruments, load_policy_regimes, load_source_policies
    from cie.domain.events import build_market_context
    from cie.quant.features import FEATURE_COLUMNS_V2, build_feature_frame_v2

    mkt_df, macro_df = synthetic_market_and_macro
    policies = load_source_policies(tmp_cie_settings.config_dir)
    cal = load_calendars(tmp_cie_settings.config_dir)["MCX"]
    gold = load_instruments(tmp_cie_settings.config_dir)["MCX:GOLD:FRONT_CONTINUOUS"]
    regimes = load_policy_regimes(tmp_cie_settings.config_dir)

    fdf = build_feature_frame_v2(mkt_df, macro_df, gold, cal, regimes, policies)
    for col in FEATURE_COLUMNS_V2:
        assert col in fdf.columns

    ctx = build_market_context(
        as_of_date=date(2026, 12, 2),
        commodity="GOLD",
        expiry_date=date(2026, 12, 4),
        regimes=regimes,
        mcx_calendar=cal,
        active_contract="MCX:GOLD:20261204",
        opt_pcr_oi=1.35,
    )
    assert ctx["tender"]["in_tender_window"] is True
    assert ctx["tender"]["tender_warning"] is True
    assert "Put OI Support" in ctx["options_pcr"]["stance"]


def test_ut016_physical_purity_breakdown_and_ibja_parser(tmp_cie_settings) -> None:
    from cie.adapters import IBJASpotAdapter
    from cie.domain.units import compute_physical_purity_breakdown

    gold_rows = compute_physical_purity_breakdown("GOLD", 125240.0, base_purity_ppt=995.0, igst_pct=0.03)
    assert len(gold_rows) == 4
    r999 = next(r for r in gold_rows if r["fineness_ppt"] == 999)
    r916 = next(r for r in gold_rows if r["fineness_ppt"] == 916)
    assert r999["ex_gst_per_10g"] > r916["ex_gst_per_10g"]
    assert r916["incl_gst_per_10g"] == pytest.approx(r916["ex_gst_per_10g"] * 1.03, rel=1e-4)

    sil_rows = compute_physical_purity_breakdown("SILVER", 151276.0, base_purity_ppt=999.0, igst_pct=0.03)
    assert len(sil_rows) == 2

    policies = load_source_policies(tmp_cie_settings.config_dir)
    adp = IBJASpotAdapter(policies["ibja_spot"])
    sample_html = (
        b'<html><input id="HdnGold" value=\'{"labels":["04/12/2026"],"purity999":[125747],"purity916":[115184]}\'/>'
        b'<input id="HdnSilver" value=\'{"labels":["04/12/2026"],"silverRate":[151276]}\'/>'
        b'<span id="GoldRatesCompare999">12575</span>'
        b'<span id="GoldRatesCompare995">12524</span>'
        b'<span id="GoldRatesCompare916">11518</span>'
        b'<span id="GoldRatesCompare750">9431</span></html>'
    )
    parsed = adp.parse_raw(sample_html)
    assert len(parsed) == 1
    assert parsed[0]["gold_999_10g"] == pytest.approx(125750.0)
    assert parsed[0]["gold_916_10g"] == pytest.approx(115180.0)
    assert parsed[0]["silver_999_1kg"] == pytest.approx(151276.0)


def test_ut017_live_adapter_real_formats(tmp_cie_settings) -> None:
    import json as _json

    from cie.adapters import BLSMacroAdapter, FRBG17Adapter, FRBH10Adapter

    policies = load_source_policies(tmp_cie_settings.config_dir)

    h10_html = (
        b"<table><tr><th>26-NOV-26</th><td>ND</td></tr>"
        b"<tr><th>27-NOV-26</th><td>123.9881</td></tr></table>"
    )
    h10_rows = FRBH10Adapter(policies["frb_h10"]).parse_raw(h10_html)
    assert len(h10_rows) == 1
    assert h10_rows[0]["observation_date"] == date(2026, 11, 27)
    assert h10_rows[0]["value"] == pytest.approx(123.9881)

    g17_csv = (
        b"DATASTRUCTURE,IMF:ECOFIN_DSD(1.0)\n"
        b"INDICATOR,INDICATOR Name,Base_Per,2025-01,2025-02,2025-03,2025-04,2025-05,2025-06,"
        b"2025-07,2025-08,2025-09,2025-10,2025-11,2025-12,2026-01\n"
        b"AIP_SA_IX,Industrial Production,2017=100,100,100,100,100,100,100,100,100,100,100,100,100,102.5\n"
    )
    g17_rows = FRBG17Adapter(policies["frb_g17"]).parse_raw(g17_csv)
    assert len(g17_rows) == 13
    assert g17_rows[-1]["observation_date"] == date(2026, 1, 1)
    assert g17_rows[-1]["value"] == pytest.approx(2.5)

    bls_json = _json.dumps(
        {
            "Results": {
                "series": [
                    {
                        "data": [{"year": "2025", "period": "M10", "value": "-"}]
                        + [{"year": "2025", "period": "M11", "value": "300.0"}]
                    }
                ]
            }
        }
    ).encode("utf-8")
    bls_rows = BLSMacroAdapter(policies["bls_macro"]).parse_raw(bls_json)
    assert len(bls_rows) == 1
    assert bls_rows[0]["observation_date"] == date(2025, 11, 1)
