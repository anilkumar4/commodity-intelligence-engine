"""Tier 4 End-to-End & Pluggable Engine SPI Tests (E2E-001 to E2E-006)."""

from __future__ import annotations

from datetime import date

import pandas as pd

from cie.config import load_calendars, load_engine_configs, load_instruments, load_policy_regimes, load_source_policies
from cie.domain.models import DriverAttribution, EngineRole
from cie.engine.registry import EngineRegistry
from cie.engine.spi import EngineArtefact, EngineCapabilities, EngineOutput
from cie.ingestion.quality_gate import QualityGate
from cie.ingestion.raw_store import RawAndNormalizedStore
from cie.ledger.inference_service import run_daily_tournament_inference
from cie.ledger.repository import LedgerRepository
from cie.ledger.scoring_service import score_matured_forecasts
from cie.quant.features import FEATURE_COLUMNS_V1, build_feature_frame_v1
from cie.quant.walk_forward import run_walk_forward


class CustomSuperiorDemoEngine:
    """Custom ForecastEngine plugin injected purely via config without editing core CIE."""

    engine_id = "custom_superior_demo"
    version = "0.1.0"
    capabilities = EngineCapabilities(supports_quantiles=False, supports_explanations=True)

    def fit(self, train_df, target_col, horizon_td, feature_cols, config):
        mu = float(train_df[target_col].dropna().mean()) * 0.5
        return EngineArtefact(self.engine_id, self.version, horizon_td, feature_cols, payload={"mu": mu})

    def predict(self, feature_row, artefact):
        return EngineOutput(p50_ret=float(artefact.payload["mu"]), dir_prob_up=0.52)

    def explain(self, feature_row, artefact):
        return [
            DriverAttribution(feature="custom_signal", contribution=float(artefact.payload["mu"]), method="CustomDemo")
        ]


def test_e2e001_zero_core_edit_pluggable_engine(tmp_cie_settings, synthetic_market_and_macro) -> None:
    mkt_df, macro_df = synthetic_market_and_macro
    policies = load_source_policies(tmp_cie_settings.config_dir)
    cal = load_calendars(tmp_cie_settings.config_dir)["MCX"]
    inst = load_instruments(tmp_cie_settings.config_dir)["MCX:GOLD:FRONT_CONTINUOUS"]
    regimes = load_policy_regimes(tmp_cie_settings.config_dir)

    configs = load_engine_configs(tmp_cie_settings.config_dir)
    configs.append(
        {
            "engine_plugin_id": "custom_superior_demo",
            "class_path": "tests.e2e.test_pluggable_engine_and_pipeline:CustomSuperiorDemoEngine",
            "role": "SHADOW",
            "instruments": [inst.instrument_id],
            "horizons": [5],
            "params": {},
        }
    )
    registry = EngineRegistry.from_configs(configs)
    fdf = build_feature_frame_v1(mkt_df, macro_df, inst, cal, regimes, policies)
    reg_custom = registry.get("custom_superior_demo")

    metrics, _, _ = run_walk_forward(
        fdf, reg_custom, FEATURE_COLUMNS_V1, horizon_td=5, min_train_rows=120, holdout_rows=60
    )
    assert metrics.n_samples >= 40


def test_e2e002_e2e003_tournament_and_auto_scoring(tmp_cie_settings, synthetic_market_and_macro) -> None:
    mkt_df, macro_df = synthetic_market_and_macro
    store = RawAndNormalizedStore(tmp_cie_settings.cie_data_dir)
    store.upsert_market_observations(mkt_df.to_dict("records"))
    store.upsert_macro_observations(macro_df.to_dict("records"))

    repo = LedgerRepository(tmp_cie_settings.cie_db_path)
    repo.init_db()
    policies = load_source_policies(tmp_cie_settings.config_dir)
    repo.sync_data_sources(policies)
    insts = load_instruments(tmp_cie_settings.config_dir)
    cals = load_calendars(tmp_cie_settings.config_dir)
    regimes = load_policy_regimes(tmp_cie_settings.config_dir)
    registry = EngineRegistry.from_configs(load_engine_configs(tmp_cie_settings.config_dir))

    gold = insts["MCX:GOLD:FRONT_CONTINUOUS"]
    all_days = sorted(pd.to_datetime(mkt_df["session_date"]).dt.date.unique())
    as_of_past = all_days[-25]  # 25 trading days before end of synthetic sample!

    mkt_past = mkt_df[pd.to_datetime(mkt_df["session_date"]).dt.date <= as_of_past]
    macro_past = macro_df[pd.to_datetime(macro_df["observation_date"]).dt.date <= as_of_past]

    fdf_past = build_feature_frame_v1(mkt_past, macro_past, gold, cals["MCX"], regimes, policies)
    gres = QualityGate(policies, cals["MCX"], cals["US"]).evaluate_gate(
        as_of_past, mkt_past, macro_past, gold.instrument_id
    )
    emitted = run_daily_tournament_inference(
        fdf_past,
        gold,
        cals["MCX"],
        registry,
        gres,
        repo,
        tmp_cie_settings.artefacts_dir,
        FEATURE_COLUMNS_V1,
        as_of_date=as_of_past,
    )
    # Must emit Champion + Shadow + Baseline across all 3 horizons (1, 5, 20)
    roles = {e.engine_role for e in emitted}
    assert EngineRole.CHAMPION in roles and EngineRole.SHADOW in roles and EngineRole.BASELINE in roles

    # Now advance to latest day (`all_days[-1]`) -> all 1d, 5d, and 20d forecasts from 25 days ago must score!
    scored_n = score_matured_forecasts(mkt_df, insts, cals["MCX"], repo, current_mcx_date=all_days[-1])
    assert scored_n == len(emitted)


def test_e2e004_stale_block_and_recovery(tmp_cie_settings, synthetic_market_and_macro) -> None:
    import pytest

    from cie.domain.errors import DataQualityBlockedError
    from cie.domain.models import QualityStatus

    mkt_df, macro_df = synthetic_market_and_macro
    repo = LedgerRepository(tmp_cie_settings.cie_db_path)
    repo.init_db()
    policies = load_source_policies(tmp_cie_settings.config_dir)
    insts = load_instruments(tmp_cie_settings.config_dir)
    cals = load_calendars(tmp_cie_settings.config_dir)
    regimes = load_policy_regimes(tmp_cie_settings.config_dir)
    registry = EngineRegistry.from_configs(load_engine_configs(tmp_cie_settings.config_dir))
    gold = insts["MCX:GOLD:FRONT_CONTINUOUS"]

    all_days = sorted(pd.to_datetime(mkt_df["session_date"]).dt.date.unique())
    missing_day = all_days[-1]
    mkt_stale = mkt_df[pd.to_datetime(mkt_df["session_date"]).dt.date < missing_day]
    fdf = build_feature_frame_v1(mkt_stale, macro_df, gold, cals["MCX"], regimes, policies)
    gres_blk = QualityGate(policies, cals["MCX"], cals["US"]).evaluate_gate(
        missing_day, mkt_stale, macro_df, gold.instrument_id
    )
    assert gres_blk.status == QualityStatus.BLOCKED
    with pytest.raises(DataQualityBlockedError):
        run_daily_tournament_inference(
            fdf, gold, cals["MCX"], registry, gres_blk, repo, tmp_cie_settings.artefacts_dir, FEATURE_COLUMNS_V1
        )

    # Now supply the missing day -> recovers cleanly to OK
    gres_ok = QualityGate(policies, cals["MCX"], cals["US"]).evaluate_gate(
        missing_day, mkt_df, macro_df, gold.instrument_id
    )
    assert gres_ok.status == QualityStatus.OK


def test_e2e005_streamlit_ui_smoke(tmp_cie_settings, synthetic_market_and_macro, monkeypatch) -> None:
    from pathlib import Path

    import httpx
    from fastapi.testclient import TestClient
    from streamlit.testing.v1 import AppTest

    from cie.api.main import create_app

    mkt_df, macro_df = synthetic_market_and_macro
    store = RawAndNormalizedStore(tmp_cie_settings.cie_data_dir)
    store.upsert_market_observations(mkt_df.to_dict("records"))
    store.upsert_macro_observations(macro_df.to_dict("records"))
    repo = LedgerRepository(tmp_cie_settings.cie_db_path)
    repo.init_db()
    policies = load_source_policies(tmp_cie_settings.config_dir)
    repo.sync_data_sources(policies)
    insts = load_instruments(tmp_cie_settings.config_dir)
    cals = load_calendars(tmp_cie_settings.config_dir)
    regimes = load_policy_regimes(tmp_cie_settings.config_dir)
    registry = EngineRegistry.from_configs(load_engine_configs(tmp_cie_settings.config_dir))
    gold = insts["MCX:GOLD:FRONT_CONTINUOUS"]
    fdf = build_feature_frame_v1(mkt_df, macro_df, gold, cals["MCX"], regimes, policies)
    latest_d = fdf["session_date"].max()
    gres = QualityGate(policies, cals["MCX"], cals["US"]).evaluate_gate(latest_d, mkt_df, macro_df, gold.instrument_id)
    run_daily_tournament_inference(
        fdf,
        gold,
        cals["MCX"],
        registry,
        gres,
        repo,
        tmp_cie_settings.artefacts_dir,
        FEATURE_COLUMNS_V1,
        as_of_date=latest_d,
    )

    api_client = TestClient(create_app(tmp_cie_settings))
    orig_get = httpx.Client.get
    orig_post = httpx.Client.post

    def _mock_get(self_client, url: str, params=None, **kwargs):
        if isinstance(self_client, TestClient):
            return orig_get(self_client, url, params=params, **kwargs)
        rel = url.replace("http://127.0.0.1:8000", "")
        return api_client.get(rel, params=params)

    def _mock_post(self_client, url: str, json=None, **kwargs):
        if isinstance(self_client, TestClient):
            return orig_post(self_client, url, json=json, **kwargs)
        rel = url.replace("http://127.0.0.1:8000", "")
        return api_client.post(rel, json=json)

    monkeypatch.setattr(httpx.Client, "get", _mock_get)
    monkeypatch.setattr(httpx.Client, "post", _mock_post)
    app_path = Path("src/cie/ui/app.py").resolve()
    at = AppTest.from_file(app_path).run(timeout=20)
    assert not at.exception
    assert any("Observed MCX Settlement" in m.label for m in at.metric)
    assert len(at.echarts_chart) >= 1

    # Switch Overview chart mode to OHLC Candlesticks + Indicators
    at.segmented_control(key="overview_chart_mode").set_value("candles").run(timeout=20)
    assert not at.exception
    assert len(at.echarts_chart) >= 1

    # Switch across all remaining pages in st.navigation
    for page_rel in (
        "app_pages/live_data.py",
        "app_pages/strategy_lab.py",
        "app_pages/drivers.py",
        "app_pages/scorecard.py",
        "app_pages/diagnostics.py",
    ):
        at.switch_page(page_rel).run(timeout=20)
        assert not at.exception


def test_e2e006_raw_archive_and_store_rebuild(tmp_cie_settings) -> None:
    from cie.adapters import MCXBhavcopyAdapter

    policies = load_source_policies(tmp_cie_settings.config_dir)
    store = RawAndNormalizedStore(tmp_cie_settings.cie_data_dir)
    csv_bytes = (
        b"INSTRUMENT_NAME,SYMBOL,EXPIRY_DATE,DATE,OPEN,HIGH,LOW,CLOSE,SETTLEMENT_PRICE,VOLUME,OPEN_INTEREST\n"
        b"FUTCOM,GOLD,31-Dec-2026,04-Dec-2026,78000,78500,77800,78300,78350,12000,25000\n"
    )
    store.archive_raw("mcx_bhavcopy", date(2026, 12, 4), csv_bytes)
    adp = MCXBhavcopyAdapter(policies["mcx_bhavcopy"])
    raw_files = list((store.raw_dir / "mcx_bhavcopy").rglob("*.dat"))
    assert len(raw_files) == 1
    rebuilt_rows = adp.parse_raw(raw_files[0].read_bytes())
    store.upsert_market_observations(rebuilt_rows)
    assert len(pd.read_parquet(store.market_parquet)) == 1
