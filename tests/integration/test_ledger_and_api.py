"""Tier 2 Integration Tests (IT-001 to IT-008)."""

from __future__ import annotations

import json
from datetime import UTC, date, datetime

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import text
from sqlalchemy.exc import DBAPIError

from cie.adapters.macro_feeds import CFTCCOTAdapter, USTreasuryYieldAdapter
from cie.adapters.mcx_bhavcopy import MCXBhavcopyAdapter
from cie.api.main import create_app
from cie.config import load_calendars, load_engine_configs, load_instruments, load_policy_regimes, load_source_policies
from cie.domain.models import ApprovalState, EngineRole, ForecastRecord, QualityStatus
from cie.engine.registry import EngineRegistry
from cie.ingestion.quality_gate import QualityGate
from cie.ingestion.raw_store import RawAndNormalizedStore
from cie.ledger.inference_service import run_daily_tournament_inference
from cie.ledger.repository import LedgerRepository
from cie.quant.features import FEATURE_COLUMNS_V1, build_feature_frame_v1


def test_it001_it002_adapters_and_idempotency(tmp_cie_settings) -> None:
    policies = load_source_policies(tmp_cie_settings.config_dir)
    store = RawAndNormalizedStore(tmp_cie_settings.cie_data_dir)

    mcx_csv = (
        b"INSTRUMENT_NAME,SYMBOL,EXPIRY_DATE,DATE,OPEN,HIGH,LOW,CLOSE,SETTLEMENT_PRICE,VOLUME,OPEN_INTEREST\n"
        b"FUTCOM,GOLD,31-Dec-2026,04-Dec-2026,78000,78500,77800,78300,78350,12000,25000\n"
    )
    rows = MCXBhavcopyAdapter(policies["mcx_bhavcopy"]).parse_raw(mcx_csv)
    store.upsert_market_observations(rows)
    store.upsert_market_observations(rows)  # Re-run identical batch
    assert len(store.query_duckdb(f"SELECT * FROM '{store.market_parquet.as_posix()}'")) == 1

    ust_xml = (
        b"<feed><entry><content><properties>"
        b"<NEW_DATE>2026-12-04T00:00:00</NEW_DATE><TC_10YEAR>1.92</TC_10YEAR>"
        b"</properties></content></entry></feed>"
    )
    cftc_json = json.dumps(
        [
            {
                "commodity_name": "GOLD",
                "report_date_as_yyyy_mm_dd": "2026-12-01T00:00:00.000",
                "open_interest_all": "500000",
                "m_money_positions_long_all": "200000",
                "m_money_positions_short_all": "50000",
            }
        ]
    ).encode("utf-8")
    m1 = USTreasuryYieldAdapter(policies["us_treasury"]).parse_raw(ust_xml)
    m2 = CFTCCOTAdapter(policies["cftc_cot"]).parse_raw(cftc_json)
    store.upsert_macro_observations(m1 + m2)
    store.upsert_macro_observations(m1 + m2)
    assert len(store.query_duckdb(f"SELECT * FROM '{store.macro_parquet.as_posix()}'")) == 2

    # Also verify FRB H.10, FRB G.17, BLS, and SmartAPI adapters parse cleanly
    from cie.adapters import AngelSmartAPIAdapter, BLSMacroAdapter, FRBG17Adapter, FRBH10Adapter

    h10 = FRBH10Adapter(policies["frb_h10"]).parse_raw(b"date,DTWEXBGS\n2026-12-04,125.4\n")
    g17 = FRBG17Adapter(policies["frb_g17"]).parse_raw(
        b"observation_date,INDPRO\n"
        + "\n".join(f"2025-{m:02d}-01,100.0" for m in range(1, 13)).encode()
        + b"\n2026-01-01,102.0\n"
    )
    bls = BLSMacroAdapter(policies["bls_macro"]).parse_raw(
        json.dumps(
            {
                "Results": {
                    "series": [
                        {
                            "data": [{"year": "2025", "period": f"M{m:02d}", "value": "300.0"} for m in range(1, 13)]
                            + [{"year": "2026", "period": "M01", "value": "309.0"}]
                        }
                    ]
                }
            }
        ).encode("utf-8")
    )
    smart = AngelSmartAPIAdapter(policies["angel_smartapi"]).parse_raw(
        json.dumps(
            {"symbol": "GOLD", "expiry_date": "2026-12-31", "data": [["2026-12-04", 78000, 78400, 77900, 78300, 500]]}
        ).encode()
    )
    assert h10[0]["series_id"] == "FRB_BROAD_USD"
    assert g17[-1]["value"] == pytest.approx(2.0)
    assert bls[-1]["value"] == pytest.approx(3.0)
    assert smart[0]["settlement"] == pytest.approx(78300.0)


def test_it005_duckdb_and_sqlite_wal_concurrency(tmp_cie_settings, synthetic_market_and_macro) -> None:
    mkt_df, _ = synthetic_market_and_macro
    store = RawAndNormalizedStore(tmp_cie_settings.cie_data_dir)
    store.upsert_market_observations(mkt_df.to_dict("records"))
    repo = LedgerRepository(tmp_cie_settings.cie_db_path)
    repo.init_db()
    df_read = store.query_duckdb(f"SELECT COUNT(*) AS n FROM '{store.market_parquet.as_posix()}'", read_only=True)
    assert int(df_read["n"].iloc[0]) == len(mkt_df)
    bk = repo.hot_backup(tmp_cie_settings.backups_dir)
    assert bk.exists()


def test_it003_it004_it008_ledger_immutability_and_rollback(tmp_cie_settings) -> None:
    repo = LedgerRepository(tmp_cie_settings.cie_db_path)
    repo.init_db()
    repo.register_model_version(
        "m1_v1",
        "elastic_net_m1",
        "MCX:GOLD:FRONT_CONTINUOUS",
        5,
        "v1",
        "abc",
        date(2026, 11, 1),
        ApprovalState.CHAMPION,
        "a.pkl",
    )
    repo.register_model_version(
        "m2_v1",
        "lgbm_quantile_m2",
        "MCX:GOLD:FRONT_CONTINUOUS",
        5,
        "v1",
        "def",
        date(2026, 12, 1),
        ApprovalState.SHADOW,
        "b.pkl",
    )

    rec = ForecastRecord(
        forecast_id="fc_test_1",
        created_at_utc=datetime.now(UTC),
        as_of_utc=datetime(2026, 12, 4, 18, 25, tzinfo=UTC),
        instrument_id="MCX:GOLD:FRONT_CONTINUOUS",
        horizon_td=5,
        target_date=date(2026, 12, 11),
        ref_price=78000.0,
        pred_log_ret_p10=-0.01,
        pred_log_ret_p50=0.005,
        pred_log_ret_p90=0.02,
        pred_price_p10=77224.0,
        pred_price_p50=78391.0,
        pred_price_p90=79575.0,
        model_version_id="m1_v1",
        engine_role=EngineRole.CHAMPION,
        data_quality_flag=QualityStatus.OK,
    )
    repo.append_forecast(rec)

    # IT-003: Trigger blocks mutating predictions or deleting forecast rows
    with pytest.raises(DBAPIError), repo.engine.begin() as conn:
        conn.execute(text("UPDATE forecast SET pred_log_ret_p50 = 0.99 WHERE forecast_id = 'fc_test_1'"))
    with pytest.raises(DBAPIError), repo.engine.begin() as conn:
        conn.execute(text("DELETE FROM forecast WHERE forecast_id = 'fc_test_1'"))

    # IT-004: Status transition PENDING -> SCORED is allowed
    with repo.engine.begin() as conn:
        conn.execute(text("UPDATE forecast SET status = 'SCORED' WHERE forecast_id = 'fc_test_1'"))

    # IT-008: Promote m2_v1 then rollback to m1_v1
    repo.promote_model("m2_v1")
    restored = repo.rollback_model("MCX:GOLD:FRONT_CONTINUOUS", 5)
    assert restored == "m1_v1"
    # Verify historical forecast remains untouched
    assert repo.get_latest_forecast("MCX:GOLD:FRONT_CONTINUOUS", 5).pred_log_ret_p50 == pytest.approx(0.005)


def test_it006_it007_fastapi_contracts_and_503_blocked(tmp_cie_settings, synthetic_market_and_macro) -> None:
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
    emitted = run_daily_tournament_inference(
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
    assert len(emitted) >= 3

    app = create_app(tmp_cie_settings)
    client = TestClient(app)

    r_ok = client.get("/v1/forecasts/latest", params={"instrument_id": gold.instrument_id, "horizon_td": 5})
    assert r_ok.status_code == 200
    body = r_ok.json()
    assert body["instrument"]["unit"] == "INR/10g"
    assert body["prediction"]["nominal_coverage"] == 0.80

    assert client.get("/v1/engines").status_code == 200
    assert client.get("/v1/data-health").status_code == 200
    assert (
        client.get("/v1/forecasts/latest", params={"instrument_id": gold.instrument_id, "horizon_td": 99}).status_code
        == 422
    )

    # IT-007: Record BLOCKED audit -> API must return 503 with last_valid_forecast_id
    repo.record_blocked_audit(gold.instrument_id, "MCX_PRIMARY_STALE", "Missing Bhavcopy")
    r_blk = client.get("/v1/forecasts/latest", params={"instrument_id": gold.instrument_id, "horizon_td": 5})
    assert r_blk.status_code == 503
    assert r_blk.json()["code"] == "FORECAST_BLOCKED"
    assert r_blk.json()["last_valid_forecast_id"] is not None
