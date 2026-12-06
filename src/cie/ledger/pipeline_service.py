"""Shared traced workflow orchestration for CLI and FastAPI runtime actions."""

from __future__ import annotations

import subprocess
from datetime import UTC, date, datetime, timedelta
from functools import partial
from typing import Any

import numpy as np
import pandas as pd
import structlog

from cie.adapters.base import SourceAdapter, assert_ml_training_allowed
from cie.adapters.ibja_spot import IBJASpotAdapter
from cie.adapters.macro_feeds import (
    AlphaVantageFXAdapter,
    BLSMacroAdapter,
    CFTCCOTAdapter,
    ComexDatabentoAdapter,
    FrankfurterFXAdapter,
    FRBG17Adapter,
    FRBH10Adapter,
    StooqGlobalBullionAdapter,
    USTreasuryYieldAdapter,
    WorldBankPinkSheetAdapter,
)
from cie.adapters.mcx_bhavcopy import MCXBhavcopyAdapter, MCXMarketWatchAdapter
from cie.config import (
    CIESettings,
    load_calendars,
    load_engine_configs,
    load_instruments,
    load_policy_regimes,
    load_source_policies,
)
from cie.domain.calendar import ExchangeCalendar
from cie.domain.models import ApprovalState, EngineRole
from cie.domain.units import log_return_to_price, usd_per_oz_to_inr_per_unit
from cie.engine.registry import EngineRegistry
from cie.ingestion.quality_gate import QualityGate, QualityIssue
from cie.ingestion.raw_store import RawAndNormalizedStore
from cie.ledger.inference_service import fit_and_save_engine, run_daily_tournament_inference
from cie.ledger.repository import (
    ExperimentRunRow,
    ForecastOutcomeRow,
    ForecastRow,
    LedgerRepository,
    ModelVersionRow,
)
from cie.ledger.scoring_service import score_matured_forecasts
from cie.observability import quarantine_payload, retry_transient, traced_step
from cie.quant.features import (
    FEATURE_COLUMNS_V1,
    build_feature_frame_v1,
    build_feature_frame_v2,
    feature_columns_for_version,
)
from cie.quant.parity_engine import resolve_policy_regime
from cie.quant.walk_forward import run_walk_forward

log = structlog.get_logger()


def get_git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "untracked"


def build_all_features(cfg: CIESettings) -> dict[str, int]:
    """Build versioned PIT feature_set=v1 Parquet files for all configured instruments."""
    store = RawAndNormalizedStore(cfg.cie_data_dir)
    if not store.market_parquet.exists():
        raise FileNotFoundError("No market observations available yet. Run live extraction, CSV upload, or demo-seed.")
    mkt = pd.read_parquet(store.market_parquet)
    macro = pd.read_parquet(store.macro_parquet) if store.macro_parquet.exists() else pd.DataFrame()
    instruments = load_instruments(cfg.config_dir)
    cals = load_calendars(cfg.config_dir)
    regimes = load_policy_regimes(cfg.config_dir)
    policies = load_source_policies(cfg.config_dir)

    counts: dict[str, int] = {}
    for iid, inst in instruments.items():
        fdf_v1 = build_feature_frame_v1(mkt, macro, inst, cals["MCX"], regimes, policies)
        out_v1 = cfg.features_dir / "feature_set=v1" / f"instrument={iid.replace(':', '_')}"
        out_v1.mkdir(parents=True, exist_ok=True)
        fdf_v1.to_parquet(out_v1 / "features.parquet", index=False)

        fdf_v2 = build_feature_frame_v2(mkt, macro, inst, cals["MCX"], regimes, policies)
        out_v2 = cfg.features_dir / "feature_set=v2" / f"instrument={iid.replace(':', '_')}"
        out_v2.mkdir(parents=True, exist_ok=True)
        fdf_v2.to_parquet(out_v2 / "features.parquet", index=False)
        counts[iid] = len(fdf_v2)
    return counts


def seed_demo_history(cfg: CIESettings, days: int = 420) -> dict[str, Any]:
    """Generate deterministic synthetic Stage-A research history (offline fallback/sandbox)."""
    repo = LedgerRepository(cfg.cie_db_path)
    repo.init_db()
    policies = load_source_policies(cfg.config_dir)
    repo.sync_data_sources(policies)
    store = RawAndNormalizedStore(cfg.cie_data_dir)
    cals = load_calendars(cfg.config_dir)
    mcx_cal = cals["MCX"]

    rng = np.random.default_rng(42)
    end_d = date(2026, 12, 4)
    start_d = end_d - timedelta(days=int(days * 1.6))
    trading_days: list[date] = []
    cur = start_d
    while cur <= end_d:
        if mcx_cal.is_trading_day(cur):
            trading_days.append(cur)
        cur += timedelta(days=1)
    trading_days = trading_days[-days:]

    mkt_rows: list[dict[str, Any]] = []
    macro_rows: list[dict[str, Any]] = []
    px_gold_usd = 3500.0
    px_silver_usd = 41.0
    fx = 90.0
    tips = 1.95
    ust10 = 4.20
    ust2 = 4.35
    regimes = load_policy_regimes(cfg.config_dir)

    cot_count = 0
    for d in trading_days:
        tips += float(rng.normal(0, 0.02))
        ust10 += float(rng.normal(0, 0.02))
        ust2 += float(rng.normal(0, 0.02))
        fx *= float(np.exp(rng.normal(0.0001, 0.002)))
        px_gold_usd *= float(np.exp(rng.normal(0.0002, 0.008) - 0.015 * (tips - 1.95) * 0.01))
        px_silver_usd *= float(np.exp(rng.normal(0.0002, 0.013)))

        reg = resolve_policy_regime(d, "GOLD", regimes)
        gold_inr = usd_per_oz_to_inr_per_unit(px_gold_usd, fx, 10.0, reg.bcd_pct, reg.aidc_pct, igst_pct=0.0)
        silver_inr = usd_per_oz_to_inr_per_unit(px_silver_usd, fx, 1000.0, reg.bcd_pct, reg.aidc_pct, igst_pct=0.0)

        for comm, inst_id, base_px in (
            ("GOLD", "MCX:GOLD:FRONT_CONTINUOUS", gold_inr),
            ("SILVER", "MCX:SILVER:FRONT_CONTINUOUS", silver_inr),
        ):
            exp_month = d.month + 1 if d.day >= 20 else d.month
            exp_year = d.year + (1 if exp_month > 12 else 0)
            exp_month = ((exp_month - 1) % 12) + 1
            exp_d = date(exp_year, exp_month, 28)
            cid = f"MCX:{comm}:{exp_d.strftime('%Y%m%d')}"
            spread = abs(float(rng.normal(0, 0.004))) * base_px
            mkt_rows.append(
                {
                    "obs_id": f"{cid}:{d.isoformat()}",
                    "contract_id": cid,
                    "instrument_id": inst_id,
                    "expiry_date": exp_d,
                    "session_date": d,
                    "open": base_px,
                    "high": base_px + spread,
                    "low": max(1.0, base_px - spread),
                    "close": base_px,
                    "settlement": base_px,
                    "volume": int(rng.integers(5000, 25000)),
                    "open_interest": int(rng.integers(10000, 30000)),
                    "source_id": "mcx_bhavcopy",
                    "ingested_at_utc": datetime.now(UTC),
                }
            )

        pub_cx = ExchangeCalendar.comex_settlement_utc(d)
        pub_fx = datetime(d.year, d.month, d.day, 22, 0, tzinfo=UTC)
        for sid, val, src, pub in (
            ("COMEX_GOLD_USD_OZ", px_gold_usd, "comex_databento", pub_cx),
            ("COMEX_SILVER_USD_OZ", px_silver_usd, "comex_databento", pub_cx),
            ("USDINR_DAILY", fx, "alpha_fx", pub_fx),
            ("UST_10Y", ust10, "us_treasury", pub_fx),
            ("UST_2Y", ust2, "us_treasury", pub_fx),
            ("TIPS_10Y_REAL", tips, "us_treasury", pub_fx),
            ("FRB_BROAD_USD", 125.0 + float(rng.normal(0, 0.5)), "frb_h10", pub_fx),
            ("BLS_CPI_YOY", 2.9, "bls_macro", pub_fx),
            ("FRB_IP_YOY", 1.2, "frb_g17", pub_fx),
        ):
            macro_rows.append(
                {
                    "macro_id": f"{sid}:{d.isoformat()}",
                    "series_id": sid,
                    "observation_date": d,
                    "published_at_utc": pub,
                    "vintage_id": "v0",
                    "value": float(val),
                    "source_id": src,
                }
            )
        if d.weekday() == 1:
            cot_count += 1
            pub_cot = ExchangeCalendar.cftc_release_utc(d)
            for comm in ("GOLD", "SILVER"):
                macro_rows.append(
                    {
                        "macro_id": f"CFTC_MM_NET_PCT_OI_{comm}:{d.isoformat()}",
                        "series_id": f"CFTC_MM_NET_PCT_OI_{comm}",
                        "observation_date": d,
                        "published_at_utc": pub_cot,
                        "vintage_id": "v0",
                        "value": float(np.clip(rng.normal(0.15, 0.08), -0.5, 0.5)),
                        "source_id": "cftc_cot",
                    }
                )

    store.upsert_market_observations(mkt_rows)
    store.upsert_macro_observations(macro_rows)
    repo.record_ingestion_run("mcx_bhavcopy", "SUCCESS", len(mkt_rows), len(mkt_rows), "demo-seed")
    repo.record_ingestion_run("comex_databento", "SUCCESS", len(trading_days) * 2, len(trading_days) * 2, "demo-seed")
    repo.record_ingestion_run("alpha_fx", "SUCCESS", len(trading_days), len(trading_days), "demo-seed")
    repo.record_ingestion_run("us_treasury", "SUCCESS", len(trading_days) * 3, len(trading_days) * 3, "demo-seed")
    repo.record_ingestion_run("cftc_cot", "SUCCESS", cot_count * 2, cot_count * 2, "demo-seed")
    return {"market_rows": len(mkt_rows), "macro_rows": len(macro_rows), "days": len(trading_days)}


def run_live_extraction(
    cfg: CIESettings,
    lookback_days: int = 30,
    include_mcx: bool = True,
) -> dict[str, Any]:
    """Run live network extraction for zero-key and keyed ML-legal feeds with fault isolation."""
    repo = LedgerRepository(cfg.cie_db_path)
    repo.init_db()
    policies = load_source_policies(cfg.config_dir)
    repo.sync_data_sources(policies)
    store = RawAndNormalizedStore(cfg.cie_data_dir)
    end_d = date.today()
    start_d = end_d - timedelta(days=lookback_days)

    adapters: list[tuple[str, SourceAdapter, str]] = []
    if include_mcx and "mcx_marketwatch" in policies:
        adapters.append(("mcx_marketwatch", MCXMarketWatchAdapter(policies["mcx_marketwatch"]), "market"))
    if "frankfurter_fx" in policies:
        adapters.append(("frankfurter_fx", FrankfurterFXAdapter(policies["frankfurter_fx"]), "macro"))
    adapters.extend(
        [
            ("us_treasury", USTreasuryYieldAdapter(policies["us_treasury"], "daily_treasury_yield_curve"), "macro"),
            (
                "us_treasury",
                USTreasuryYieldAdapter(policies["us_treasury"], "daily_treasury_real_yield_curve"),
                "macro",
            ),
            ("frb_h10", FRBH10Adapter(policies["frb_h10"]), "macro"),
            ("frb_g17", FRBG17Adapter(policies["frb_g17"]), "macro"),
            ("bls_macro", BLSMacroAdapter(policies["bls_macro"], cfg.bls_api_key.get_secret_value()), "macro"),
            ("cftc_cot", CFTCCOTAdapter(policies["cftc_cot"]), "macro"),
            ("world_bank", WorldBankPinkSheetAdapter(policies["world_bank"]), "macro"),
        ]
    )
    if cfg.alphavantage_api_key.get_secret_value():
        adapters.append(
            (
                "alpha_fx",
                AlphaVantageFXAdapter(policies["alpha_fx"], cfg.alphavantage_api_key.get_secret_value()),
                "macro",
            )
        )
    if cfg.databento_api_key.get_secret_value():
        adapters.append(
            (
                "comex_databento",
                ComexDatabentoAdapter(policies["comex_databento"], cfg.databento_api_key.get_secret_value()),
                "macro",
            )
        )
    elif "stooq_comex" in policies:
        adapters.append(("stooq_comex", StooqGlobalBullionAdapter(policies["stooq_comex"], "gc.f"), "macro"))
        adapters.append(("stooq_comex", StooqGlobalBullionAdapter(policies["stooq_comex"], "si.f"), "macro"))

    results: list[dict[str, Any]] = []
    succeeded = 0
    failed = 0
    for sid, adp, kind in adapters:
        assert_ml_training_allowed(adp.policy)
        raw: bytes | None = None
        try:
            with traced_step("ingest_source", source_id=sid):
                raw = retry_transient(partial(adp.fetch_raw, start_d, end_d), op_name=f"fetch_{sid}", max_attempts=2)
                rpath = store.archive_raw(sid, end_d, raw)
                parsed = adp.parse_raw(raw)
                upserted = (
                    store.upsert_market_observations(parsed)
                    if kind == "market"
                    else store.upsert_macro_observations(parsed)
                )
                repo.record_ingestion_run(sid, "SUCCESS", len(parsed), upserted, str(rpath))
                repo.resolve_source_defects(sid)
                succeeded += 1
                results.append(
                    {
                        "source_id": sid,
                        "status": "SUCCESS",
                        "rows_upserted": upserted,
                        "detail": f"Archived {len(parsed)} parsed rows",
                    }
                )
        except Exception as exc:
            failed += 1
            if raw is not None:
                quarantine_payload(cfg.cie_data_dir, sid, raw, reason=str(exc))
            run_id = repo.record_ingestion_run(sid, "FAILED", error_detail=str(exc))
            repo.record_quality_issues(
                run_id,
                [
                    QualityIssue(
                        source_id=sid,
                        rule_code="INGEST_DEFECT",
                        severity="DEGRADE" if adp.policy.criticality != "primary" else "BLOCK",
                        detail=str(exc),
                        session_date=end_d,
                    )
                ],
            )
            log.warning("ingest_failed", source_id=sid, run_id=run_id, error=str(exc))
            results.append(
                {
                    "source_id": sid,
                    "status": "FAILED",
                    "rows_upserted": 0,
                    "detail": str(exc),
                }
            )

    if "ibja_spot" in policies:
        ibja_res = fetch_ibja_physical_rates(cfg)
        results.append(ibja_res)
        if ibja_res["status"] == "SUCCESS":
            succeeded += 1
        else:
            failed += 1
    return {"succeeded": succeeded, "failed": failed, "results": results}


def fetch_ibja_physical_rates(cfg: CIESettings) -> dict[str, Any]:
    """Fetch official IBJA India physical 24K/22K/18K & Silver 999 rates (display-only, never ML)."""
    repo = LedgerRepository(cfg.cie_db_path)
    repo.init_db()
    policies = load_source_policies(cfg.config_dir)
    repo.sync_data_sources(policies)
    store = RawAndNormalizedStore(cfg.cie_data_dir)
    end_d = date.today()
    pol = policies["ibja_spot"]
    adp = IBJASpotAdapter(pol)
    raw: bytes | None = None
    try:
        raw = retry_transient(partial(adp.fetch_raw, end_d - timedelta(days=90), end_d), op_name="fetch_ibja_spot")
        rpath = store.archive_raw("ibja_spot", end_d, raw, ext="html")
        parsed = adp.parse_raw(raw)
        upserted = store.upsert_ibja_spot(parsed)
        repo.record_ingestion_run("ibja_spot", "SUCCESS", len(parsed), upserted, str(rpath))
        return {
            "source_id": "ibja_spot",
            "status": "SUCCESS",
            "rows_upserted": upserted,
            "detail": f"Archived {len(parsed)} IBJA physical spot days (display only)",
        }
    except Exception as exc:
        if raw is not None:
            quarantine_payload(cfg.cie_data_dir, "ibja_spot", raw, reason=str(exc))
        repo.record_ingestion_run("ibja_spot", "FAILED", error_detail=str(exc))
        return {"source_id": "ibja_spot", "status": "FAILED", "rows_upserted": 0, "detail": str(exc)}


def ingest_uploaded_mcx_csv(cfg: CIESettings, raw_bytes: bytes, filename: str = "bhavcopy.csv") -> dict[str, Any]:
    """Archive, validate, and ingest an uploaded MCX Bhavcopy CSV payload."""
    repo = LedgerRepository(cfg.cie_db_path)
    repo.init_db()
    policies = load_source_policies(cfg.config_dir)
    repo.sync_data_sources(policies)
    store = RawAndNormalizedStore(cfg.cie_data_dir)
    pol = policies["mcx_bhavcopy"]
    assert_ml_training_allowed(pol)

    adp = MCXBhavcopyAdapter(pol)
    rows = adp.parse_raw(raw_bytes)
    if not rows:
        raise ValueError(f"No GOLD/SILVER FUTCOM rows found in '{filename}'. Check MCX Bhavcopy CSV columns.")

    latest_dt = max(r["session_date"] for r in rows)
    rpath = store.archive_raw("mcx_bhavcopy", latest_dt, raw_bytes, ext="csv")
    upserted = store.upsert_market_observations(rows)
    opt_rows = adp.parse_options_summary(raw_bytes)
    opt_upserted = store.upsert_macro_observations(opt_rows) if opt_rows else 0
    repo.record_ingestion_run("mcx_bhavcopy", "SUCCESS", len(rows), upserted, str(rpath))
    repo.resolve_source_defects("mcx_bhavcopy")
    repo.resolve_source_defects("mcx_marketwatch")
    return {
        "source_id": "mcx_bhavcopy",
        "filename": filename,
        "rows_parsed": len(rows),
        "rows_upserted": upserted,
        "options_pcr_rows": opt_upserted,
        "latest_session_date": latest_dt.isoformat(),
    }


def run_backtest_for_target(
    cfg: CIESettings,
    engine: str,
    instrument_id: str,
    horizon_td: int,
    seed: int = 42,
) -> dict[str, Any]:
    """Run expanding-window walk-forward evaluation and save fitted model artefact."""
    repo = LedgerRepository(cfg.cie_db_path)
    repo.init_db()
    store = RawAndNormalizedStore(cfg.cie_data_dir)
    if not store.market_parquet.exists():
        raise FileNotFoundError("No market observations found. Seed demo or ingest data first.")
    mkt = pd.read_parquet(store.market_parquet)
    macro = pd.read_parquet(store.macro_parquet) if store.macro_parquet.exists() else pd.DataFrame()
    instruments = load_instruments(cfg.config_dir)
    cals = load_calendars(cfg.config_dir)
    regimes = load_policy_regimes(cfg.config_dir)
    policies = load_source_policies(cfg.config_dir)
    registry = EngineRegistry.from_configs(load_engine_configs(cfg.config_dir))

    inst = instruments[instrument_id]
    reg_eng = registry.get(engine)
    f_ver = reg_eng.engine.capabilities.required_feature_version
    fcols = feature_columns_for_version(f_ver)
    fdf = build_feature_frame_v2(mkt, macro, inst, cals["MCX"], regimes, policies)
    metrics, out_df, _ = run_walk_forward(fdf, reg_eng, fcols, horizon_td=horizon_td, seed=seed)
    git_sha = get_git_sha()
    init_state = ApprovalState.CHAMPION if reg_eng.role == EngineRole.CHAMPION else ApprovalState.SHADOW
    mv_id, _ = fit_and_save_engine(
        fdf,
        reg_eng,
        fcols,
        inst,
        horizon_td,
        cfg.artefacts_dir,
        repo,
        init_state,
        git_commit=git_sha,
    )

    # Enrich & persist daily out-of-sample backtest history for daily performance UI
    spot_map = fdf.set_index("session_date")["settlement"].to_dict() if "settlement" in fdf.columns else {}
    daily_df = out_df.copy()
    daily_df["engine_plugin_id"] = engine
    daily_df["model_version_id"] = mv_id
    daily_df["ref_price"] = [float(spot_map.get(d, np.nan)) for d in daily_df["session_date"]]
    daily_df["pred_p50_price"] = [
        log_return_to_price(r, p) if pd.notna(r) else np.nan
        for r, p in zip(daily_df["ref_price"], daily_df["p50"], strict=True)
    ]
    daily_df["actual_price"] = [
        log_return_to_price(r, y) if pd.notna(r) else np.nan
        for r, y in zip(daily_df["ref_price"], daily_df["y_true"], strict=True)
    ]
    daily_df["abs_err"] = (daily_df["y_true"] - daily_df["p50"]).abs()
    daily_df["rw_abs_err"] = daily_df["y_true"].abs()
    daily_df["covered_80pct"] = (daily_df["y_true"] >= daily_df["p10"]) & (daily_df["y_true"] <= daily_df["p90"])
    daily_df["direction_hit"] = (daily_df["y_true"] >= 0) == (daily_df["p50"] >= 0)
    daily_df["beat_random_walk"] = daily_df["abs_err"] < daily_df["rw_abs_err"]
    daily_df.to_parquet(cfg.artefacts_dir / mv_id / "walk_forward_daily.parquet", index=False)

    eval_slice = daily_df[daily_df["split"] == "holdout"]
    if eval_slice.empty:
        eval_slice = daily_df
    dir_acc_pct = float(eval_slice["direction_hit"].mean() * 100.0) if len(eval_slice) else 0.0
    beat_rw_pct = float(eval_slice["beat_random_walk"].mean() * 100.0) if len(eval_slice) else 0.0

    m_dict = {
        "mae": metrics.mae,
        "rmse": metrics.rmse,
        "mase": metrics.mase,
        "pinball_loss": metrics.pinball_loss,
        "coverage_80pct": metrics.coverage_80pct,
        "mean_width": metrics.mean_width,
        "n_samples": metrics.n_samples,
        "directional_accuracy_pct": dir_acc_pct,
        "beat_random_walk_pct": beat_rw_pct,
        "brier_score": metrics.brier_score,
    }
    repo.save_experiment_run(
        instrument_id=instrument_id,
        horizon_td=horizon_td,
        model_version_id=mv_id,
        feature_version=f_ver,
        git_commit=git_sha,
        seed=seed,
        train_start=pd.to_datetime(fdf["session_date"]).dt.date.min(),
        holdout_end=pd.to_datetime(out_df["session_date"]).dt.date.max(),
        metrics=m_dict,
        passed_gate=metrics.passed_gate,
    )
    return {"model_version_id": mv_id, "passed_gate": metrics.passed_gate, **m_dict}


def run_evaluate_suite(
    cfg: CIESettings,
    instrument_id: str,
    horizon_td: int,
    engines: list[str] | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Run walk-forward backtests across key tournament engines for side-by-side comparison."""
    targets = engines or ["lgbm_quantile_m2", "hgb_quantile_m4", "elastic_net_m1", "ensemble_m3", "random_walk_b0"]
    results: list[dict[str, Any]] = []
    for eid in targets:
        try:
            res = run_backtest_for_target(
                cfg, engine=eid, instrument_id=instrument_id, horizon_td=horizon_td, seed=seed
            )
            results.append({"engine_plugin_id": eid, "status": "SUCCESS", **res})
        except Exception as exc:
            results.append({"engine_plugin_id": eid, "status": "FAILED", "error": str(exc)})
    return {"instrument_id": instrument_id, "horizon_td": horizon_td, "results": results}


def get_walk_forward_daily_performance(
    cfg: CIESettings,
    repo: LedgerRepository,
    instrument_id: str,
    horizon_td: int,
    engine_plugin_id: str | None = None,
) -> dict[str, Any] | None:
    """Load persisted daily walk-forward predictions vs actuals and rolling accuracy stats."""
    from sqlalchemy import select

    with repo.get_session() as sess:
        stmt = (
            select(ExperimentRunRow, ModelVersionRow)
            .join(ModelVersionRow, ExperimentRunRow.model_version_id == ModelVersionRow.model_version_id)
            .where(
                ExperimentRunRow.instrument_id == instrument_id,
                ExperimentRunRow.horizon_td == horizon_td,
            )
            .order_by(ExperimentRunRow.holdout_end.desc())
        )
        if engine_plugin_id:
            stmt = stmt.where(ModelVersionRow.engine_plugin_id == engine_plugin_id)
        match = sess.execute(stmt).first()
        if match is None:
            return None
        exp_row, mv_row = match

    daily_path = cfg.artefacts_dir / mv_row.model_version_id / "walk_forward_daily.parquet"
    if not daily_path.exists():
        return None
    df = pd.read_parquet(daily_path).sort_values("session_date").reset_index(drop=True)
    if df.empty:
        return None

    df["rolling_20d_dir_acc_pct"] = (df["direction_hit"].astype(float).rolling(20, min_periods=5).mean() * 100.0).round(
        1
    )
    df["rolling_20d_cov_pct"] = (df["covered_80pct"].astype(float).rolling(20, min_periods=5).mean() * 100.0).round(1)

    eval_df = df[df["split"] == "holdout"]
    if eval_df.empty:
        eval_df = df

    mae_val = float(eval_df["abs_err"].mean())
    rw_mae = float(eval_df["rw_abs_err"].mean()) if eval_df["rw_abs_err"].mean() > 1e-12 else 1.0
    mase_val = mae_val / rw_mae
    dir_acc = float(eval_df["direction_hit"].mean() * 100.0)
    cov_pct = float(eval_df["covered_80pct"].mean() * 100.0)
    beat_rw = float(eval_df["beat_random_walk"].mean() * 100.0)

    daily_rows: list[dict[str, Any]] = []
    for _, r in df.iterrows():
        dt_val = r["session_date"]
        dt_str = dt_val.isoformat() if hasattr(dt_val, "isoformat") else str(dt_val)[:10]
        daily_rows.append(
            {
                "date": dt_str,
                "split": str(r["split"]),
                "ref_price": float(r["ref_price"]) if pd.notna(r["ref_price"]) else None,
                "pred_p50_price": float(r["pred_p50_price"]) if pd.notna(r["pred_p50_price"]) else None,
                "actual_price": float(r["actual_price"]) if pd.notna(r["actual_price"]) else None,
                "pred_p10_pct": round(float(np.expm1(r["p10"]) * 100.0), 3),
                "pred_p50_pct": round(float(np.expm1(r["p50"]) * 100.0), 3),
                "pred_p90_pct": round(float(np.expm1(r["p90"]) * 100.0), 3),
                "actual_pct": round(float(np.expm1(r["y_true"]) * 100.0), 3),
                "abs_err_pct": round(float(r["abs_err"] * 100.0), 3),
                "direction_hit": bool(r["direction_hit"]),
                "covered_80pct": bool(r["covered_80pct"]),
                "beat_random_walk": bool(r["beat_random_walk"]),
                "rolling_20d_dir_acc_pct": (
                    float(r["rolling_20d_dir_acc_pct"]) if pd.notna(r["rolling_20d_dir_acc_pct"]) else None
                ),
                "rolling_20d_cov_pct": (
                    float(r["rolling_20d_cov_pct"]) if pd.notna(r["rolling_20d_cov_pct"]) else None
                ),
            }
        )

    brier_val = (
        float(np.mean(((eval_df["y_true"].to_numpy() >= 0.0).astype(float) - eval_df["prob_up"].to_numpy()) ** 2))
        if "prob_up" in eval_df.columns
        else 0.25
    )

    return {
        "source": "walk_forward",
        "instrument_id": instrument_id,
        "horizon_td": horizon_td,
        "engine_plugin_id": mv_row.engine_plugin_id,
        "model_version_id": mv_row.model_version_id,
        "summary": {
            "n_total_days": len(df),
            "n_holdout_days": len(eval_df),
            "directional_accuracy_pct": round(dir_acc, 1),
            "coverage_80pct": round(cov_pct, 1),
            "mase": round(mase_val, 3),
            "mae_pct": round(mae_val * 100.0, 3),
            "beat_random_walk_pct": round(beat_rw, 1),
            "brier_score": round(brier_val, 4),
            "passed_gate": bool(exp_row.passed_gate),
            "train_start": exp_row.train_start.isoformat(),
            "holdout_end": exp_row.holdout_end.isoformat(),
        },
        "daily": daily_rows,
    }


def get_live_daily_performance(
    repo: LedgerRepository,
    instrument_id: str,
    horizon_td: int,
    engine_plugin_id: str | None = None,
) -> dict[str, Any]:
    """Return daily scored Forecast+ForecastOutcome accuracy history and pending count."""
    from sqlalchemy import select

    with repo.get_session() as sess:
        pending_stmt = (
            select(ForecastRow)
            .join(ModelVersionRow, ForecastRow.model_version_id == ModelVersionRow.model_version_id)
            .where(
                ForecastRow.instrument_id == instrument_id,
                ForecastRow.horizon_td == horizon_td,
                ForecastRow.status == "PENDING",
            )
        )
        scored_stmt = (
            select(ForecastRow, ForecastOutcomeRow, ModelVersionRow)
            .join(ForecastOutcomeRow, ForecastRow.forecast_id == ForecastOutcomeRow.forecast_id)
            .join(ModelVersionRow, ForecastRow.model_version_id == ModelVersionRow.model_version_id)
            .where(
                ForecastRow.instrument_id == instrument_id,
                ForecastRow.horizon_td == horizon_td,
            )
            .order_by(ForecastRow.as_of_utc.asc())
        )
        if engine_plugin_id:
            pending_stmt = pending_stmt.where(ModelVersionRow.engine_plugin_id == engine_plugin_id)
            scored_stmt = scored_stmt.where(ModelVersionRow.engine_plugin_id == engine_plugin_id)

        pending_rows = sess.scalars(pending_stmt).all()
        joined = sess.execute(scored_stmt).all()

    if not joined:
        return {
            "source": "live",
            "instrument_id": instrument_id,
            "horizon_td": horizon_td,
            "engine_plugin_id": engine_plugin_id,
            "pending_count": len(pending_rows),
            "summary": None,
            "daily": [],
        }

    records: list[dict[str, Any]] = []
    for fc, out, mv in joined:
        dir_hit = (out.actual_log_ret >= 0.0) == (fc.pred_log_ret_p50 >= 0.0)
        beat_rw = out.abs_err < abs(out.actual_log_ret)
        records.append(
            {
                "date": fc.as_of_utc.date().isoformat(),
                "target_date": fc.target_date.isoformat(),
                "split": mv.engine_plugin_id,
                "ref_price": round(float(fc.ref_price), 2),
                "pred_p50_price": round(float(fc.pred_price_p50), 2),
                "actual_price": round(float(out.actual_price), 2),
                "pred_p10_pct": round(float(np.expm1(fc.pred_log_ret_p10) * 100.0), 3),
                "pred_p50_pct": round(float(np.expm1(fc.pred_log_ret_p50) * 100.0), 3),
                "pred_p90_pct": round(float(np.expm1(fc.pred_log_ret_p90) * 100.0), 3),
                "actual_pct": round(float(np.expm1(out.actual_log_ret) * 100.0), 3),
                "abs_err_pct": round(float(out.abs_err * 100.0), 3),
                "direction_hit": bool(dir_hit),
                "covered_80pct": bool(out.covered_80pct),
                "beat_random_walk": bool(beat_rw),
                "_raw_abs_err": float(out.abs_err),
                "_raw_rw_err": abs(float(out.actual_log_ret)),
            }
        )

    rdf = pd.DataFrame(records)
    rdf["rolling_20d_dir_acc_pct"] = (
        rdf["direction_hit"].astype(float).rolling(20, min_periods=3).mean() * 100.0
    ).round(1)
    rdf["rolling_20d_cov_pct"] = (rdf["covered_80pct"].astype(float).rolling(20, min_periods=3).mean() * 100.0).round(1)
    mae_val = float(rdf["_raw_abs_err"].mean())
    rw_mae = float(rdf["_raw_rw_err"].mean()) if rdf["_raw_rw_err"].mean() > 1e-12 else 1.0

    daily_out: list[dict[str, Any]] = []
    for _, r in rdf.iterrows():
        item = {k: v for k, v in r.to_dict().items() if not k.startswith("_")}
        item["rolling_20d_dir_acc_pct"] = (
            float(item["rolling_20d_dir_acc_pct"]) if pd.notna(item["rolling_20d_dir_acc_pct"]) else None
        )
        item["rolling_20d_cov_pct"] = (
            float(item["rolling_20d_cov_pct"]) if pd.notna(item["rolling_20d_cov_pct"]) else None
        )
        daily_out.append(item)

    return {
        "source": "live",
        "instrument_id": instrument_id,
        "horizon_td": horizon_td,
        "engine_plugin_id": engine_plugin_id,
        "pending_count": len(pending_rows),
        "summary": {
            "n_total_days": len(rdf),
            "n_holdout_days": len(rdf),
            "directional_accuracy_pct": round(float(rdf["direction_hit"].mean() * 100.0), 1),
            "coverage_80pct": round(float(rdf["covered_80pct"].mean() * 100.0), 1),
            "mase": round(mae_val / rw_mae, 3),
            "mae_pct": round(mae_val * 100.0, 3),
            "beat_random_walk_pct": round(float(rdf["beat_random_walk"].mean() * 100.0), 1),
            "passed_gate": (mae_val / rw_mae) < 1.0 and (0.70 <= float(rdf["covered_80pct"].mean()) <= 0.90),
            "train_start": daily_out[0]["date"],
            "holdout_end": daily_out[-1]["date"],
        },
        "daily": daily_out,
    }


def run_full_pipeline_refresh(
    cfg: CIESettings,
    as_of: date | None = None,
    instruments_filter: list[str] | None = None,
    with_backup: bool = True,
) -> dict[str, Any]:
    """Score matured forecasts, build PIT features, run QualityGate + tournament predictions."""
    repo = LedgerRepository(cfg.cie_db_path)
    repo.init_db()
    store = RawAndNormalizedStore(cfg.cie_data_dir)
    if not store.market_parquet.exists():
        raise FileNotFoundError("No market observations available yet. Extract live data, upload CSV, or seed demo.")

    backup_path: str | None = None
    if with_backup and cfg.cie_db_path.exists():
        backup_path = str(repo.hot_backup(cfg.backups_dir))

    mkt = pd.read_parquet(store.market_parquet)
    macro = pd.read_parquet(store.macro_parquet) if store.macro_parquet.exists() else pd.DataFrame()
    instruments = load_instruments(cfg.config_dir)
    cals = load_calendars(cfg.config_dir)
    regimes = load_policy_regimes(cfg.config_dir)
    policies = load_source_policies(cfg.config_dir)
    registry = EngineRegistry.from_configs(load_engine_configs(cfg.config_dir))

    scored = score_matured_forecasts(mkt, instruments, cals["MCX"], repo)
    feature_counts = build_all_features(cfg)

    as_of_d = as_of or pd.to_datetime(mkt["session_date"]).dt.date.max()
    gate = QualityGate(policies, cals["MCX"], cals.get("US"))
    target_ids = instruments_filter or list(instruments.keys())
    forecast_summary: list[dict[str, Any]] = []
    for iid in target_ids:
        inst = instruments[iid]
        gres = gate.evaluate_gate(as_of_d, mkt, macro, instrument_id=iid)
        fdf = build_feature_frame_v2(mkt, macro, inst, cals["MCX"], regimes, policies)
        emitted = run_daily_tournament_inference(
            fdf,
            inst,
            cals["MCX"],
            registry,
            gres,
            repo,
            cfg.artefacts_dir,
            FEATURE_COLUMNS_V1,
            as_of_date=as_of_d,
        )
        forecast_summary.append(
            {"instrument_id": iid, "emitted_count": len(emitted), "gate": gres.status.value}
        )
    return {
        "as_of_date": as_of_d.isoformat(),
        "backup_path": backup_path,
        "scored_count": scored,
        "feature_counts": feature_counts,
        "forecasts": forecast_summary,
    }


def run_historical_replay_scoring(
    cfg: CIESettings,
    instrument_id: str,
    horizon_td: int = 5,
    replay_days: int = 15,
) -> dict[str, Any]:
    """Chronologically replay recent matured sessions into the immutable ledger & score outcomes."""
    repo = LedgerRepository(cfg.cie_db_path)
    repo.init_db()
    store = RawAndNormalizedStore(cfg.cie_data_dir)
    if not store.market_parquet.exists():
        raise FileNotFoundError("No market observations available yet.")
    mkt = pd.read_parquet(store.market_parquet)
    macro = pd.read_parquet(store.macro_parquet) if store.macro_parquet.exists() else pd.DataFrame()
    instruments = load_instruments(cfg.config_dir)
    cals = load_calendars(cfg.config_dir)
    regimes = load_policy_regimes(cfg.config_dir)
    policies = load_source_policies(cfg.config_dir)
    registry = EngineRegistry.from_configs(load_engine_configs(cfg.config_dir))

    inst = instruments[instrument_id]
    fdf = build_feature_frame_v2(mkt, macro, inst, cals["MCX"], regimes, policies)
    target_col = f"target_ret_{horizon_td}d"
    matured = fdf[fdf[target_col].notna()].sort_values("session_date").reset_index(drop=True)
    if len(matured) < 60:
        raise ValueError(f"Need at least 60 matured rows to replay (found {len(matured)}).")

    replay_slice = matured.iloc[-min(replay_days, len(matured) - 45) :]
    replay_dates = [pd.to_datetime(d).date() for d in replay_slice["session_date"].tolist()]
    train_cutoff = replay_dates[0]
    train_df = matured[pd.to_datetime(matured["session_date"]).dt.date < train_cutoff]

    # Fit strict pre-replay artefacts per engine so zero future data leaks into replay predictions
    engines = registry.list_for_target(instrument_id, horizon_td)
    fitted_map: dict[str, tuple[str, Any]] = {}
    for reg_eng in engines:
        fcols = feature_columns_for_version(reg_eng.engine.capabilities.required_feature_version)
        init_state = ApprovalState.CHAMPION if reg_eng.role == EngineRole.CHAMPION else ApprovalState.SHADOW
        mv_id, art = fit_and_save_engine(
            train_df,
            reg_eng,
            fcols,
            inst,
            horizon_td,
            cfg.artefacts_dir,
            repo,
            init_state,
            git_commit=get_git_sha(),
        )
        fitted_map[reg_eng.engine_plugin_id] = (mv_id, art)

    from uuid import uuid4

    from cie.domain.models import ForecastRecord, ForecastStatus, QualityStatus
    from cie.engine.conformal import ACIConformalState, apply_aci_bounds

    emitted_count = 0
    for idx in range(len(replay_slice)):
        row_df = replay_slice.iloc[idx : idx + 1]
        obs_date = pd.to_datetime(row_df["session_date"].iloc[0]).date()
        as_of_utc = ExchangeCalendar.mcx_close_utc(obs_date)
        target_date = cals["MCX"].add_trading_days(obs_date, horizon_td)
        ref_price = float(row_df["settlement"].iloc[0])
        sigma_20d = float(row_df["mcx_rv_20d"].iloc[0]) if "mcx_rv_20d" in row_df else 0.15

        for reg_eng in engines:
            mv_id, art = fitted_map[reg_eng.engine_plugin_id]
            out = reg_eng.engine.predict(row_df, art)
            aci_state = ACIConformalState.from_dict(art.conformal_state)
            use_raw = reg_eng.engine.capabilities.supports_quantiles
            p10_ret, p90_ret = apply_aci_bounds(
                p50=out.p50_ret,
                sigma_20d_annual=sigma_20d,
                horizon_td=horizon_td,
                state=aci_state,
                p10_raw=out.p10_ret if use_raw else None,
                p90_raw=out.p90_ret if use_raw else None,
            )
            rec = ForecastRecord(
                forecast_id=f"rep_{obs_date.strftime('%Y%m%d')}_{inst.commodity.lower()}_{horizon_td}d_{reg_eng.engine_plugin_id}_{uuid4().hex[:6]}",
                created_at_utc=datetime.now(UTC),
                as_of_utc=as_of_utc,
                instrument_id=instrument_id,
                horizon_td=horizon_td,
                target_date=target_date,
                ref_price=ref_price,
                pred_log_ret_p10=p10_ret,
                pred_log_ret_p50=out.p50_ret,
                pred_log_ret_p90=p90_ret,
                pred_price_p10=log_return_to_price(ref_price, p10_ret),
                pred_price_p50=log_return_to_price(ref_price, out.p50_ret),
                pred_price_p90=log_return_to_price(ref_price, p90_ret),
                dir_prob_up=out.dir_prob_up,
                model_version_id=mv_id,
                engine_role=reg_eng.role,
                data_quality_flag=QualityStatus.OK,
                top_drivers=reg_eng.engine.explain(row_df, art),
                status=ForecastStatus.PENDING,
                metadata={"replayed": True},
            )
            repo.append_forecast(rec)
            emitted_count += 1

    scored_count = score_matured_forecasts(mkt, instruments, cals["MCX"], repo)
    return {
        "instrument_id": instrument_id,
        "horizon_td": horizon_td,
        "replay_days": len(replay_slice),
        "emitted_count": emitted_count,
        "scored_count": scored_count,
    }
