"""Typer CLI orchestrating ingestion, PIT features, walk-forward backtests, tournament, and recovery."""

from __future__ import annotations

import json
import subprocess
from datetime import UTC, date, datetime, timedelta
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import structlog
import typer

from cie.adapters.base import assert_ml_training_allowed
from cie.adapters.macro_feeds import (
    AlphaVantageFXAdapter,
    BLSMacroAdapter,
    CFTCCOTAdapter,
    ComexDatabentoAdapter,
    FRBG17Adapter,
    FRBH10Adapter,
    USTreasuryYieldAdapter,
    WorldBankPinkSheetAdapter,
)
from cie.adapters.mcx_bhavcopy import AngelSmartAPIAdapter, MCXBhavcopyAdapter
from cie.config import (
    CIESettings,
    load_calendars,
    load_engine_configs,
    load_instruments,
    load_policy_regimes,
    load_source_policies,
)
from cie.domain.calendar import ExchangeCalendar
from cie.domain.models import ApprovalState
from cie.engine.registry import EngineRegistry
from cie.ingestion.quality_gate import QualityGate, QualityIssue
from cie.ingestion.raw_store import RawAndNormalizedStore
from cie.ledger.inference_service import fit_and_save_engine, run_daily_tournament_inference
from cie.ledger.repository import LedgerRepository
from cie.ledger.scoring_service import score_matured_forecasts
from cie.logging_config import bind_trace_context, configure_logging
from cie.observability import quarantine_payload, retry_transient, run_diagnostics, traced_step
from cie.quant.features import FEATURE_COLUMNS_V1, build_feature_frame_v1
from cie.quant.walk_forward import run_walk_forward

log = structlog.get_logger()
app = typer.Typer(help="Commodity Intelligence Engine (CIE) CLI")
db_app = typer.Typer(help="Database lifecycle commands")
model_app = typer.Typer(help="Model registry promotion & rollback")
defects_app = typer.Typer(help="Defect & quality incident management")
app.add_typer(db_app, name="db")
app.add_typer(model_app, name="model")
app.add_typer(defects_app, name="defects")


def _git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "untracked"


@db_app.command("init")
def db_init() -> None:
    """Initialize SQLite WAL ledger, immutability triggers, and source metadata."""
    cfg = CIESettings()
    repo = LedgerRepository(cfg.cie_db_path)
    repo.init_db()
    repo.sync_data_sources(load_source_policies(cfg.config_dir))
    typer.echo(f"Initialized ledger at {cfg.cie_db_path}")


@app.command("demo-seed")
def demo_seed(days: int = 420) -> None:
    """Generate deterministic synthetic Stage-A research history (offline) to exercise full pipeline."""
    cfg = CIESettings()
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

    mkt_rows = []
    macro_rows = []
    px_gold_usd = 2400.0
    px_silver_usd = 29.0
    fx = 83.5
    tips = 1.95
    ust10 = 4.20
    ust2 = 4.35
    regimes = load_policy_regimes(cfg.config_dir)

    from cie.domain.units import usd_per_oz_to_inr_per_unit
    from cie.quant.parity_engine import resolve_policy_regime

    cot_count = 0
    for d in trading_days:
        tips += float(rng.normal(0, 0.02))
        ust10 += float(rng.normal(0, 0.02))
        ust2 += float(rng.normal(0, 0.02))
        fx *= float(np.exp(rng.normal(0.0001, 0.002)))
        px_gold_usd *= float(np.exp(rng.normal(0.0002, 0.008) - 0.015 * (tips - 1.95) * 0.01))
        px_silver_usd *= float(np.exp(rng.normal(0.0002, 0.013)))

        reg = resolve_policy_regime(d, "GOLD", regimes)
        gold_inr = usd_per_oz_to_inr_per_unit(px_gold_usd, fx, 10.0, reg.bcd_pct, reg.aidc_pct, reg.igst_pct)
        silver_inr = usd_per_oz_to_inr_per_unit(px_silver_usd, fx, 1000.0, reg.bcd_pct, reg.aidc_pct, reg.igst_pct)

        for comm, inst_id, base_px in (
            ("GOLD", "MCX:GOLD:FRONT_CONTINUOUS", gold_inr),
            ("SILVER", "MCX:SILVER:FRONT_CONTINUOUS", silver_inr),
        ):
            # Monthly synthetic expiry at end of month/next month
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
        if d.weekday() == 1:  # Tuesday CFTC snapshot released Friday 15:30 ET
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
    typer.echo(f"Seeded {len(mkt_rows)} MCX rows and {len(macro_rows)} macro rows into {cfg.cie_data_dir}.")


@app.command("ingest")
def ingest(
    backfill_file: Path | None = None,
    source_id: str = "mcx_bhavcopy",
    lookback_days: int = 30,
) -> None:
    """Ingest permitted market & macro feeds or backfill from a local raw file."""
    cfg = CIESettings()
    repo = LedgerRepository(cfg.cie_db_path)
    repo.init_db()
    policies = load_source_policies(cfg.config_dir)
    repo.sync_data_sources(policies)
    store = RawAndNormalizedStore(cfg.cie_data_dir)
    end_d = date.today()
    start_d = end_d - timedelta(days=lookback_days)

    if backfill_file is not None:
        pol = policies[source_id]
        assert_ml_training_allowed(pol)
        raw_bytes = backfill_file.read_bytes()
        raw_path = store.archive_raw(source_id, end_d, raw_bytes)
        if source_id == "mcx_bhavcopy":
            rows = MCXBhavcopyAdapter(pol).parse_raw(raw_bytes)
            n = store.upsert_market_observations(rows)
        elif source_id == "angel_smartapi":
            rows = AngelSmartAPIAdapter(pol).parse_raw(raw_bytes)
            n = store.upsert_market_observations(rows)
        elif source_id == "alpha_fx":
            rows = AlphaVantageFXAdapter(pol).parse_raw(raw_bytes)
            n = store.upsert_macro_observations(rows)
        elif source_id == "us_treasury":
            rows = USTreasuryYieldAdapter(pol).parse_raw(raw_bytes)
            n = store.upsert_macro_observations(rows)
        elif source_id == "frb_h10":
            rows = FRBH10Adapter(pol).parse_raw(raw_bytes)
            n = store.upsert_macro_observations(rows)
        elif source_id == "frb_g17":
            rows = FRBG17Adapter(pol).parse_raw(raw_bytes)
            n = store.upsert_macro_observations(rows)
        elif source_id == "bls_macro":
            rows = BLSMacroAdapter(pol).parse_raw(raw_bytes)
            n = store.upsert_macro_observations(rows)
        elif source_id == "cftc_cot":
            rows = CFTCCOTAdapter(pol).parse_raw(raw_bytes)
            n = store.upsert_macro_observations(rows)
        elif source_id == "comex_databento":
            rows = ComexDatabentoAdapter(pol).parse_raw(raw_bytes)
            n = store.upsert_macro_observations(rows)
        elif source_id == "world_bank":
            rows = WorldBankPinkSheetAdapter(pol).parse_raw(raw_bytes)
            n = store.upsert_macro_observations(rows)
        else:
            raise typer.BadParameter(f"Unsupported backfill source_id: {source_id}")
        repo.record_ingestion_run(source_id, "SUCCESS", len(rows), n, str(raw_path))
        typer.echo(f"Backfilled {n} rows for {source_id}")
        return

    # Live Stage-A network adapters (public domain always enabled; API-key feeds when keys set)
    adapters = [
        ("us_treasury", USTreasuryYieldAdapter(policies["us_treasury"], "daily_treasury_yield_curve"), "macro"),
        ("us_treasury", USTreasuryYieldAdapter(policies["us_treasury"], "daily_treasury_real_yield_curve"), "macro"),
        ("frb_h10", FRBH10Adapter(policies["frb_h10"]), "macro"),
        ("frb_g17", FRBG17Adapter(policies["frb_g17"]), "macro"),
        ("bls_macro", BLSMacroAdapter(policies["bls_macro"], cfg.bls_api_key.get_secret_value()), "macro"),
        ("cftc_cot", CFTCCOTAdapter(policies["cftc_cot"]), "macro"),
        ("world_bank", WorldBankPinkSheetAdapter(policies["world_bank"]), "macro"),
    ]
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

    for sid, adp, kind in adapters:
        assert_ml_training_allowed(adp.policy)
        raw: bytes | None = None
        try:
            with traced_step("ingest_source", source_id=sid):
                raw = retry_transient(partial(adp.fetch_raw, start_d, end_d), op_name=f"fetch_{sid}")
                rpath = store.archive_raw(sid, end_d, raw)
                parsed = adp.parse_raw(raw)
                upserted = (
                    store.upsert_market_observations(parsed)
                    if kind == "market"
                    else store.upsert_macro_observations(parsed)
                )
                repo.record_ingestion_run(sid, "SUCCESS", len(parsed), upserted, str(rpath))
                repo.resolve_source_defects(sid)
                typer.echo(f"[{sid}] ingested {upserted} rows")
        except Exception as exc:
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


@app.command("build-features")
def build_features() -> None:
    """Build versioned PIT feature_set=v1 Parquet files for configured instruments."""
    cfg = CIESettings()
    store = RawAndNormalizedStore(cfg.cie_data_dir)
    mkt = pd.read_parquet(store.market_parquet)
    macro = pd.read_parquet(store.macro_parquet) if store.macro_parquet.exists() else pd.DataFrame()
    instruments = load_instruments(cfg.config_dir)
    cals = load_calendars(cfg.config_dir)
    regimes = load_policy_regimes(cfg.config_dir)
    policies = load_source_policies(cfg.config_dir)

    for iid, inst in instruments.items():
        fdf = build_feature_frame_v1(mkt, macro, inst, cals["MCX"], regimes, policies)
        out_dir = cfg.features_dir / "feature_set=v1" / f"instrument={iid.replace(':', '_')}"
        out_dir.mkdir(parents=True, exist_ok=True)
        fdf.to_parquet(out_dir / "features.parquet", index=False)
        typer.echo(f"Built {len(fdf)} feature rows for {iid}")


@app.command("backtest")
def backtest(
    engine: str = "lgbm_quantile_m2",
    instrument: str = "MCX:GOLD:FRONT_CONTINUOUS",
    horizon: int = 5,
    seed: int = 42,
) -> None:
    """Run expanding-window purged walk-forward + 24m holdout evaluation."""
    cfg = CIESettings()
    repo = LedgerRepository(cfg.cie_db_path)
    repo.init_db()
    store = RawAndNormalizedStore(cfg.cie_data_dir)
    mkt = pd.read_parquet(store.market_parquet)
    macro = pd.read_parquet(store.macro_parquet) if store.macro_parquet.exists() else pd.DataFrame()
    instruments = load_instruments(cfg.config_dir)
    cals = load_calendars(cfg.config_dir)
    regimes = load_policy_regimes(cfg.config_dir)
    policies = load_source_policies(cfg.config_dir)
    registry = EngineRegistry.from_configs(load_engine_configs(cfg.config_dir))

    inst = instruments[instrument]
    reg_eng = registry.get(engine)
    fdf = build_feature_frame_v1(mkt, macro, inst, cals["MCX"], regimes, policies)

    metrics, out_df, _ = run_walk_forward(fdf, reg_eng, FEATURE_COLUMNS_V1, horizon_td=horizon, seed=seed)
    mv_id, _ = fit_and_save_engine(
        fdf,
        reg_eng,
        FEATURE_COLUMNS_V1,
        inst,
        horizon,
        cfg.artefacts_dir,
        repo,
        ApprovalState.SHADOW,
        git_commit=_git_sha(),
    )
    m_dict = {
        "mae": metrics.mae,
        "rmse": metrics.rmse,
        "mase": metrics.mase,
        "pinball_loss": metrics.pinball_loss,
        "coverage_80pct": metrics.coverage_80pct,
        "mean_width": metrics.mean_width,
        "n_samples": metrics.n_samples,
    }
    repo.save_experiment_run(
        instrument_id=instrument,
        horizon_td=horizon,
        model_version_id=mv_id,
        feature_version="v1",
        git_commit=_git_sha(),
        seed=seed,
        train_start=pd.to_datetime(fdf["session_date"]).dt.date.min(),
        holdout_end=pd.to_datetime(out_df["session_date"]).dt.date.max(),
        metrics=m_dict,
        passed_gate=metrics.passed_gate,
    )
    typer.echo(json.dumps({"model_version_id": mv_id, "passed_gate": metrics.passed_gate, **m_dict}, indent=2))


@app.command("predict")
def predict(as_of: str | None = None, instruments_csv: str | None = None) -> None:
    """Run QualityGate and Champion+Shadow daily tournament inference."""
    cfg = CIESettings()
    repo = LedgerRepository(cfg.cie_db_path)
    repo.init_db()
    store = RawAndNormalizedStore(cfg.cie_data_dir)
    mkt = pd.read_parquet(store.market_parquet)
    macro = pd.read_parquet(store.macro_parquet) if store.macro_parquet.exists() else pd.DataFrame()
    instruments = load_instruments(cfg.config_dir)
    cals = load_calendars(cfg.config_dir)
    regimes = load_policy_regimes(cfg.config_dir)
    policies = load_source_policies(cfg.config_dir)
    registry = EngineRegistry.from_configs(load_engine_configs(cfg.config_dir))

    as_of_d = date.fromisoformat(as_of) if as_of else pd.to_datetime(mkt["session_date"]).dt.date.max()
    gate = QualityGate(policies, cals["MCX"], cals.get("US"))
    target_ids = [s.strip() for s in instruments_csv.split(",")] if instruments_csv else list(instruments.keys())

    for iid in target_ids:
        inst = instruments[iid]
        gres = gate.evaluate_gate(as_of_d, mkt, macro, instrument_id=iid)
        fdf = build_feature_frame_v1(mkt, macro, inst, cals["MCX"], regimes, policies)
        emitted = run_daily_tournament_inference(
            fdf, inst, cals["MCX"], registry, gres, repo, cfg.artefacts_dir, FEATURE_COLUMNS_V1, as_of_date=as_of_d
        )
        typer.echo(f"[{iid}] emitted {len(emitted)} tournament forecasts (gate={gres.status.value})")


@app.command("score")
def score() -> None:
    """Score all matured PENDING forecasts against actual MCX returns."""
    cfg = CIESettings()
    repo = LedgerRepository(cfg.cie_db_path)
    store = RawAndNormalizedStore(cfg.cie_data_dir)
    mkt = pd.read_parquet(store.market_parquet)
    instruments = load_instruments(cfg.config_dir)
    cals = load_calendars(cfg.config_dir)
    n = score_matured_forecasts(mkt, instruments, cals["MCX"], repo)
    typer.echo(f"Scored {n} matured forecasts.")


@app.command("run-daily")
def run_daily(
    instruments: str | None = typer.Option(None, "--instruments", help="Comma-separated instrument IDs"),
) -> None:
    """Execute full daily schedule: Backup -> Ingest -> Score -> Features -> Predict."""
    cfg = CIESettings()
    log_file = configure_logging(cfg.cie_root_dir / "logs")
    repo = LedgerRepository(cfg.cie_db_path)
    repo.init_db()
    bk = repo.hot_backup(cfg.backups_dir)
    log.info("daily_run_started", backup=str(bk), log_file=str(log_file))
    typer.echo(f"Hot backup created: {bk}")
    ingest()
    score()
    build_features()
    predict(instruments_csv=instruments)


@app.command("rebuild-store")
def rebuild_store() -> None:
    """Deterministically rebuild normalized & feature Parquet stores from immutable raw/ archives."""
    cfg = CIESettings()
    store = RawAndNormalizedStore(cfg.cie_data_dir)
    policies = load_source_policies(cfg.config_dir)
    for p in (store.market_parquet, store.macro_parquet):
        if p.exists():
            p.unlink()
    adapter_map = {
        "mcx_bhavcopy": (MCXBhavcopyAdapter(policies["mcx_bhavcopy"]), "market"),
        "angel_smartapi": (AngelSmartAPIAdapter(policies["angel_smartapi"]), "market"),
        "alpha_fx": (AlphaVantageFXAdapter(policies["alpha_fx"]), "macro"),
        "us_treasury": (USTreasuryYieldAdapter(policies["us_treasury"]), "macro"),
        "frb_h10": (FRBH10Adapter(policies["frb_h10"]), "macro"),
        "frb_g17": (FRBG17Adapter(policies["frb_g17"]), "macro"),
        "bls_macro": (BLSMacroAdapter(policies["bls_macro"]), "macro"),
        "cftc_cot": (CFTCCOTAdapter(policies["cftc_cot"]), "macro"),
        "comex_databento": (ComexDatabentoAdapter(policies["comex_databento"]), "macro"),
        "world_bank": (WorldBankPinkSheetAdapter(policies["world_bank"]), "macro"),
    }
    total = 0
    for sid, (adp, kind) in adapter_map.items():
        raw_files = sorted((store.raw_dir / sid).rglob("*.dat"))
        for rf in raw_files:
            rows = adp.parse_raw(rf.read_bytes())
            total += (
                store.upsert_market_observations(rows) if kind == "market" else store.upsert_macro_observations(rows)
            )
    if store.market_parquet.exists():
        build_features()
    typer.echo(f"Rebuilt normalized store ({total} rows processed from raw/).")


@model_app.command("promote")
def model_promote(
    model_version_id: str = typer.Option(..., "--model-version-id", "-m", help="ModelVersion ID to promote"),
) -> None:
    cfg = CIESettings()
    repo = LedgerRepository(cfg.cie_db_path)
    repo.promote_model(model_version_id)
    typer.echo(f"Promoted {model_version_id} to CHAMPION.")


@model_app.command("rollback")
def model_rollback(
    instrument: str = typer.Option(..., "--instrument", "-i", help="Instrument ID"),
    horizon: int = typer.Option(..., "--horizon", "-h", help="Horizon in trading days (1, 5, or 20)"),
) -> None:
    cfg = CIESettings()
    repo = LedgerRepository(cfg.cie_db_path)
    restored = repo.rollback_model(instrument, horizon)
    typer.echo(f"Rolled back {instrument} h={horizon}d to CHAMPION={restored}.")


@app.command("doctor")
def doctor() -> None:
    """Run non-destructive system diagnostics (configs, SQLite triggers, Parquet, secrets, open defects)."""
    cfg = CIESettings()
    configure_logging(cfg.cie_root_dir / "logs")
    bind_trace_context(command="doctor")
    report = run_diagnostics(cfg)
    typer.echo(json.dumps(report, indent=2))
    if report["overall_status"] == "FAIL":
        raise typer.Exit(code=1)


@defects_app.command("list")
def defects_list() -> None:
    """List open quality/ingestion defects awaiting resolution."""
    cfg = CIESettings()
    repo = LedgerRepository(cfg.cie_db_path)
    repo.init_db()
    typer.echo(json.dumps(repo.list_open_defects(), indent=2))


@defects_app.command("resolve")
def defects_resolve(issue_id: str, note: str = "resolved_by_owner") -> None:
    """Resolve an open quality defect and log an immutable AUDIT_LOG event."""
    cfg = CIESettings()
    repo = LedgerRepository(cfg.cie_db_path)
    ok = repo.resolve_defect(issue_id, note=note)
    if not ok:
        raise typer.BadParameter(f"Unknown issue_id '{issue_id}'")
    typer.echo(f"Resolved defect {issue_id}")


if __name__ == "__main__":
    app()
