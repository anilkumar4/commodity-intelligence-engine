"""FastAPI research workbench & runtime orchestration service (`v1`) for CIE."""

from __future__ import annotations

import json
import os
import time
from datetime import UTC, datetime
from typing import Any

import httpx
import numpy as np
import pandas as pd
import structlog
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from sqlalchemy import select

from cie import __version__
from cie.config import (
    CIESettings,
    load_calendars,
    load_engine_configs,
    load_instruments,
    load_policy_regimes,
    load_source_policies,
)
from cie.domain.events import build_market_context
from cie.domain.models import EngineRole, QualityStatus
from cie.domain.units import compute_physical_purity_breakdown, usd_per_oz_to_inr_per_unit
from cie.engine.metadata import get_engine_metadata
from cie.engine.registry import EngineRegistry
from cie.ingestion.quality_gate import QualityGate
from cie.ingestion.raw_store import RawAndNormalizedStore
from cie.ledger.pipeline_service import (
    fetch_ibja_physical_rates,
    get_live_daily_performance,
    get_walk_forward_daily_performance,
    ingest_uploaded_mcx_csv,
    run_backtest_for_target,
    run_evaluate_suite,
    run_full_pipeline_refresh,
    run_historical_replay_scoring,
    run_live_extraction,
    seed_demo_history,
)
from cie.ledger.repository import (
    AuditLogRow,
    DataQualityIssueRow,
    DataSourceRow,
    ExperimentRunRow,
    ForecastOutcomeRow,
    ForecastRow,
    IngestionRunRow,
    LedgerRepository,
    ModelVersionRow,
)
from cie.logging_config import bind_trace_context, clear_trace_context, configure_logging, new_trace_id
from cie.observability.diagnostics import run_diagnostics
from cie.quant.indicators import compute_technical_overlay_frame, evaluate_formula
from cie.quant.parity_engine import compute_parity_series
from cie.quant.roll_engine import build_roll_adjusted_series
from cie.quant.signal_summary import compute_research_signal
from cie.quant.strategy_backtest import STRATEGY_PRESETS, run_strategy_backtest

api_log = structlog.get_logger()


class ExtractLiveRequest(BaseModel):
    lookback_days: int = Field(default=30, ge=1, le=365)
    include_mcx: bool = True
    auto_refresh: bool = True


class DemoSeedRequest(BaseModel):
    days: int = Field(default=420, ge=90, le=1000)
    auto_refresh: bool = True


class UploadMCXCsvRequest(BaseModel):
    filename: str = "bhavcopy.csv"
    csv_text: str
    auto_refresh: bool = True


class BacktestRequest(BaseModel):
    engine: str = "lgbm_quantile_m2"
    instrument_id: str = "MCX:GOLD:FRONT_CONTINUOUS"
    horizon_td: int = 5
    seed: int = 42


class RunPipelineRequest(BaseModel):
    instrument_id: str | None = None


class ResolveDefectRequest(BaseModel):
    note: str = "resolved_from_ui"


class EvaluateSuiteRequest(BaseModel):
    instrument_id: str = "MCX:GOLD:FRONT_CONTINUOUS"
    horizon_td: int = 5
    engines: list[str] | None = None
    seed: int = 42


class PromoteModelRequest(BaseModel):
    model_version_id: str


class RollbackModelRequest(BaseModel):
    instrument_id: str = "MCX:GOLD:FRONT_CONTINUOUS"
    horizon_td: int = 5


class EvaluateIndicatorRequest(BaseModel):
    instrument_id: str = "MCX:GOLD:FRONT_CONTINUOUS"
    expr: str
    limit: int = Field(default=180, ge=20, le=2000)


class StrategyBacktestRequest(BaseModel):
    instrument_id: str = "MCX:GOLD:FRONT_CONTINUOUS"
    preset: str = "ema_cross"
    entry_expr: str | None = None
    exit_expr: str | None = None
    custom_indicator_expr: str | None = None
    cost_bps_per_leg: float = Field(default=4.0, ge=0.0, le=100.0)
    lookback_days: int = Field(default=365, ge=30, le=2000)
    initial_capital_inr: float = Field(default=100000.0, gt=0.0)


class ReplayScoringRequest(BaseModel):
    instrument_id: str = "MCX:GOLD:FRONT_CONTINUOUS"
    horizon_td: int = 5
    replay_days: int = Field(default=15, ge=5, le=60)


def create_app(settings: CIESettings | None = None) -> FastAPI:
    cfg = settings or CIESettings()
    configure_logging(cfg.cie_root_dir / "logs")
    app = FastAPI(title="Commodity Intelligence Engine API", version=__version__)

    @app.middleware("http")
    async def trace_middleware(request: Request, call_next: Any) -> Any:
        trace_id = request.headers.get("X-Trace-ID") or new_trace_id("http")
        bind_trace_context(trace_id=trace_id, path=request.url.path, method=request.method)
        t0 = time.perf_counter()
        try:
            response = await call_next(request)
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            api_log.info("http_request", status_code=response.status_code, duration_ms=elapsed_ms)
            response.headers["X-Trace-ID"] = trace_id
            return response
        except Exception as exc:
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            api_log.error(
                "http_unhandled_error",
                error_type=type(exc).__name__,
                error_detail=str(exc),
                duration_ms=elapsed_ms,
            )
            return JSONResponse(
                status_code=500,
                headers={"X-Trace-ID": trace_id},
                content={"code": "INTERNAL_ERROR", "detail": "Unexpected server error.", "trace_id": trace_id},
            )
        finally:
            clear_trace_context()

    repo = LedgerRepository(cfg.cie_db_path)
    repo.init_db()
    store = RawAndNormalizedStore(cfg.cie_data_dir)
    policies = load_source_policies(cfg.config_dir)
    instruments = load_instruments(cfg.config_dir)
    calendars = load_calendars(cfg.config_dir)
    regimes = load_policy_regimes(cfg.config_dir)
    registry = EngineRegistry.from_configs(load_engine_configs(cfg.config_dir))
    repo.sync_data_sources(policies)

    series_cache: dict[tuple[str, int, int, bool], pd.DataFrame] = {}
    spot_cache: dict[str, tuple[float, dict[str, Any]]] = {}

    def _load_continuous_series(instrument_id: str, include_indicators: bool = False) -> pd.DataFrame:
        if not store.market_parquet.exists():
            return pd.DataFrame()
        mkt_mtime = store.market_parquet.stat().st_mtime_ns
        macro_mtime = store.macro_parquet.stat().st_mtime_ns if store.macro_parquet.exists() else 0
        key = (instrument_id, mkt_mtime, macro_mtime, include_indicators)
        cached = series_cache.get(key)
        if cached is not None:
            return cached

        # Compute base parity series cleanly and cache before optional indicator overlay
        base_key = (instrument_id, mkt_mtime, macro_mtime, False)
        base_df = series_cache.get(base_key)
        if base_df is None:
            mkt = pd.read_parquet(store.market_parquet)
            macro = pd.read_parquet(store.macro_parquet) if store.macro_parquet.exists() else pd.DataFrame()
            inst = instruments[instrument_id]
            cont = build_roll_adjusted_series(mkt, inst, calendars["MCX"])
            if cont.empty:
                return pd.DataFrame()
            from cie.domain.calendar import ExchangeCalendar

            cont["as_of_utc"] = pd.to_datetime(
                [ExchangeCalendar.mcx_close_utc(d) for d in cont["session_date"]], utc=True
            )
            cx_sub = (
                macro[macro["series_id"] == f"COMEX_{inst.commodity}_USD_OZ"]
                if not macro.empty
                else pd.DataFrame()
            )
            fx_sub = macro[macro["series_id"] == "USDINR_DAILY"] if not macro.empty else pd.DataFrame()
            base_df = compute_parity_series(cont, cx_sub, fx_sub, inst, regimes)
            if len(series_cache) > 16:
                series_cache.clear()
            series_cache[base_key] = base_df

        if not include_indicators:
            return base_df
        ind_df = compute_technical_overlay_frame(base_df)
        series_cache[key] = ind_df
        return ind_df

    @app.get("/v1/health")
    def health() -> dict[str, Any]:
        return {"status": "ok", "version": __version__, "env": cfg.cie_env}

    @app.get("/v1/instruments")
    def list_instruments() -> list[dict[str, Any]]:
        return [inst.model_dump() for inst in instruments.values()]

    @app.get("/v1/engines")
    def list_engines(
        instrument_id: str | None = None,
        horizon_td: int | None = Query(default=None, ge=1, le=20),
    ) -> list[dict[str, Any]]:
        if horizon_td is not None and horizon_td not in {1, 5, 20}:
            raise HTTPException(status_code=422, detail="horizon_td must be 1, 5, or 20")
        entries = registry.all_engines()
        with repo.get_session() as sess:
            mv_rows = sess.scalars(select(ModelVersionRow).order_by(ModelVersionRow.train_cutoff_date.desc())).all()
            exp_rows = sess.scalars(select(ExperimentRunRow).order_by(ExperimentRunRow.holdout_end.desc())).all()

        mv_by_engine: dict[str, list[dict[str, Any]]] = {}
        mv_to_engine: dict[str, str] = {}
        for mv in mv_rows:
            mv_to_engine[mv.model_version_id] = mv.engine_plugin_id
            if instrument_id and mv.instrument_id != instrument_id:
                continue
            if horizon_td is not None and mv.horizon_td != horizon_td:
                continue
            mv_by_engine.setdefault(mv.engine_plugin_id, []).append(
                {
                    "model_version_id": mv.model_version_id,
                    "instrument_id": mv.instrument_id,
                    "horizon_td": mv.horizon_td,
                    "train_cutoff_date": mv.train_cutoff_date.isoformat(),
                    "approval_state": mv.approval_state,
                    "feature_version": mv.feature_version,
                    "git_commit": mv.git_commit,
                }
            )

        latest_exp_by_engine: dict[str, dict[str, Any]] = {}
        for ex in exp_rows:
            eid = mv_to_engine.get(ex.model_version_id)
            if not eid:
                continue
            if instrument_id and ex.instrument_id != instrument_id:
                continue
            if horizon_td is not None and ex.horizon_td != horizon_td:
                continue
            if eid not in latest_exp_by_engine:
                latest_exp_by_engine[eid] = {
                    "exp_id": ex.exp_id,
                    "model_version_id": ex.model_version_id,
                    "instrument_id": ex.instrument_id,
                    "horizon_td": ex.horizon_td,
                    "train_start": ex.train_start.isoformat(),
                    "holdout_end": ex.holdout_end.isoformat(),
                    "passed_gate": ex.passed_gate,
                    **json.loads(ex.metrics_json or "{}"),
                }

        out = []
        for e in entries:
            if instrument_id and instrument_id not in e.instruments:
                continue
            if horizon_td is not None and horizon_td not in e.horizons:
                continue
            meta = get_engine_metadata(e.engine_plugin_id)
            out.append(
                {
                    "engine_plugin_id": e.engine_plugin_id,
                    "version": e.engine.version,
                    "role": e.role.value,
                    "instruments": sorted(e.instruments),
                    "horizons": sorted(e.horizons),
                    "supports_quantiles": e.engine.capabilities.supports_quantiles,
                    "supports_explanations": e.engine.capabilities.supports_explanations,
                    "required_feature_version": e.engine.capabilities.required_feature_version,
                    "params": e.params,
                    **meta,
                    "registered_versions": mv_by_engine.get(e.engine_plugin_id, []),
                    "latest_experiment": latest_exp_by_engine.get(e.engine_plugin_id),
                }
            )
        return out

    @app.get("/v1/market-data/{instrument_id}")
    def get_market_data(
        instrument_id: str,
        limit: int = Query(default=120, ge=1, le=2000),
        include_indicators: bool = True,
    ) -> dict[str, Any]:
        if instrument_id not in instruments:
            raise HTTPException(status_code=404, detail=f"Unknown instrument '{instrument_id}'")
        inst = instruments[instrument_id]
        cont = _load_continuous_series(instrument_id, include_indicators=include_indicators)
        if cont.empty:
            return {"instrument_id": instrument_id, "series": []}
        cont = cont.tail(limit)

        rows = []
        for _, r in cont.iterrows():
            item: dict[str, Any] = {
                "session_date": r["session_date"].isoformat(),
                "contract_id": str(r["contract_id"]),
                "open": float(r["open"]),
                "high": float(r["high"]),
                "low": float(r["low"]),
                "close": float(r["close"]),
                "settlement": float(r["settlement"]),
                "volume": int(r["volume"]),
                "open_interest": int(r["open_interest"]),
                "continuous_adj_price": float(r["continuous_adj_price"]),
                "calculated_parity_inr": float(r["calculated_parity_inr"])
                if pd.notna(r["calculated_parity_inr"])
                else None,
                "est_retail_incl_gst_inr": float(r["est_retail_incl_gst_inr"])
                if "est_retail_incl_gst_inr" in r and pd.notna(r["est_retail_incl_gst_inr"])
                else None,
                "domestic_basis_pct": float(r["domestic_basis_pct"]) if pd.notna(r["domestic_basis_pct"]) else None,
                "series_type": "OBSERVED_MCX_WITH_CALCULATED_PARITY",
            }
            if include_indicators:
                for col in (
                    "ema_9",
                    "ema_21",
                    "sma_50",
                    "bb_upper",
                    "bb_lower",
                    "supertrend",
                    "supertrend_dir",
                    "rsi_14",
                    "macd_line",
                    "macd_signal",
                    "macd_hist",
                    "atr_14",
                ):
                    item[col] = round(float(r[col]), 4) if col in r and pd.notna(r[col]) else None
            rows.append(item)
        return {"instrument_id": instrument_id, "quote_unit": inst.quote_unit, "series": rows}

    @app.get("/v1/market-context/{instrument_id}")
    def get_market_context(instrument_id: str) -> dict[str, Any]:
        if instrument_id not in instruments:
            raise HTTPException(status_code=404, detail=f"Unknown instrument '{instrument_id}'")
        inst = instruments[instrument_id]
        as_of_d = datetime.now(UTC).date()
        expiry_d = None
        active_cid = None
        cont = _load_continuous_series(instrument_id, include_indicators=False)
        if not cont.empty:
            latest_r = cont.iloc[-1]
            as_of_d = pd.to_datetime(latest_r["session_date"]).date()
            expiry_d = pd.to_datetime(latest_r["expiry_date"]).date()
            active_cid = str(latest_r["contract_id"])
        opt_pcr: float | None = None
        if store.macro_parquet.exists():
            macro = pd.read_parquet(store.macro_parquet)
            pcr_sub = macro[macro["series_id"] == f"MCX_OPT_PCR_OI_{inst.commodity}"]
            if not pcr_sub.empty:
                opt_pcr = float(pcr_sub.sort_values("observation_date").iloc[-1]["value"])
        return build_market_context(
            as_of_date=as_of_d,
            commodity=inst.commodity,
            expiry_date=expiry_d,
            regimes=regimes,
            mcx_calendar=calendars["MCX"],
            active_contract=active_cid,
            opt_pcr_oi=opt_pcr,
            tender_days=inst.tender_days,
        )

    @app.get("/v1/physical-rates/{instrument_id}")
    def get_physical_rates(instrument_id: str) -> dict[str, Any]:
        if instrument_id not in instruments:
            raise HTTPException(status_code=404, detail=f"Unknown instrument '{instrument_id}'")
        inst = instruments[instrument_id]
        from cie.quant.parity_engine import resolve_policy_regime

        igst_pct = resolve_policy_regime(datetime.now(UTC).date(), inst.commodity, regimes).igst_pct

        live_ibja: dict[str, Any] | None = None
        if store.ibja_parquet.exists():
            ibja_df = pd.read_parquet(store.ibja_parquet).sort_values("session_date")
            if not ibja_df.empty:
                last_r = ibja_df.iloc[-1]
                s_dt = last_r["session_date"]
                dt_s = s_dt.isoformat() if hasattr(s_dt, "isoformat") else str(s_dt)
                if inst.commodity == "GOLD" and pd.notna(last_r.get("gold_999_10g")):
                    base_999 = float(last_r["gold_999_10g"])
                    breakdown = compute_physical_purity_breakdown(
                        "GOLD", base_999, base_purity_ppt=999.0, igst_pct=igst_pct
                    )
                    # Override 916 with exact IBJA published 916 rate if present
                    if pd.notna(last_r.get("gold_916_10g")):
                        exact_916 = float(last_r["gold_916_10g"])
                        for item in breakdown:
                            if item["fineness_ppt"] == 916:
                                item["ex_gst_per_10g"] = round(exact_916, 2)
                                item["incl_gst_per_10g"] = round(exact_916 * (1.0 + igst_pct), 2)
                                item["ex_gst_per_1g"] = round(exact_916 / 10.0, 2)
                                item["incl_gst_per_1g"] = round(exact_916 * (1.0 + igst_pct) / 10.0, 2)
                    live_ibja = {
                        "session_date": dt_s,
                        "source": "IBJA Official India Physical Benchmark (ibjarates.com)",
                        "breakdown": breakdown,
                    }
                elif inst.commodity == "SILVER" and pd.notna(last_r.get("silver_999_1kg")):
                    base_sil = float(last_r["silver_999_1kg"])
                    live_ibja = {
                        "session_date": dt_s,
                        "source": "IBJA Official India Physical Benchmark (ibjarates.com)",
                        "breakdown": compute_physical_purity_breakdown(
                            "SILVER", base_sil, base_purity_ppt=999.0, igst_pct=igst_pct
                        ),
                    }

        mcx_derived: dict[str, Any] | None = None
        cont = _load_continuous_series(instrument_id, include_indicators=False)
        if not cont.empty:
            lr = cont.iloc[-1]
            base_px = float(lr["settlement"])
            base_ppt = 995.0 if inst.commodity == "GOLD" else 999.0
            mcx_derived = {
                "session_date": lr["session_date"].isoformat(),
                "mcx_settlement_ex_gst": round(base_px, 2),
                "breakdown": compute_physical_purity_breakdown(
                    inst.commodity, base_px, base_purity_ppt=base_ppt, igst_pct=igst_pct
                ),
            }

        global_spot_parity: dict[str, Any] | None = None
        if not os.environ.get("PYTEST_CURRENT_TEST"):
            now_ts = time.monotonic()
            cached_spot = spot_cache.get(inst.commodity)
            if cached_spot and (now_ts - cached_spot[0]) < 60.0:
                global_spot_parity = cached_spot[1]
            else:
                usdinr_val: float | None = None
                if store.macro_parquet.exists():
                    macro_df = pd.read_parquet(store.macro_parquet)
                    fx_sub = macro_df[macro_df["series_id"] == "USDINR_DAILY"].sort_values("observation_date")
                    if not fx_sub.empty:
                        usdinr_val = float(fx_sub.iloc[-1]["value"])
                if usdinr_val and usdinr_val > 0:
                    sym = "XAU" if inst.commodity == "GOLD" else "XAG"
                    try:
                        with httpx.Client(timeout=2.5, follow_redirects=True) as http_client:
                            sresp = http_client.get(f"https://api.gold-api.com/price/{sym}")
                            if sresp.status_code == 200:
                                sdata = sresp.json()
                                spot_usd = float(sdata.get("price") or 0.0)
                                if spot_usd > 0:
                                    reg_now = resolve_policy_regime(datetime.now(UTC).date(), inst.commodity, regimes)
                                    landed_ex_gst = usd_per_oz_to_inr_per_unit(
                                        spot_usd,
                                        usdinr_val,
                                        inst.unit_grams,
                                        reg_now.bcd_pct,
                                        reg_now.aidc_pct,
                                        igst_pct=0.0,
                                    )
                                    landed_incl_gst = landed_ex_gst * (1.0 + reg_now.igst_pct)
                                    spot_entry: dict[str, Any] = {
                                        "symbol": sym,
                                        "spot_usd_oz": round(spot_usd, 2),
                                        "usdinr": round(usdinr_val, 2),
                                        "customs_duty_pct": round((reg_now.bcd_pct + reg_now.aidc_pct) * 100.0, 2),
                                        "landed_ex_gst_inr": round(landed_ex_gst, 2),
                                        "landed_incl_gst_inr": round(landed_incl_gst, 2),
                                        "updated_at": str(sdata.get("updatedAt") or ""),
                                        "source": "Live Global Spot (gold-api.com) × Frankfurter USD/INR + CBIC Duty",
                                        "breakdown": compute_physical_purity_breakdown(
                                            inst.commodity,
                                            landed_ex_gst,
                                            base_purity_ppt=999.0,
                                            igst_pct=reg_now.igst_pct,
                                        ),
                                    }
                                    spot_cache[inst.commodity] = (now_ts, spot_entry)
                                    global_spot_parity = spot_entry
                    except (httpx.HTTPError, ValueError, TypeError):
                        pass

        return {
            "instrument_id": instrument_id,
            "commodity": inst.commodity,
            "igst_pct": round(igst_pct * 100.0, 2),
            "live_ibja": live_ibja,
            "global_spot_parity": global_spot_parity,
            "mcx_derived": mcx_derived,
            "note": (
                "Physical bullion rates without jewelry making charges. "
                "Ex-GST = wholesale bullion; Incl. 3% GST = retail billing metal cost."
            ),
        }

    @app.get("/v1/forecasts/latest")
    def get_latest_forecast(
        instrument_id: str,
        horizon_td: int = 5,
        role: EngineRole = EngineRole.CHAMPION,
    ) -> Any:
        if instrument_id not in instruments:
            raise HTTPException(status_code=404, detail=f"Unknown instrument '{instrument_id}'")
        if horizon_td not in {1, 5, 20}:
            raise HTTPException(status_code=422, detail="horizon_td must be 1, 5, or 20")

        rec = repo.get_latest_forecast(instrument_id, horizon_td, role=role)
        # Check if latest audit event is an unresolved FORECAST_BLOCKED after latest forecast
        with repo.get_session() as sess:
            last_block = sess.scalars(
                select(AuditLogRow)
                .where(AuditLogRow.entity_id == instrument_id, AuditLogRow.action == "FORECAST_BLOCKED")
                .order_by(AuditLogRow.occurred_at_utc.desc())
            ).first()
            if last_block is not None and (rec is None or last_block.occurred_at_utc > rec.created_at_utc):
                payload = json.loads(last_block.payload_json or "{}")
                return JSONResponse(
                    status_code=503,
                    content={
                        "code": "FORECAST_BLOCKED",
                        "reason": payload.get("reason_code", "MCX_PRIMARY_STALE"),
                        "detail": payload.get("detail", ""),
                        "last_valid_forecast_id": rec.forecast_id if rec else None,
                    },
                )

        if rec is None:
            raise HTTPException(status_code=404, detail="No forecast generated yet for this target.")
        inst = instruments[instrument_id]
        # Lookup best available walk-forward MASE for historical edge gating
        mase_val: float | None = None
        with repo.get_session() as sess:
            exp_row = sess.scalars(
                select(ExperimentRunRow)
                .where(
                    ExperimentRunRow.instrument_id == instrument_id,
                    ExperimentRunRow.horizon_td == horizon_td,
                )
                .order_by(ExperimentRunRow.holdout_end.desc())
            ).first()
            if exp_row is not None:
                m_metrics = json.loads(exp_row.metrics_json or "{}")
                if "mase" in m_metrics:
                    mase_val = float(m_metrics["mase"])

        drivers_dicts = [d.model_dump() for d in rec.top_drivers]
        snap_inputs = rec.metadata.get("snapshot_inputs", {})
        research_signal = compute_research_signal(
            ref_price=rec.ref_price,
            pred_p10_ret=rec.pred_log_ret_p10,
            pred_p50_ret=rec.pred_log_ret_p50,
            pred_p90_ret=rec.pred_log_ret_p90,
            pred_p10_price=rec.pred_price_p10,
            pred_p50_price=rec.pred_price_p50,
            pred_p90_price=rec.pred_price_p90,
            dir_prob_up=float(rec.dir_prob_up) if rec.dir_prob_up is not None else 0.5,
            quote_unit=inst.quote_unit,
            data_quality_flag=rec.data_quality_flag.value,
            snapshot_inputs=snap_inputs,
            top_drivers=drivers_dicts,
            mase=mase_val,
            basis_z20=snap_inputs.get("basis_z20"),
        )
        return {
            "forecast_id": rec.forecast_id,
            "as_of_utc": rec.as_of_utc.isoformat(),
            "instrument": {
                "id": inst.instrument_id,
                "venue": inst.venue,
                "unit": inst.quote_unit,
                "active_contract": rec.metadata.get("active_contract"),
            },
            "horizon_td": rec.horizon_td,
            "target_date": rec.target_date.isoformat(),
            "ref_price": rec.ref_price,
            "prediction": {
                "p10_ret": rec.pred_log_ret_p10,
                "p50_ret": rec.pred_log_ret_p50,
                "p90_ret": rec.pred_log_ret_p90,
                "p10_price": rec.pred_price_p10,
                "p50_price": rec.pred_price_p50,
                "p90_price": rec.pred_price_p90,
                "dir_prob_up": rec.dir_prob_up,
                "nominal_coverage": 0.80,
            },
            "model_version_id": rec.model_version_id,
            "engine_role": rec.engine_role.value,
            "data_quality_flag": rec.data_quality_flag.value,
            "status": rec.status.value,
            "explanation": {
                "disclaimer": "Statistical attribution (correlation, not causation)",
                "top_drivers": drivers_dicts,
            },
            "research_signal": research_signal,
            "metadata": rec.metadata,
        }

    @app.get("/v1/forecasts/{forecast_id}")
    def get_forecast_detail(forecast_id: str) -> dict[str, Any]:
        with repo.get_session() as sess:
            row = sess.get(ForecastRow, forecast_id)
            if row is None:
                raise HTTPException(status_code=404, detail=f"Forecast '{forecast_id}' not found")
            rec = repo.row_to_forecast(row)
            outcome = sess.get(ForecastOutcomeRow, forecast_id)
            mv = sess.get(ModelVersionRow, row.model_version_id)
            prior = sess.scalars(
                select(ForecastRow)
                .where(
                    ForecastRow.instrument_id == row.instrument_id,
                    ForecastRow.horizon_td == row.horizon_td,
                    ForecastRow.engine_role == row.engine_role,
                    ForecastRow.as_of_utc < row.as_of_utc,
                )
                .order_by(ForecastRow.as_of_utc.desc())
            ).first()
            prior_rec = repo.row_to_forecast(prior) if prior else None
            curr_snap = rec.metadata.get("snapshot_inputs", {})
            prior_snap = prior_rec.metadata.get("snapshot_inputs", {}) if prior_rec else {}
            snapshot_diff = [
                {
                    "input": k,
                    "prior": prior_snap.get(k),
                    "current": curr_snap.get(k),
                    "delta": (curr_snap[k] - prior_snap[k]) if (k in prior_snap and k in curr_snap) else None,
                }
                for k in curr_snap
            ]
            return {
                "forecast": rec.model_dump(mode="json"),
                "model_version": {
                    "engine_plugin_id": mv.engine_plugin_id if mv else None,
                    "feature_version": mv.feature_version if mv else None,
                    "git_commit": mv.git_commit if mv else None,
                    "approval_state": mv.approval_state if mv else None,
                },
                "prior_forecast_id": prior.forecast_id if prior else None,
                "prior_p50_ret": prior.pred_log_ret_p50 if prior else None,
                "snapshot_diff": snapshot_diff,
                "outcome": {
                    "scored_at_utc": outcome.scored_at_utc.isoformat(),
                    "actual_price": outcome.actual_price,
                    "actual_log_ret": outcome.actual_log_ret,
                    "abs_err": outcome.abs_err,
                    "sq_err": outcome.sq_err,
                    "pinball_loss_mean": outcome.pinball_loss_mean,
                    "covered_80pct": outcome.covered_80pct,
                }
                if outcome
                else None,
            }

    @app.get("/v1/scorecard")
    def get_scorecard(
        instrument_id: str,
        horizon_td: int = 5,
        mode: str = "live",
    ) -> dict[str, Any]:
        if instrument_id not in instruments:
            raise HTTPException(status_code=404, detail=f"Unknown instrument '{instrument_id}'")
        if horizon_td not in {1, 5, 20}:
            raise HTTPException(status_code=422, detail="horizon_td must be 1, 5, or 20")

        with repo.get_session() as sess:
            if mode == "walk_forward":
                exps = sess.scalars(
                    select(ExperimentRunRow).where(
                        ExperimentRunRow.instrument_id == instrument_id,
                        ExperimentRunRow.horizon_td == horizon_td,
                    )
                ).all()
                return {
                    "mode": "walk_forward",
                    "instrument_id": instrument_id,
                    "horizon_td": horizon_td,
                    "rows": [
                        {
                            "exp_id": e.exp_id,
                            "model_version_id": e.model_version_id,
                            "seed": e.seed,
                            "passed_gate": e.passed_gate,
                            **json.loads(e.metrics_json),
                        }
                        for e in exps
                    ],
                }

            stmt = (
                select(ForecastRow, ForecastOutcomeRow)
                .join(ForecastOutcomeRow, ForecastRow.forecast_id == ForecastOutcomeRow.forecast_id)
                .where(ForecastRow.instrument_id == instrument_id, ForecastRow.horizon_td == horizon_td)
                .order_by(ForecastRow.as_of_utc.asc())
            )
            joined = sess.execute(stmt).all()
            grouped: dict[tuple[str, str], list[tuple[ForecastRow, ForecastOutcomeRow]]] = {}
            for fc, out in joined:
                grouped.setdefault((fc.model_version_id, fc.engine_role), []).append((fc, out))

            summary = []
            for (mv_id, role), items in grouped.items():
                abs_errs = np.array([o.abs_err for _, o in items], dtype=float)
                sq_errs = np.array([o.sq_err for _, o in items], dtype=float)
                rw_errs = np.array([abs(o.actual_log_ret) for _, o in items], dtype=float)
                pinballs = np.array([o.pinball_loss_mean for _, o in items], dtype=float)
                covs = np.array([1.0 if o.covered_80pct else 0.0 for _, o in items], dtype=float)
                widths = np.array([f.pred_log_ret_p90 - f.pred_log_ret_p10 for f, _ in items], dtype=float)
                mae = float(abs_errs.mean())
                rw_mae = float(rw_errs.mean()) if rw_errs.mean() > 1e-12 else 1.0
                dir_hits = np.array(
                    [(o.actual_log_ret >= 0.0) == (f.pred_log_ret_p50 >= 0.0) for f, o in items],
                    dtype=float,
                )
                beat_rw = np.array([o.abs_err < abs(o.actual_log_ret) for _, o in items], dtype=float)
                summary.append(
                    {
                        "model_version_id": mv_id,
                        "engine_role": role,
                        "n_samples": len(items),
                        "mae": mae,
                        "rmse": float(np.sqrt(sq_errs.mean())),
                        "mase": mae / rw_mae,
                        "pinball_loss": float(pinballs.mean()),
                        "coverage_80pct": float(covs.mean()),
                        "mean_width": float(widths.mean()),
                        "directional_accuracy_pct": float(dir_hits.mean() * 100.0),
                        "beat_random_walk_pct": float(beat_rw.mean() * 100.0),
                    }
                )
            ledger_rows = [
                {
                    "forecast_id": f.forecast_id,
                    "as_of_utc": f.as_of_utc.isoformat(),
                    "target_date": f.target_date.isoformat(),
                    "model_version_id": f.model_version_id,
                    "engine_role": f.engine_role,
                    "ref_price": f.ref_price,
                    "pred_p50_ret": f.pred_log_ret_p50,
                    "pred_p10_ret": f.pred_log_ret_p10,
                    "pred_p90_ret": f.pred_log_ret_p90,
                    "actual_log_ret": o.actual_log_ret,
                    "actual_price": o.actual_price,
                    "covered_80pct": o.covered_80pct,
                    "direction_hit": (o.actual_log_ret >= 0.0) == (f.pred_log_ret_p50 >= 0.0),
                }
                for f, o in joined
            ]
            return {
                "mode": "live",
                "instrument_id": instrument_id,
                "horizon_td": horizon_td,
                "summary": summary,
                "ledger": ledger_rows,
            }

    @app.get("/v1/data-health")
    def get_data_health() -> dict[str, Any]:
        with repo.get_session() as sess:
            srcs = sess.scalars(select(DataSourceRow)).all()
            runs = sess.scalars(select(IngestionRunRow).order_by(IngestionRunRow.started_at_utc.desc())).all()
            issues = sess.scalars(select(DataQualityIssueRow).order_by(DataQualityIssueRow.session_date.desc())).all()

            latest_run_by_src: dict[str, IngestionRunRow] = {}
            for r in runs:
                latest_run_by_src.setdefault(r.source_id, r)

            source_rows = []
            for s in srcs:
                lr = latest_run_by_src.get(s.source_id)
                source_rows.append(
                    {
                        "source_id": s.source_id,
                        "provider_name": s.provider_name,
                        "allow_ml_training": s.allow_ml_training,
                        "allow_commercial_display": s.allow_commercial_display,
                        "expected_cadence": s.expected_cadence,
                        "last_run_status": lr.status if lr else "NEVER_RUN",
                        "last_run_utc": lr.finished_at_utc.isoformat() if (lr and lr.finished_at_utc) else None,
                        "rows_upserted": lr.rows_upserted if lr else 0,
                        "error_detail": lr.error_detail if lr else "",
                    }
                )

            gate_status = QualityStatus.OK.value
            if store.market_parquet.exists():
                mkt = pd.read_parquet(store.market_parquet)
                macro = pd.read_parquet(store.macro_parquet) if store.macro_parquet.exists() else pd.DataFrame()
                if not mkt.empty:
                    latest_d = pd.to_datetime(mkt["session_date"]).dt.date.max()
                    gate = QualityGate(policies, calendars["MCX"], calendars.get("US")).evaluate_gate(
                        latest_d, mkt, macro
                    )
                    gate_status = gate.status.value

            return {
                "overall_gate": gate_status,
                "sources": source_rows,
                "recent_issues": [
                    {
                        "source_id": i.source_id,
                        "rule_code": i.rule_code,
                        "severity": i.severity,
                        "detail": i.detail,
                        "session_date": i.session_date.isoformat() if i.session_date else None,
                    }
                    for i in issues[:50]
                ],
            }

    @app.get("/v1/diagnostics")
    def get_diagnostics() -> dict[str, Any]:
        return run_diagnostics(cfg)

    @app.get("/v1/defects")
    def get_open_defects() -> dict[str, Any]:
        open_items = repo.list_open_defects()
        return {"open_count": len(open_items), "defects": open_items}

    @app.get("/v1/data-origin")
    def get_data_origin() -> dict[str, Any]:
        mkt_rows = 0
        macro_rows = 0
        latest_mcx_date: str | None = None
        if store.market_parquet.exists():
            mkt_df = pd.read_parquet(store.market_parquet)
            mkt_rows = len(mkt_df)
            if not mkt_df.empty:
                latest_mcx_date = pd.to_datetime(mkt_df["session_date"]).dt.date.max().isoformat()
        if store.macro_parquet.exists():
            macro_rows = len(pd.read_parquet(store.macro_parquet))

        with repo.get_session() as sess:
            runs = sess.scalars(select(IngestionRunRow).order_by(IngestionRunRow.started_at_utc.desc())).all()
            has_demo = any((r.raw_path == "demo-seed" and r.status == "SUCCESS") for r in runs)
            has_live = any((r.raw_path and r.raw_path != "demo-seed" and r.status == "SUCCESS") for r in runs)
        if mkt_rows == 0:
            mode = "EMPTY"
        elif has_live and not has_demo:
            mode = "LIVE_ONLY"
        elif has_live and has_demo:
            mode = "HYBRID_DEMO_PLUS_LIVE"
        else:
            mode = "SYNTHETIC_DEMO"
        return {
            "mode": mode,
            "market_rows": mkt_rows,
            "macro_rows": macro_rows,
            "latest_mcx_date": latest_mcx_date,
        }

    @app.post("/v1/actions/extract-live")
    def action_extract_live(req: ExtractLiveRequest) -> dict[str, Any]:
        ingest_summary = run_live_extraction(cfg, lookback_days=req.lookback_days, include_mcx=req.include_mcx)
        refresh_summary: dict[str, Any] | None = None
        if req.auto_refresh and store.market_parquet.exists():
            try:
                refresh_summary = run_full_pipeline_refresh(cfg, with_backup=False)
            except Exception as exc:
                refresh_summary = {"error": str(exc)}
        return {"ingest": ingest_summary, "refresh": refresh_summary}

    @app.post("/v1/actions/demo-seed")
    def action_demo_seed(req: DemoSeedRequest) -> dict[str, Any]:
        seed_res = seed_demo_history(cfg, days=req.days)
        refresh_res = run_full_pipeline_refresh(cfg, with_backup=False) if req.auto_refresh else None
        return {"seed": seed_res, "refresh": refresh_res}

    @app.post("/v1/actions/upload-mcx-csv")
    def action_upload_mcx_csv(req: UploadMCXCsvRequest) -> dict[str, Any]:
        try:
            up_res = ingest_uploaded_mcx_csv(cfg, req.csv_text.encode("utf-8"), filename=req.filename)
        except Exception as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        refresh_res = run_full_pipeline_refresh(cfg, with_backup=False) if req.auto_refresh else None
        return {"upload": up_res, "refresh": refresh_res}

    @app.post("/v1/actions/backtest")
    def action_backtest(req: BacktestRequest) -> dict[str, Any]:
        if req.instrument_id not in instruments:
            raise HTTPException(status_code=404, detail=f"Unknown instrument '{req.instrument_id}'")
        if req.horizon_td not in {1, 5, 20}:
            raise HTTPException(status_code=422, detail="horizon_td must be 1, 5, or 20")
        try:
            return run_backtest_for_target(
                cfg,
                engine=req.engine,
                instrument_id=req.instrument_id,
                horizon_td=req.horizon_td,
                seed=req.seed,
            )
        except Exception as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/v1/actions/run-pipeline")
    def action_run_pipeline(req: RunPipelineRequest) -> dict[str, Any]:
        try:
            filt = [req.instrument_id] if req.instrument_id else None
            return run_full_pipeline_refresh(cfg, instruments_filter=filt, with_backup=True)
        except Exception as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/v1/actions/defects/{issue_id}/resolve")
    def action_resolve_defect(issue_id: str, req: ResolveDefectRequest) -> dict[str, Any]:
        ok = repo.resolve_defect(issue_id, note=req.note)
        if not ok:
            raise HTTPException(status_code=404, detail=f"Defect '{issue_id}' not found")
        return {"issue_id": issue_id, "resolved": True}

    @app.get("/v1/models/daily-performance")
    def get_model_daily_performance(
        instrument_id: str,
        horizon_td: int = 5,
        engine_plugin_id: str | None = None,
        source: str = "walk_forward",
    ) -> dict[str, Any]:
        if instrument_id not in instruments:
            raise HTTPException(status_code=404, detail=f"Unknown instrument '{instrument_id}'")
        if horizon_td not in {1, 5, 20}:
            raise HTTPException(status_code=422, detail="horizon_td must be 1, 5, or 20")
        if source == "live":
            return get_live_daily_performance(repo, instrument_id, horizon_td, engine_plugin_id)
        res = get_walk_forward_daily_performance(cfg, repo, instrument_id, horizon_td, engine_plugin_id)
        if res is None:
            return {
                "source": "walk_forward",
                "instrument_id": instrument_id,
                "horizon_td": horizon_td,
                "engine_plugin_id": engine_plugin_id,
                "summary": None,
                "daily": [],
            }
        return res

    @app.post("/v1/actions/evaluate-suite")
    def action_evaluate_suite(req: EvaluateSuiteRequest) -> dict[str, Any]:
        if req.instrument_id not in instruments:
            raise HTTPException(status_code=404, detail=f"Unknown instrument '{req.instrument_id}'")
        if req.horizon_td not in {1, 5, 20}:
            raise HTTPException(status_code=422, detail="horizon_td must be 1, 5, or 20")
        try:
            return run_evaluate_suite(
                cfg,
                instrument_id=req.instrument_id,
                horizon_td=req.horizon_td,
                engines=req.engines,
                seed=req.seed,
            )
        except Exception as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/v1/actions/promote-model")
    def action_promote_model(req: PromoteModelRequest) -> dict[str, Any]:
        try:
            repo.promote_model(req.model_version_id, actor="ui_owner")
            return {"model_version_id": req.model_version_id, "approval_state": "CHAMPION"}
        except Exception as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/v1/actions/rollback-model")
    def action_rollback_model(req: RollbackModelRequest) -> dict[str, Any]:
        try:
            restored = repo.rollback_model(req.instrument_id, req.horizon_td, actor="ui_owner")
            return {"restored_model_version_id": restored}
        except Exception as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/v1/strategy-presets")
    def list_strategy_presets() -> dict[str, Any]:
        return STRATEGY_PRESETS

    @app.post("/v1/actions/evaluate-indicator")
    def action_evaluate_indicator(req: EvaluateIndicatorRequest) -> dict[str, Any]:
        if req.instrument_id not in instruments:
            raise HTTPException(status_code=404, detail=f"Unknown instrument '{req.instrument_id}'")
        cont = _load_continuous_series(req.instrument_id, include_indicators=False)
        if cont.empty:
            if not store.market_parquet.exists():
                raise HTTPException(status_code=404, detail="No market data loaded yet.")
            return {"dates": [], "values": []}
        cont = cont.tail(req.limit)
        try:
            vals = evaluate_formula(req.expr, cont)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return {
            "expr": req.expr,
            "dates": cont["session_date"].astype(str).tolist(),
            "values": [round(float(v), 4) if pd.notna(v) else None for v in vals.tolist()],
        }

    @app.post("/v1/actions/strategy-backtest")
    def action_strategy_backtest(req: StrategyBacktestRequest) -> dict[str, Any]:
        if req.instrument_id not in instruments:
            raise HTTPException(status_code=404, detail=f"Unknown instrument '{req.instrument_id}'")
        cont = _load_continuous_series(req.instrument_id, include_indicators=False)
        if cont.empty:
            raise HTTPException(status_code=404, detail="No market data loaded yet.")
        cont = cont.tail(req.lookback_days)
        try:
            res = run_strategy_backtest(
                cont,
                preset=req.preset,
                entry_expr=req.entry_expr,
                exit_expr=req.exit_expr,
                custom_indicator_expr=req.custom_indicator_expr,
                cost_bps_per_leg=req.cost_bps_per_leg,
                initial_capital_inr=req.initial_capital_inr,
            )
            return {
                **res,
                "ohlc": [
                    {
                        "date": str(r["session_date"]),
                        "open": float(r["open"]),
                        "high": float(r["high"]),
                        "low": float(r["low"]),
                        "close": float(r["close"]),
                        "settlement": float(r["settlement"]),
                    }
                    for _, r in cont.iterrows()
                ],
            }
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/v1/actions/replay-scoring")
    def action_replay_scoring(req: ReplayScoringRequest) -> dict[str, Any]:
        if req.instrument_id not in instruments:
            raise HTTPException(status_code=404, detail=f"Unknown instrument '{req.instrument_id}'")
        if req.horizon_td not in {1, 5, 20}:
            raise HTTPException(status_code=422, detail="horizon_td must be 1, 5, or 20")
        try:
            return run_historical_replay_scoring(
                cfg,
                instrument_id=req.instrument_id,
                horizon_td=req.horizon_td,
                replay_days=req.replay_days,
            )
        except Exception as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/v1/actions/fetch-ibja")
    def action_fetch_ibja() -> dict[str, Any]:
        return fetch_ibja_physical_rates(cfg)

    return app


app = create_app()
