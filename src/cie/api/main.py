"""FastAPI read-only research service (`v1`) for CIE."""

from __future__ import annotations

import json
import time
from typing import Any

import numpy as np
import pandas as pd
import structlog
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import JSONResponse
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
from cie.domain.models import EngineRole, QualityStatus
from cie.engine.registry import EngineRegistry
from cie.ingestion.quality_gate import QualityGate
from cie.ingestion.raw_store import RawAndNormalizedStore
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
from cie.quant.parity_engine import compute_parity_series
from cie.quant.roll_engine import build_roll_adjusted_series

api_log = structlog.get_logger()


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
        out = []
        for e in entries:
            if instrument_id and instrument_id not in e.instruments:
                continue
            if horizon_td is not None and horizon_td not in e.horizons:
                continue
            out.append(
                {
                    "engine_plugin_id": e.engine_plugin_id,
                    "version": e.engine.version,
                    "role": e.role.value,
                    "instruments": sorted(e.instruments),
                    "horizons": sorted(e.horizons),
                    "supports_quantiles": e.engine.capabilities.supports_quantiles,
                    "supports_explanations": e.engine.capabilities.supports_explanations,
                }
            )
        return out

    @app.get("/v1/market-data/{instrument_id}")
    def get_market_data(
        instrument_id: str,
        limit: int = Query(default=120, ge=1, le=2000),
    ) -> dict[str, Any]:
        if instrument_id not in instruments:
            raise HTTPException(status_code=404, detail=f"Unknown instrument '{instrument_id}'")
        if not store.market_parquet.exists():
            return {"instrument_id": instrument_id, "series": []}
        mkt = pd.read_parquet(store.market_parquet)
        macro = pd.read_parquet(store.macro_parquet) if store.macro_parquet.exists() else pd.DataFrame()
        inst = instruments[instrument_id]
        cont = build_roll_adjusted_series(mkt, inst, calendars["MCX"])
        if cont.empty:
            return {"instrument_id": instrument_id, "series": []}

        from cie.domain.calendar import ExchangeCalendar

        cont["as_of_utc"] = pd.to_datetime([ExchangeCalendar.mcx_close_utc(d) for d in cont["session_date"]], utc=True)
        cx_sub = macro[macro["series_id"] == f"COMEX_{inst.commodity}_USD_OZ"] if not macro.empty else pd.DataFrame()
        fx_sub = macro[macro["series_id"] == "USDINR_DAILY"] if not macro.empty else pd.DataFrame()
        cont = compute_parity_series(cont, cx_sub, fx_sub, inst, regimes).tail(limit)

        rows = []
        for _, r in cont.iterrows():
            rows.append(
                {
                    "session_date": r["session_date"].isoformat(),
                    "contract_id": str(r["contract_id"]),
                    "open": float(r["open"]),
                    "high": float(r["high"]),
                    "low": float(r["low"]),
                    "close": float(r["close"]),
                    "settlement": float(r["settlement"]),
                    "continuous_adj_price": float(r["continuous_adj_price"]),
                    "calculated_parity_inr": float(r["calculated_parity_inr"])
                    if pd.notna(r["calculated_parity_inr"])
                    else None,
                    "domestic_basis_pct": float(r["domestic_basis_pct"]) if pd.notna(r["domestic_basis_pct"]) else None,
                    "series_type": "OBSERVED_MCX_WITH_CALCULATED_PARITY",
                }
            )
        return {"instrument_id": instrument_id, "quote_unit": inst.quote_unit, "series": rows}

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
                "top_drivers": [d.model_dump() for d in rec.top_drivers],
            },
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

    return app


app = create_app()
