"""Daily Champion + Shadow + Baseline tournament inference service with Gate & ACI."""

from __future__ import annotations

import pickle
from datetime import UTC, date, datetime
from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd

from cie.domain.calendar import ExchangeCalendar
from cie.domain.errors import DataQualityBlockedError
from cie.domain.models import (
    ApprovalState,
    EngineRole,
    ForecastRecord,
    ForecastStatus,
    InstrumentSpec,
    QualityStatus,
)
from cie.domain.units import log_return_to_price
from cie.engine.conformal import ACIConformalState, apply_aci_bounds, calibrate_aci_from_residuals
from cie.engine.registry import EngineRegistry, RegisteredEngine
from cie.engine.spi import EngineArtefact
from cie.ingestion.quality_gate import QualityGateResult
from cie.ledger.repository import LedgerRepository
from cie.quant.features import feature_columns_for_version


def fit_and_save_engine(
    feature_df: pd.DataFrame,
    reg_engine: RegisteredEngine,
    feature_cols: list[str],
    instrument: InstrumentSpec,
    horizon_td: int,
    artefacts_dir: Path,
    repo: LedgerRepository,
    approval_state: ApprovalState,
    git_commit: str = "dev",
) -> tuple[str, EngineArtefact]:
    """Fit a registered ForecastEngine on available PIT rows, calibrate ACI, and persist artefact."""
    target_col = f"target_ret_{horizon_td}d"
    valid = feature_df[feature_df[target_col].notna()].sort_values("session_date").reset_index(drop=True)
    if len(valid) < 40:
        raise ValueError(f"Insufficient training rows ({len(valid)}) for {instrument.instrument_id} h={horizon_td}")

    # Split last 30% (up to 250 rows) as calibration tail if large enough
    cal_n = min(250, max(25, len(valid) // 4))
    fit_df = valid.iloc[:-cal_n] if len(valid) > cal_n + 30 else valid
    cal_df = valid.iloc[-cal_n:]

    art = reg_engine.engine.fit(fit_df, target_col, horizon_td, feature_cols, reg_engine.params)

    # Calibrate Volatility-Normalized ACI on calibration slice
    p50_cal, p10_cal, p90_cal, y_cal, sig_cal = [], [], [], [], []
    for i in range(len(cal_df)):
        row_df = cal_df.iloc[i : i + 1]
        out = reg_engine.engine.predict(row_df, art)
        p50_cal.append(out.p50_ret)
        p10_cal.append(out.p10_ret if out.p10_ret is not None else out.p50_ret)
        p90_cal.append(out.p90_ret if out.p90_ret is not None else out.p50_ret)
        y_cal.append(float(row_df[target_col].iloc[0]))
        sig_cal.append(float(row_df["mcx_rv_20d"].iloc[0]) if "mcx_rv_20d" in row_df else 0.15)

    use_raw = reg_engine.engine.capabilities.supports_quantiles
    _, _, aci_state = calibrate_aci_from_residuals(
        y_true=np.asarray(y_cal),
        p50_pred=np.asarray(p50_cal),
        sigma_20d=np.asarray(sig_cal),
        p10_raw=np.asarray(p10_cal) if use_raw else None,
        p90_raw=np.asarray(p90_cal) if use_raw else None,
        horizon_td=horizon_td,
    )
    art.conformal_state = aci_state.to_dict()

    # Refit final model weights on full `valid` window while preserving calibrated `conformal_state`
    final_art = reg_engine.engine.fit(valid, target_col, horizon_td, feature_cols, reg_engine.params)
    final_art.conformal_state = art.conformal_state

    cutoff = pd.to_datetime(valid["session_date"]).dt.date.max()
    mv_id = f"{reg_engine.engine_plugin_id}_{instrument.commodity.lower()}_{horizon_td}d_{cutoff.strftime('%Y%m%d')}"
    out_dir = artefacts_dir / mv_id
    out_dir.mkdir(parents=True, exist_ok=True)
    art_path = out_dir / "engine.pkl"
    with art_path.open("wb") as fh:
        pickle.dump(final_art, fh)

    repo.register_model_version(
        model_version_id=mv_id,
        engine_plugin_id=reg_engine.engine_plugin_id,
        instrument_id=instrument.instrument_id,
        horizon_td=horizon_td,
        feature_version=reg_engine.engine.capabilities.required_feature_version,
        git_commit=git_commit,
        train_cutoff_date=cutoff,
        approval_state=approval_state,
        artefact_path=str(art_path),
    )
    return mv_id, final_art


def run_daily_tournament_inference(
    feature_df: pd.DataFrame,
    instrument: InstrumentSpec,
    calendar: ExchangeCalendar,
    registry: EngineRegistry,
    gate_result: QualityGateResult,
    repo: LedgerRepository,
    artefacts_dir: Path,
    feature_cols: list[str],
    as_of_date: date | None = None,
) -> list[ForecastRecord]:
    """Run 1 CHAMPION + all SHADOW/BASELINE engines on identical snapshot and append to Ledger."""
    if gate_result.status == QualityStatus.BLOCKED:
        detail = "; ".join(i.detail for i in gate_result.issues if i.severity == "BLOCK") or "QualityGate BLOCKED"
        repo.record_blocked_audit(instrument.instrument_id, "FORECAST_BLOCKED", detail)
        raise DataQualityBlockedError(detail, reason_code="FORECAST_BLOCKED")

    df_sorted = feature_df.sort_values("session_date").reset_index(drop=True)
    if as_of_date is not None:
        df_sorted = df_sorted[pd.to_datetime(df_sorted["session_date"]).dt.date <= as_of_date]
    if df_sorted.empty:
        raise DataQualityBlockedError("No eligible feature rows up to as_of_date.", reason_code="EMPTY_FEATURES")

    latest_row = df_sorted.iloc[-1:]
    obs_date: date = pd.to_datetime(latest_row["session_date"].iloc[0]).date()
    as_of_utc = ExchangeCalendar.mcx_close_utc(obs_date)
    ref_price = float(latest_row["settlement"].iloc[0])
    sigma_20d = float(latest_row["mcx_rv_20d"].iloc[0]) if "mcx_rv_20d" in latest_row else 0.15
    active_contract = str(latest_row["contract_id"].iloc[0])
    parity_inr = (
        float(latest_row["calculated_parity_inr"].iloc[0])
        if pd.notna(latest_row["calculated_parity_inr"].iloc[0])
        else None
    )
    snap_keys = [
        "comex_ret_1d_lag",
        "usdinr_ret_5d",
        "domestic_basis_pct",
        "basis_z20",
        "tips_10y_chg_5d",
        "cftc_mm_net_pct_oi",
        "gold_silver_ratio",
    ]
    snapshot_inputs = {k: float(latest_row[k].iloc[0]) for k in snap_keys if k in latest_row.columns}

    emitted: list[ForecastRecord] = []
    now_utc = datetime.now(UTC)

    for h in instrument.horizons_td:
        target_date = calendar.add_trading_days(obs_date, h)
        engines = registry.list_for_target(instrument.instrument_id, h)
        for reg_eng in engines:
            # Load persisted artefact if registered, else fit on-the-fly on past rows
            art_candidates = sorted(
                artefacts_dir.glob(f"{reg_eng.engine_plugin_id}_{instrument.commodity.lower()}_{h}d_*/engine.pkl")
            )
            if art_candidates:
                art_path = art_candidates[-1]
                mv_id = art_path.parent.name
                with art_path.open("rb") as fh:
                    artefact: EngineArtefact = pickle.load(fh)
            else:
                init_state = ApprovalState.CHAMPION if reg_eng.role == EngineRole.CHAMPION else ApprovalState.SHADOW
                eng_fcols = feature_columns_for_version(reg_eng.engine.capabilities.required_feature_version)
                mv_id, artefact = fit_and_save_engine(
                    feature_df=df_sorted,
                    reg_engine=reg_eng,
                    feature_cols=eng_fcols if all(c in df_sorted.columns for c in eng_fcols) else feature_cols,
                    instrument=instrument,
                    horizon_td=h,
                    artefacts_dir=artefacts_dir,
                    repo=repo,
                    approval_state=init_state,
                )

            out = reg_eng.engine.predict(latest_row, artefact)
            aci_state = ACIConformalState.from_dict(artefact.conformal_state)
            use_raw = reg_eng.engine.capabilities.supports_quantiles
            p10_ret, p90_ret = apply_aci_bounds(
                p50=out.p50_ret,
                sigma_20d_annual=sigma_20d,
                horizon_td=h,
                state=aci_state,
                p10_raw=out.p10_ret if use_raw else None,
                p90_raw=out.p90_ret if use_raw else None,
            )
            drivers = reg_eng.engine.explain(latest_row, artefact)

            rec = ForecastRecord(
                forecast_id=f"fc_{obs_date.strftime('%Y%m%d')}_{instrument.commodity.lower()}_{h}d_{reg_eng.engine_plugin_id}_{uuid4().hex[:6]}",
                created_at_utc=now_utc,
                as_of_utc=as_of_utc,
                instrument_id=instrument.instrument_id,
                horizon_td=h,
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
                data_quality_flag=gate_result.status,
                top_drivers=drivers,
                status=ForecastStatus.PENDING,
                metadata={
                    "active_contract": active_contract,
                    "quote_unit": instrument.quote_unit,
                    "calculated_parity_inr": parity_inr,
                    "lagged_sources": gate_result.lagged_sources,
                    "snapshot_inputs": snapshot_inputs,
                },
            )
            repo.append_forecast(rec)
            emitted.append(rec)
    return emitted
