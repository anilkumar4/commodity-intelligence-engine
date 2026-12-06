"""Typer CLI orchestrating ingestion, PIT features, walk-forward backtests, tournament, and recovery."""

from __future__ import annotations

import contextlib
import json
import os
import re
import signal
import socket
import subprocess
import sys
import time
import webbrowser
from datetime import UTC, date, datetime
from pathlib import Path

import httpx
import pandas as pd
import structlog
import typer

from cie.adapters.base import assert_ml_training_allowed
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
from cie.adapters.mcx_bhavcopy import AngelSmartAPIAdapter, MCXBhavcopyAdapter, MCXMarketWatchAdapter
from cie.config import (
    CIESettings,
    load_calendars,
    load_engine_configs,
    load_instruments,
    load_policy_regimes,
    load_source_policies,
)
from cie.engine.registry import EngineRegistry
from cie.ingestion.quality_gate import QualityGate
from cie.ingestion.raw_store import RawAndNormalizedStore
from cie.ledger.inference_service import run_daily_tournament_inference
from cie.ledger.pipeline_service import (
    build_all_features,
    run_backtest_for_target,
    run_live_extraction,
    seed_demo_history,
)
from cie.ledger.repository import LedgerRepository
from cie.ledger.scoring_service import score_matured_forecasts
from cie.logging_config import bind_trace_context, configure_logging
from cie.observability import run_diagnostics
from cie.quant.features import FEATURE_COLUMNS_V1, build_feature_frame_v2

log = structlog.get_logger()
app = typer.Typer(help="Commodity Intelligence Engine (CIE) CLI")
db_app = typer.Typer(help="Database lifecycle commands")
model_app = typer.Typer(help="Model registry promotion & rollback")
defects_app = typer.Typer(help="Defect & quality incident management")
app.add_typer(db_app, name="db")
app.add_typer(model_app, name="model")
app.add_typer(defects_app, name="defects")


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
    res = seed_demo_history(cfg, days=days)
    typer.echo(f"Seeded {res['market_rows']} MCX rows and {res['macro_rows']} macro rows into {cfg.cie_data_dir}.")


@app.command("ingest")
def ingest(
    backfill_file: Path | None = None,
    source_id: str = "mcx_bhavcopy",
    lookback_days: int = 30,
    include_mcx: bool = True,
) -> None:
    """Ingest permitted market & macro feeds or backfill from a local raw file."""
    cfg = CIESettings()
    repo = LedgerRepository(cfg.cie_db_path)
    repo.init_db()
    policies = load_source_policies(cfg.config_dir)
    repo.sync_data_sources(policies)
    store = RawAndNormalizedStore(cfg.cie_data_dir)
    end_d = date.today()

    if backfill_file is not None:
        pol = policies[source_id]
        assert_ml_training_allowed(pol)
        raw_bytes = backfill_file.read_bytes()
        raw_path = store.archive_raw(source_id, end_d, raw_bytes)
        if source_id == "mcx_bhavcopy":
            rows = MCXBhavcopyAdapter(pol).parse_raw(raw_bytes)
            n = store.upsert_market_observations(rows)
        elif source_id == "mcx_marketwatch":
            rows = MCXMarketWatchAdapter(pol).parse_raw(raw_bytes)
            n = store.upsert_market_observations(rows)
        elif source_id == "angel_smartapi":
            rows = AngelSmartAPIAdapter(pol).parse_raw(raw_bytes)
            n = store.upsert_market_observations(rows)
        elif source_id == "frankfurter_fx":
            rows = FrankfurterFXAdapter(pol).parse_raw(raw_bytes)
            n = store.upsert_macro_observations(rows)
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

    summary = run_live_extraction(cfg, lookback_days=lookback_days, include_mcx=include_mcx)
    for item in summary["results"]:
        typer.echo(f"[{item['source_id']}] {item['status']} ({item['rows_upserted']} rows) — {item['detail']}")


@app.command("build-features")
def build_features() -> None:
    """Build versioned PIT feature_set=v1 Parquet files for configured instruments."""
    cfg = CIESettings()
    counts = build_all_features(cfg)
    for iid, cnt in counts.items():
        typer.echo(f"Built {cnt} feature rows for {iid}")


@app.command("backtest")
def backtest(
    engine: str = "lgbm_quantile_m2",
    instrument: str = "MCX:GOLD:FRONT_CONTINUOUS",
    horizon: int = 5,
    seed: int = 42,
) -> None:
    """Run expanding-window purged walk-forward + 24m holdout evaluation."""
    cfg = CIESettings()
    result = run_backtest_for_target(cfg, engine=engine, instrument_id=instrument, horizon_td=horizon, seed=seed)
    typer.echo(json.dumps(result, indent=2))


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
        fdf = build_feature_frame_v2(mkt, macro, inst, cals["MCX"], regimes, policies)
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
        "mcx_marketwatch": (MCXMarketWatchAdapter(policies["mcx_marketwatch"]), "market"),
        "angel_smartapi": (AngelSmartAPIAdapter(policies["angel_smartapi"]), "market"),
        "frankfurter_fx": (FrankfurterFXAdapter(policies["frankfurter_fx"]), "macro"),
        "alpha_fx": (AlphaVantageFXAdapter(policies["alpha_fx"]), "macro"),
        "us_treasury": (USTreasuryYieldAdapter(policies["us_treasury"]), "macro"),
        "frb_h10": (FRBH10Adapter(policies["frb_h10"]), "macro"),
        "frb_g17": (FRBG17Adapter(policies["frb_g17"]), "macro"),
        "bls_macro": (BLSMacroAdapter(policies["bls_macro"]), "macro"),
        "cftc_cot": (CFTCCOTAdapter(policies["cftc_cot"]), "macro"),
        "comex_databento": (ComexDatabentoAdapter(policies["comex_databento"]), "macro"),
        "stooq_comex": (StooqGlobalBullionAdapter(policies["stooq_comex"]), "macro"),
        "world_bank": (WorldBankPinkSheetAdapter(policies["world_bank"]), "macro"),
    }
    total = 0
    for sid, (adp, kind) in adapter_map.items():
        src_dir = store.raw_dir / sid
        if not src_dir.exists():
            continue
        raw_files = sorted(p for p in src_dir.rglob("*") if p.is_file() and p.suffix in {".dat", ".csv"})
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


def _is_port_open(host: str, port: int, timeout: float = 0.4) -> bool:
    """Return True if a TCP listener accepts connections on host:port."""
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def _is_local_http_200(url: str) -> bool:
    """Return True when a localhost HTTP endpoint responds with 2xx/3xx, bypassing system proxies."""
    try:
        with httpx.Client(trust_env=False, timeout=2.0) as client:
            resp = client.get(url)
            return 200 <= resp.status_code < 400
    except httpx.HTTPError:
        return False


def _listening_pids_on_port(port: int) -> list[int]:
    """Discover listening PIDs bound to a local TCP port (Windows netstat or POSIX lsof)."""
    pids: list[int] = []
    if os.name == "nt":
        proc = subprocess.run(["netstat", "-ano", "-p", "tcp"], capture_output=True, text=True, check=False)
        for line in proc.stdout.splitlines():
            parts = line.split()
            if (
                len(parts) >= 5
                and parts[3].upper() == "LISTENING"
                and parts[1].endswith(f":{port}")
                and parts[4].isdigit()
                and int(parts[4]) > 0
            ):
                pid = int(parts[4])
                if pid not in pids:
                    pids.append(pid)
    else:
        proc = subprocess.run(["lsof", "-ti", f"tcp:{port}"], capture_output=True, text=True, check=False)
        for tok in proc.stdout.split():
            if tok.isdigit() and int(tok) > 0:
                pid = int(tok)
                if pid not in pids:
                    pids.append(pid)
    return pids


def _is_cie_process(pid: int) -> bool:
    """Verify a PID belongs to a CIE backend/UI Python/uvicorn/streamlit process before stopping it."""
    if os.name != "nt":
        return True
    cmd = f"(Get-CimInstance Win32_Process -Filter 'ProcessId = {pid}' -ErrorAction SilentlyContinue).CommandLine"
    proc = subprocess.run(["powershell", "-NoProfile", "-Command", cmd], capture_output=True, text=True, check=False)
    cmdline = proc.stdout.strip()
    if not cmdline:
        return False
    return bool(re.search(r"cie\.api\.main|cie[\\/]ui[\\/]app\.py|uvicorn|streamlit", cmdline, re.IGNORECASE))


def _terminate_pid_tree(pid: int) -> None:
    """Terminate a process and its descendants (e.g., uvicorn --reload worker trees)."""
    if pid <= 0:
        return
    if os.name == "nt":
        subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True, check=False)
    else:
        killpg_fn = getattr(os, "killpg", None)
        if killpg_fn is not None:
            try:
                killpg_fn(pid, signal.SIGTERM)
                return
            except OSError:
                pass
        with contextlib.suppress(OSError):
            os.kill(pid, signal.SIGTERM)


def _stop_app_services(
    cfg: CIESettings,
    *,
    host: str = "127.0.0.1",
    api_port: int = 8000,
    ui_port: int = 8501,
    quiet: bool = False,
) -> list[int]:
    """Stop tracked and orphaned CIE FastAPI + Streamlit processes and release ports."""
    logs_dir = cfg.cie_root_dir / "logs"
    pid_file = logs_dir / "app-pids.json"
    stopped: list[int] = []

    if pid_file.exists():
        try:
            saved = json.loads(pid_file.read_text(encoding="utf-8"))
            api_port = int(saved.get("api_port", api_port))
            ui_port = int(saved.get("ui_port", ui_port))
            for key in ("api_pid", "ui_pid"):
                val = saved.get(key)
                if isinstance(val, int) and val > 0 and val not in stopped:
                    _terminate_pid_tree(val)
                    stopped.append(val)
        except (OSError, ValueError, TypeError):
            if not quiet:
                typer.echo(f"Warning: could not parse {pid_file}; checking ports directly.")
        pid_file.unlink(missing_ok=True)

    for port in (api_port, ui_port):
        for pid in _listening_pids_on_port(port):
            if pid not in stopped and _is_cie_process(pid):
                _terminate_pid_tree(pid)
                stopped.append(pid)

    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        if not _is_port_open(host, api_port) and not _is_port_open(host, ui_port):
            break
        time.sleep(0.2)

    still_busy = [p for p in (api_port, ui_port) if _is_port_open(host, p)]
    if still_busy:
        typer.echo(f"Ports still busy after stop: {still_busy}", err=True)
        raise typer.Exit(code=1)

    if not quiet:
        if stopped:
            joined = ", ".join(str(p) for p in stopped)
            typer.echo(f"Stopped CIE processes (PIDs: {joined}). Ports {api_port}/{ui_port} free.")
        else:
            typer.echo(f"No running CIE processes found on ports {api_port} or {ui_port}.")
    return stopped


def _start_app_services(
    cfg: CIESettings,
    *,
    host: str = "127.0.0.1",
    api_port: int = 8000,
    ui_port: int = 8501,
    reload: bool = False,
    open_browser: bool = False,
    skip_db_init: bool = False,
    timeout_seconds: int = 30,
) -> dict[str, object]:
    """Start FastAPI backend and Streamlit UI in detached background processes and verify readiness."""
    if _is_port_open(host, api_port) or _is_port_open(host, ui_port):
        typer.echo(
            f"Ports {api_port} or {ui_port} already in use on {host}. Run `cie stop` or `cie restart` first.",
            err=True,
        )
        raise typer.Exit(code=1)

    if not skip_db_init and not cfg.cie_db_path.exists():
        repo = LedgerRepository(cfg.cie_db_path)
        repo.init_db()
        repo.sync_data_sources(load_source_policies(cfg.config_dir))
        typer.echo(f"Initialized ledger at {cfg.cie_db_path}")

    logs_dir = cfg.cie_root_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    pid_file = logs_dir / "app-pids.json"
    ui_entry = Path(__file__).resolve().parent / "ui" / "app.py"

    env = os.environ.copy()
    env["CIE_API_URL"] = f"http://{host}:{api_port}"

    api_cmd = [sys.executable, "-m", "uvicorn", "cie.api.main:app", "--host", host, "--port", str(api_port)]
    if reload:
        api_cmd.append("--reload")

    ui_cmd = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(ui_entry),
        "--server.address",
        host,
        "--server.port",
        str(ui_port),
        "--server.headless",
        "true",
    ]

    api_out = logs_dir / "api.stdout.log"
    api_err = logs_dir / "api.stderr.log"
    ui_out = logs_dir / "ui.stdout.log"
    ui_err = logs_dir / "ui.stderr.log"

    creationflags = 0
    start_new_session = False
    if os.name == "nt":
        creationflags = int(getattr(subprocess, "CREATE_NO_WINDOW", 0)) | int(
            getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        )
    else:
        start_new_session = True

    with (
        api_out.open("w", encoding="utf-8") as fh_api_out,
        api_err.open("w", encoding="utf-8") as fh_api_err,
        ui_out.open("w", encoding="utf-8") as fh_ui_out,
        ui_err.open("w", encoding="utf-8") as fh_ui_err,
    ):
        api_proc = subprocess.Popen(
            api_cmd,
            cwd=str(cfg.cie_root_dir),
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=fh_api_out,
            stderr=fh_api_err,
            close_fds=True,
            creationflags=creationflags,
            start_new_session=start_new_session,
        )
        ui_proc = subprocess.Popen(
            ui_cmd,
            cwd=str(cfg.cie_root_dir),
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=fh_ui_out,
            stderr=fh_ui_err,
            close_fds=True,
            creationflags=creationflags,
            start_new_session=start_new_session,
        )

    api_health_url = f"http://{host}:{api_port}/v1/health"
    ui_health_url = f"http://{host}:{ui_port}/_stcore/health"

    deadline = time.monotonic() + float(timeout_seconds)
    api_ready = False
    ui_ready = False
    while time.monotonic() < deadline:
        if api_proc.poll() is not None or ui_proc.poll() is not None:
            break
        if not api_ready:
            api_ready = _is_local_http_200(api_health_url)
        if not ui_ready:
            ui_ready = _is_local_http_200(ui_health_url)
        if api_ready and ui_ready:
            break
        time.sleep(0.5)

    payload: dict[str, object] = {
        "started_at_utc": datetime.now(UTC).isoformat(),
        "host": host,
        "api_port": api_port,
        "ui_port": ui_port,
        "reload": reload,
        "api_pid": api_proc.pid,
        "ui_pid": ui_proc.pid,
        "api_stdout": str(api_out),
        "api_stderr": str(api_err),
        "ui_stdout": str(ui_out),
        "ui_stderr": str(ui_err),
    }
    pid_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    if not (api_ready and ui_ready):
        _stop_app_services(cfg, host=host, api_port=api_port, ui_port=ui_port, quiet=True)
        typer.echo(
            f"CIE startup failed or timed out (api_ready={api_ready}, ui_ready={ui_ready}). "
            f"Inspect logs in {logs_dir}.",
            err=True,
        )
        raise typer.Exit(code=1)

    typer.echo(f"FastAPI running: http://{host}:{api_port} (PID {api_proc.pid})")
    typer.echo(f"Streamlit UI   : http://{host}:{ui_port} (PID {ui_proc.pid})")
    typer.echo(f"Logs & PIDs    : {logs_dir}")
    if open_browser:
        webbrowser.open(f"http://{host}:{ui_port}")
    return payload


@app.command("start")
def start_app(
    host: str = typer.Option("127.0.0.1", "--host", help="Bind host address"),
    api_port: int = typer.Option(8000, "--api-port", help="FastAPI port"),
    ui_port: int = typer.Option(8501, "--ui-port", help="Streamlit port"),
    reload: bool = typer.Option(False, "--reload", help="Enable uvicorn --reload for development"),
    open_browser: bool = typer.Option(False, "--open-browser", help="Open Streamlit UI in default browser"),
    skip_db_init: bool = typer.Option(False, "--skip-db-init", help="Skip automatic DB initialization"),
    timeout: int = typer.Option(30, "--timeout", help="Startup readiness timeout in seconds"),
) -> None:
    """Start the FastAPI backend and Streamlit workbench in background processes."""
    _start_app_services(
        CIESettings(),
        host=host,
        api_port=api_port,
        ui_port=ui_port,
        reload=reload,
        open_browser=open_browser,
        skip_db_init=skip_db_init,
        timeout_seconds=timeout,
    )


@app.command("stop")
def stop_app(
    host: str = typer.Option("127.0.0.1", "--host", help="Bind host address"),
    api_port: int = typer.Option(8000, "--api-port", help="FastAPI port"),
    ui_port: int = typer.Option(8501, "--ui-port", help="Streamlit port"),
) -> None:
    """Stop running FastAPI and Streamlit processes and free ports."""
    _stop_app_services(CIESettings(), host=host, api_port=api_port, ui_port=ui_port, quiet=False)


@app.command("restart")
def restart_app(
    host: str = typer.Option("127.0.0.1", "--host", help="Bind host address"),
    api_port: int = typer.Option(8000, "--api-port", help="FastAPI port"),
    ui_port: int = typer.Option(8501, "--ui-port", help="Streamlit port"),
    reload: bool = typer.Option(False, "--reload", help="Enable uvicorn --reload for development"),
    open_browser: bool = typer.Option(False, "--open-browser", help="Open Streamlit UI in default browser"),
    skip_db_init: bool = typer.Option(False, "--skip-db-init", help="Skip automatic DB initialization"),
    timeout: int = typer.Option(30, "--timeout", help="Startup readiness timeout in seconds"),
) -> None:
    """Stop and cleanly restart FastAPI and Streamlit."""
    cfg = CIESettings()
    _stop_app_services(cfg, host=host, api_port=api_port, ui_port=ui_port, quiet=False)
    _start_app_services(
        cfg,
        host=host,
        api_port=api_port,
        ui_port=ui_port,
        reload=reload,
        open_browser=open_browser,
        skip_db_init=skip_db_init,
        timeout_seconds=timeout,
    )


@app.command("status")
def app_status(
    host: str = typer.Option("127.0.0.1", "--host", help="Bind host address"),
    api_port: int = typer.Option(8000, "--api-port", help="FastAPI port"),
    ui_port: int = typer.Option(8501, "--ui-port", help="Streamlit port"),
) -> None:
    """Check whether FastAPI and Streamlit are healthy and listening."""
    cfg = CIESettings()
    pid_file = cfg.cie_root_dir / "logs" / "app-pids.json"
    tracked = json.loads(pid_file.read_text(encoding="utf-8")) if pid_file.exists() else {}
    api_ok = _is_local_http_200(f"http://{host}:{api_port}/v1/health")
    ui_ok = _is_local_http_200(f"http://{host}:{ui_port}/_stcore/health")
    status_out = {
        "api_url": f"http://{host}:{api_port}",
        "api_healthy": api_ok,
        "ui_url": f"http://{host}:{ui_port}",
        "ui_healthy": ui_ok,
        "tracked_pids": {"api_pid": tracked.get("api_pid"), "ui_pid": tracked.get("ui_pid")},
    }
    typer.echo(json.dumps(status_out, indent=2))
    if not (api_ok and ui_ok):
        raise typer.Exit(code=1)


if __name__ == "__main__":
    app()
