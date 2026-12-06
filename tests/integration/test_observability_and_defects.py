"""Tests for structured JSONL logging, secret redaction, tracing, retries, quarantine, diagnostics, and defects."""

from __future__ import annotations

import json
from datetime import date

import pytest
import structlog
from fastapi.testclient import TestClient

from cie.api.main import create_app
from cie.domain.errors import SourceAdapterTransientError
from cie.ingestion.quality_gate import QualityIssue
from cie.ledger.repository import LedgerRepository
from cie.logging_config import bind_trace_context, clear_trace_context, configure_logging
from cie.observability import quarantine_payload, retry_transient, run_diagnostics, traced_step


def test_logging_trace_id_and_secret_redaction(tmp_cie_settings) -> None:
    logs_dir = tmp_cie_settings.cie_root_dir / "logs"
    log_path = configure_logging(logs_dir)
    tid = bind_trace_context(trace_id="tr_test_123", component="unit")
    assert tid == "tr_test_123"
    logger = structlog.get_logger()
    with traced_step("sample_op", api_key="SUPER_SECRET_KEY"):
        logger.info("url_check", url="https://example.com?apikey=MY_SECRET&q=1")
    clear_trace_context()

    lines = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert any(entry.get("trace_id") == "tr_test_123" for entry in lines)
    text_dump = log_path.read_text(encoding="utf-8")
    assert "SUPER_SECRET_KEY" not in text_dump
    assert "MY_SECRET" not in text_dump
    assert "***REDACTED***" in text_dump


def test_retry_transient_and_quarantine(tmp_cie_settings) -> None:
    calls = {"n": 0}

    def _flaky() -> str:
        calls["n"] += 1
        if calls["n"] < 3:
            raise SourceAdapterTransientError("HTTP 429")
        return "ok"

    assert retry_transient(_flaky, max_attempts=3, base_delay_sec=0.01) == "ok"
    assert calls["n"] == 3

    with pytest.raises(SourceAdapterTransientError):
        retry_transient(
            lambda: (_ for _ in ()).throw(SourceAdapterTransientError("down")),
            max_attempts=2,
            base_delay_sec=0.01,
        )

    q_path = quarantine_payload(tmp_cie_settings.cie_data_dir, "mcx_bhavcopy", b"corrupt,csv", "parse error")
    assert q_path.exists()
    assert q_path.with_suffix(".reason.txt").exists()


def test_diagnostics_and_defect_lifecycle_api(tmp_cie_settings) -> None:
    from cie.config import load_source_policies

    repo = LedgerRepository(tmp_cie_settings.cie_db_path)
    repo.init_db()
    repo.sync_data_sources(load_source_policies(tmp_cie_settings.config_dir))
    run_id = repo.record_ingestion_run("alpha_fx", "FAILED", error_detail="429 rate limit")
    repo.record_quality_issues(
        run_id,
        [
            QualityIssue(
                source_id="alpha_fx",
                rule_code="INGEST_DEFECT",
                severity="DEGRADE",
                detail="Rate limit hit",
                session_date=date(2026, 12, 4),
            )
        ],
    )

    diag = run_diagnostics(tmp_cie_settings)
    checks_by_name = {c["check"]: c for c in diag["checks"]}
    assert checks_by_name["config_and_plugins"]["status"] == "PASS"
    assert checks_by_name["sqlite_wal_and_triggers"]["status"] == "PASS"

    client = TestClient(create_app(tmp_cie_settings))
    r_diag = client.get("/v1/diagnostics", headers={"X-Trace-ID": "tr_diag_999"})
    assert r_diag.status_code == 200
    assert r_diag.headers["X-Trace-ID"] == "tr_diag_999"

    r_def = client.get("/v1/defects")
    assert r_def.status_code == 200
    assert r_def.json()["open_count"] == 1
    issue_id = r_def.json()["defects"][0]["issue_id"]

    assert repo.resolve_defect(issue_id, note="fixed via backfill") is True
    assert client.get("/v1/defects").json()["open_count"] == 0
