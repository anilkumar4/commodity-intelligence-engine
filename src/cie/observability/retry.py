"""Transient retry with exponential backoff and dead-letter quarantine for malformed payloads."""

from __future__ import annotations

import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import TypeVar

import structlog

from cie.domain.errors import SourceAdapterTransientError

T = TypeVar("T")
log = structlog.get_logger()


def retry_transient(
    fn: Callable[[], T],
    max_attempts: int = 3,
    base_delay_sec: float = 0.5,
    op_name: str = "adapter_fetch",
) -> T:
    """Retry `SourceAdapterTransientError` with exponential backoff before raising."""
    attempt = 1
    while True:
        try:
            return fn()
        except SourceAdapterTransientError as exc:
            if attempt >= max_attempts:
                log.error("retry_exhausted", op=op_name, attempts=attempt, error=str(exc))
                raise
            delay = base_delay_sec * (2 ** (attempt - 1))
            log.warning("transient_retry", op=op_name, attempt=attempt, sleep_sec=delay, error=str(exc))
            time.sleep(delay)
            attempt += 1


def quarantine_payload(
    data_dir: Path,
    source_id: str,
    raw_bytes: bytes,
    reason: str,
) -> Path:
    """Persist defective raw payload into data/quarantine/ for root-cause inspection."""
    q_dir = data_dir / "quarantine" / source_id
    q_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    payload_path = q_dir / f"defect_{ts}.dat"
    meta_path = q_dir / f"defect_{ts}.reason.txt"
    payload_path.write_bytes(raw_bytes)
    meta_path.write_text(f"quarantined_utc={ts}\nsource_id={source_id}\nreason={reason}\n", encoding="utf-8")
    log.error("payload_quarantined", source_id=source_id, path=str(payload_path), reason=reason)
    return payload_path
