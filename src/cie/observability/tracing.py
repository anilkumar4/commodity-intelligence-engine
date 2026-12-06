"""Lightweight execution tracing spans & structured timing telemetry."""

from __future__ import annotations

import time
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import structlog

log = structlog.get_logger()


@contextmanager
def traced_step(step_name: str, **attrs: Any) -> Iterator[dict[str, Any]]:
    """Measure step latency, log start/end/error with bound trace_id, and re-raise defects cleanly."""
    t0 = time.perf_counter()
    span_info: dict[str, Any] = {"step": step_name, **attrs}
    log.info("step_started", **span_info)
    try:
        yield span_info
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        log.info("step_completed", duration_ms=elapsed_ms, **span_info)
    except Exception as exc:
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        log.error(
            "step_failed",
            duration_ms=elapsed_ms,
            error_type=type(exc).__name__,
            error_detail=str(exc),
            **span_info,
        )
        raise
