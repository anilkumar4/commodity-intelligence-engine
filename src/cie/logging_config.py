"""Structured JSON logging with trace_id contextvars and secret redaction."""

from __future__ import annotations

import logging
import re
from collections.abc import MutableMapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

import structlog

_SECRET_PATTERN = re.compile(r"(apikey|token|secret|password|authorization)=([^&\s]+)", re.IGNORECASE)


def _redact_secrets(_logger: Any, _method: str, event_dict: MutableMapping[str, Any]) -> MutableMapping[str, Any]:
    """Prevent accidental leakage of API keys or tokens into JSONL logs."""
    for k, v in list(event_dict.items()):
        if any(tok in k.lower() for tok in ("secret", "api_key", "apikey", "password", "token", "jwt")):
            event_dict[k] = "***REDACTED***"
        elif isinstance(v, str):
            event_dict[k] = _SECRET_PATTERN.sub(r"\1=***REDACTED***", v)
    return event_dict


def configure_logging(logs_dir: Path = Path("logs"), level: int = logging.INFO) -> Path:
    logs_dir.mkdir(parents=True, exist_ok=True)
    log_path = logs_dir / f"cie_{datetime.now(UTC).strftime('%Y%m%d')}.jsonl"

    root_logger = logging.getLogger()
    root_logger.handlers.clear()
    root_logger.setLevel(level)

    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    stream_handler = logging.StreamHandler()
    root_logger.addHandler(file_handler)
    root_logger.addHandler(stream_handler)

    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.TimeStamper(fmt="iso", utc=True),
            structlog.processors.add_log_level,
            _redact_secrets,
            structlog.processors.JSONRenderer(),
        ],
        wrapper_class=structlog.make_filtering_bound_logger(level),
        logger_factory=structlog.stdlib.LoggerFactory(),
        cache_logger_on_first_use=False,
    )
    return log_path


def new_trace_id(prefix: str = "tr") -> str:
    return f"{prefix}_{uuid4().hex[:12]}"


def bind_trace_context(trace_id: str | None = None, **fields: Any) -> str:
    tid = trace_id or new_trace_id()
    structlog.contextvars.bind_contextvars(trace_id=tid, **fields)
    return tid


def clear_trace_context() -> None:
    structlog.contextvars.clear_contextvars()
