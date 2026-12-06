"""Base SourceAdapter protocol and license-enforcement helpers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import date
from typing import Any

from cie.domain.errors import LicensingPolicyError
from cie.domain.models import DataSourcePolicy


def assert_ml_training_allowed(policy: DataSourcePolicy) -> None:
    """Hard guardrail blocking sources prohibited from ML training (e.g., FRED ToS)."""
    if not policy.allow_ml_training:
        raise LicensingPolicyError(
            f"Source '{policy.source_id}' ({policy.provider_name}) is prohibited from ML training."
        )


class SourceAdapter(ABC):
    """Protocol implemented by every market, FX, and macro data connector."""

    source_id: str

    def __init__(self, policy: DataSourcePolicy) -> None:
        self.policy = policy

    @abstractmethod
    def fetch_raw(self, start_date: date, end_date: date) -> bytes:
        """Fetch raw payload bytes from provider (or local/fixture source)."""

    @abstractmethod
    def parse_raw(self, raw_bytes: bytes) -> list[dict[str, Any]]:
        """Parse raw bytes into canonical dictionaries ready for normalization."""
