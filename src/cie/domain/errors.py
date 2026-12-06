"""Typed exception hierarchy enforcing licensing, temporal integrity, and quality gates."""


class CIEError(Exception):
    """Base error for all Commodity Intelligence Engine failures."""


class LicensingPolicyError(CIEError):
    """Raised when a source lacking allow_ml_training is used for ML training or features."""


class TemporalLeakageError(CIEError):
    """Raised when published_at_utc > as_of_utc or future contract prices leak into past rows."""


class DataQualityBlockedError(CIEError):
    """Raised when primary market data fails freshness or structural invariants."""

    def __init__(self, message: str, reason_code: str = "QUALITY_BLOCKED") -> None:
        super().__init__(message)
        self.reason_code = reason_code


class SourceAdapterTransientError(CIEError):
    """Raised on retryable network/API rate-limit or upstream HTTP 5xx errors."""


class EnginePluginError(CIEError):
    """Raised when registering, loading, or running a ForecastEngine plugin fails."""
