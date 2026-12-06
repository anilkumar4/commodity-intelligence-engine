"""Exact bullion weight & unit conversions (no hardcoded duty rates)."""

from __future__ import annotations

TROY_OUNCE_IN_GRAMS: float = 31.1034768


def usd_per_oz_to_inr_per_unit(
    usd_per_oz: float,
    usd_inr: float,
    unit_grams: float,
    bcd_pct: float = 0.0,
    aidc_pct: float = 0.0,
    igst_pct: float = 0.0,
) -> float:
    """Convert international USD/troy oz bullion quote into INR for `unit_grams`."""
    if usd_per_oz <= 0 or usd_inr <= 0 or unit_grams <= 0:
        raise ValueError("usd_per_oz, usd_inr, and unit_grams must be positive.")
    base_inr = usd_per_oz * (unit_grams / TROY_OUNCE_IN_GRAMS) * usd_inr
    landed_inr = base_inr * (1.0 + bcd_pct + aidc_pct) * (1.0 + igst_pct)
    return float(landed_inr)


def log_return_to_price(ref_price: float, log_ret: float) -> float:
    """Map forward log return back to explicit price units."""
    import math

    if ref_price <= 0:
        raise ValueError("ref_price must be positive.")
    return float(ref_price * math.exp(log_ret))
