"""Exact bullion weight & unit conversions (no hardcoded duty rates)."""

from __future__ import annotations

from typing import Any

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


def compute_physical_purity_breakdown(
    commodity: str,
    base_ex_gst_inr: float,
    *,
    base_purity_ppt: float | None = None,
    igst_pct: float = 0.03,
) -> list[dict[str, Any]]:
    """Compute 24K/22K/18K Gold (per 10g & 1g) or 999/925 Silver (per 1kg, 10g & 1g) without making charges."""
    if base_ex_gst_inr <= 0:
        return []
    comm = commodity.upper()
    rows: list[dict[str, Any]] = []
    if comm == "GOLD":
        # MCX Gold settles at 995 purity per 10g Ex-GST; IBJA 999 is 999 ppt per 10g Ex-GST
        ref_ppt = base_purity_ppt or 995.0
        for label, ppt in (
            ("24K Pure Gold (999)", 999.0),
            ("24K Standard (995 · MCX Base)", 995.0),
            ("22K Jewelry Purity (916)", 916.0),
            ("18K Jewelry Purity (750)", 750.0),
        ):
            ex_10g = base_ex_gst_inr * (ppt / ref_ppt)
            incl_10g = ex_10g * (1.0 + igst_pct)
            rows.append(
                {
                    "purity": label,
                    "fineness_ppt": int(ppt),
                    "ex_gst_per_10g": round(ex_10g, 2),
                    "incl_gst_per_10g": round(incl_10g, 2),
                    "ex_gst_per_1g": round(ex_10g / 10.0, 2),
                    "incl_gst_per_1g": round(incl_10g / 10.0, 2),
                }
            )
    else:
        ref_ppt = base_purity_ppt or 999.0
        for label, ppt in (
            ("Fine Silver (999)", 999.0),
            ("Sterling Silver (925)", 925.0),
        ):
            ex_1kg = base_ex_gst_inr * (ppt / ref_ppt)
            incl_1kg = ex_1kg * (1.0 + igst_pct)
            rows.append(
                {
                    "purity": label,
                    "fineness_ppt": int(ppt),
                    "ex_gst_per_1kg": round(ex_1kg, 2),
                    "incl_gst_per_1kg": round(incl_1kg, 2),
                    "incl_gst_per_10g": round(incl_1kg / 100.0, 2),
                    "incl_gst_per_1g": round(incl_1kg / 1000.0, 2),
                }
            )
    return rows
