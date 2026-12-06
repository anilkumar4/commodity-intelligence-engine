"""Plain-English, non-advisory quantitative research signal & bias computation."""

from __future__ import annotations

import math
from typing import Any

FEATURE_HUMAN_NAMES: dict[str, tuple[str, str]] = {
    "comex_ret_1d_lag": ("Prior COMEX futures move", "pct"),
    "usdinr_ret_5d": ("USD/INR 5-day trend", "pct"),
    "domestic_basis_pct": ("India import parity premium/discount", "pct"),
    "basis_z20": ("20-day India parity Z-score", "num"),
    "tips_10y_chg_5d": ("US 10Y real yield (TIPS) 5-day shift", "bps"),
    "ust_10y_2y_spread": ("US Treasury 10Y-2Y curve slope", "num"),
    "cftc_mm_net_pct_oi": ("CFTC Managed Money net positioning", "pct"),
    "gold_silver_ratio": ("Gold/Silver ratio", "num"),
    "mcx_rv_20d": ("MCX 20-day annualized volatility", "pct"),
    "mcx_ret_1d": ("MCX 1-day return", "pct"),
    "mcx_ret_5d": ("MCX 5-day momentum", "pct"),
    "mcx_ret_20d": ("MCX 20-day trend", "pct"),
    "mcx_vol_ratio_5_20": ("Volume surge vs. 20D average", "num"),
    "mcx_oi_chg_5d": ("Open interest 5-day change", "pct"),
    "days_to_expiry": ("Days to front-month expiry", "days"),
}

DISCLAIMER_TEXT = (
    "Educational quantitative research summary only — NOT SEBI-registered investment advice, "
    "personalized buy/sell recommendations, or automated trade execution."
)


def _format_driver_text(driver: dict[str, Any], snapshot_inputs: dict[str, float]) -> str:
    feat = str(driver.get("feature", ""))
    contrib = float(driver.get("contribution", 0.0))
    direction = "positive" if contrib >= 0 else "negative"
    label, unit = FEATURE_HUMAN_NAMES.get(feat, (feat.replace("_", " ").title(), "num"))
    val = snapshot_inputs.get(feat)
    if val is None:
        return f"{label}: {direction} contribution ({contrib:+.4f}, correlation attribution)"
    if unit == "pct":
        val_s = f"{val * 100:+.2f}%"
    elif unit == "bps":
        val_s = f"{val:+.2f} pp"
    elif unit == "days":
        val_s = f"{val:.0f}d"
    else:
        val_s = f"{val:.2f}"
    return f"{label} ({val_s}): {direction} statistical contribution ({contrib:+.4f})"


def compute_research_signal(
    *,
    ref_price: float,
    pred_p10_ret: float,
    pred_p50_ret: float,
    pred_p90_ret: float,
    pred_p10_price: float,
    pred_p50_price: float,
    pred_p90_price: float,
    dir_prob_up: float,
    quote_unit: str,
    data_quality_flag: str,
    snapshot_inputs: dict[str, float] | None = None,
    top_drivers: list[dict[str, Any]] | None = None,
    mase: float | None = None,
    basis_z20: float | None = None,
) -> dict[str, Any]:
    """Compute a readable, non-advisory quantitative research bias summary."""
    snap = snapshot_inputs or {}
    drivers = top_drivers or []

    expected_pct = (math.exp(pred_p50_ret) - 1.0) * 100.0
    upside_pct = (math.exp(pred_p90_ret) - 1.0) * 100.0
    downside_pct = (math.exp(pred_p10_ret) - 1.0) * 100.0

    expected_inr = pred_p50_price - ref_price
    upside_inr = max(0.0, pred_p90_price - ref_price)
    downside_inr = max(0.0, ref_price - pred_p10_price)
    floor_risk = max(downside_inr, ref_price * 0.001)
    asymmetry_ratio = round(upside_inr / floor_risk, 2)

    if mase is None:
        has_edge = False
        edge_status = "Unverified (run Walk-Forward Backtest to check edge vs. Random Walk)"
    elif mase < 0.95:
        has_edge = True
        edge_status = f"Validated edge (MASE {mase:.2f} < 1.00 vs. Random Walk)"
    elif mase < 1.0:
        has_edge = True
        edge_status = f"Marginal edge (MASE {mase:.2f} < 1.00 vs. Random Walk)"
    else:
        has_edge = False
        edge_status = f"Weak / no historical edge (MASE {mase:.2f} >= 1.00 vs. Random Walk)"

    if data_quality_flag == "BLOCKED":
        bias_label = "Blocked by Quality Gate"
        bias_tone = "red"
        conviction = "Blocked"
    elif expected_pct >= 0.40 and dir_prob_up >= 0.56:
        bias_label = "Bullish Research Bias"
        bias_tone = "green"
        conviction = "Moderate" if has_edge else "Low (Unverified / Weak Edge)"
    elif expected_pct <= -0.40 and dir_prob_up <= 0.44:
        bias_label = "Bearish Research Bias"
        bias_tone = "red"
        conviction = "Moderate" if has_edge else "Low (Unverified / Weak Edge)"
    else:
        bias_label = "Neutral / Range-Bound"
        bias_tone = "orange"
        conviction = "Neutral"

    if basis_z20 is not None:
        if basis_z20 <= -1.0:
            parity_stance = "Discount to Import Parity"
            parity_detail = f"MCX trades below typical landed COMEX+FX+Duty parity (Z={basis_z20:+.2f})."
        elif basis_z20 >= 1.0:
            parity_stance = "Premium to Import Parity"
            parity_detail = f"MCX trades rich relative to landed COMEX+FX+Duty parity (Z={basis_z20:+.2f})."
        else:
            parity_stance = "Near Fair Parity"
            parity_detail = f"MCX domestic basis is within normal range (Z={basis_z20:+.2f})."
    elif "domestic_basis_pct" in snap:
        bpct = snap["domestic_basis_pct"] * 100.0
        if bpct < -0.5:
            parity_stance = "Discount to Import Parity"
            parity_detail = f"Domestic basis is {bpct:+.2f}% below theoretical landed parity."
        elif bpct > 1.5:
            parity_stance = "Premium to Import Parity"
            parity_detail = f"Domestic basis is {bpct:+.2f}% above theoretical landed parity."
        else:
            parity_stance = "Near Fair Parity"
            parity_detail = f"Domestic basis stands at {bpct:+.2f}% vs. calculated landed parity."
    else:
        parity_stance = "Parity Unavailable"
        parity_detail = "Need both COMEX and USD/INR feeds to evaluate import parity."

    if data_quality_flag == "BLOCKED":
        summary = "Primary data freshness failed the Quality Gate; fix open defects before interpreting signals."
    elif bias_label == "Bullish Research Bias":
        edge_note = (
            "supported by out-of-sample MASE < 1.00."
            if has_edge
            else "however out-of-sample MASE does not yet confirm a beat over a random walk — treat cautiously."
        )
        summary = (
            f"Median forecast projects {expected_pct:+.2f}% ({expected_inr:+,.1f} {quote_unit}) "
            f"with {dir_prob_up * 100:.0f}% upside probability and {asymmetry_ratio:.2f}x P90/P10 asymmetry; "
            f"{edge_note}"
        )
    elif bias_label == "Bearish Research Bias":
        edge_note = (
            "supported by out-of-sample MASE < 1.00."
            if has_edge
            else "however out-of-sample MASE does not yet confirm a beat over a random walk — treat cautiously."
        )
        summary = (
            f"Median forecast projects {expected_pct:+.2f}% ({expected_inr:+,.1f} {quote_unit}) "
            f"with {(1.0 - dir_prob_up) * 100:.0f}% downside tilt; {edge_note}"
        )
    else:
        summary = (
            f"Expected return ({expected_pct:+.2f}%) and directional probability ({dir_prob_up * 100:.0f}% up) "
            f"sit near coin-flip / noise bands — range-bound regime with no clear directional tilt."
        )

    takeaways = [_format_driver_text(d, snap) for d in drivers[:5]]
    return {
        "bias_label": bias_label,
        "bias_tone": bias_tone,
        "conviction": conviction,
        "has_historical_edge": has_edge,
        "mase": mase,
        "edge_status": edge_status,
        "expected_pct": round(expected_pct, 3),
        "expected_inr": round(expected_inr, 2),
        "upside_pct": round(upside_pct, 3),
        "upside_inr": round(upside_inr, 2),
        "downside_pct": round(downside_pct, 3),
        "downside_inr": round(downside_inr, 2),
        "asymmetry_ratio": asymmetry_ratio,
        "dir_prob_up_pct": round(dir_prob_up * 100.0, 1),
        "parity_stance": parity_stance,
        "parity_detail": parity_detail,
        "summary": summary,
        "driver_takeaways": takeaways,
        "disclaimer": DISCLAIMER_TEXT,
    }
