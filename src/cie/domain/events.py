"""Market context builder: MCX Tender Period warnings, customs duty regime, macro & seasonal watches."""

from __future__ import annotations

from datetime import date, timedelta
from typing import Any

from cie.domain.calendar import ExchangeCalendar
from cie.domain.models import PolicyRegime
from cie.quant.parity_engine import resolve_policy_regime


def _seasonal_indian_demand_context(as_of: date) -> tuple[str, str]:
    """Return seasonal Indian bullion physical demand regime for context."""
    m = as_of.month
    if m in (10, 11):
        return "Peak Festive / Dhanteras-Diwali Window", "Historically elevated domestic jewelry/bar restocking demand."
    if m in (4, 5):
        return "Akshaya Tritiya / Spring Wedding Window", "Seasonal Indian retail demand uptick typical in Apr-May."
    if m in (1, 2, 12):
        return "Winter Wedding & Budget Window", "Active wedding buying plus Union Budget policy sensitivity (Jan-Feb)."
    return (
        "Standard Off-Peak Physical Season",
        "Monsoon / mid-year physical demand relies mostly on global cues & dips.",
    )


def _next_cftc_release(as_of: date) -> date:
    # CFTC releases on Friday covering prior Tuesday
    days_ahead = (4 - as_of.weekday()) % 7
    return as_of + timedelta(days=days_ahead)


def _next_cbic_tariff_window(as_of: date) -> date:
    # CBIC Section 14(2) customs tariff value updates occur around 15th and month-end
    if as_of.day < 15:
        return date(as_of.year, as_of.month, 15)
    next_mo = date(as_of.year + (1 if as_of.month == 12 else 0), (as_of.month % 12) + 1, 1)
    return next_mo


def build_market_context(
    *,
    as_of_date: date,
    commodity: str,
    expiry_date: date | None,
    regimes: list[PolicyRegime],
    mcx_calendar: ExchangeCalendar,
    active_contract: str | None = None,
    opt_pcr_oi: float | None = None,
    tender_days: int = 3,
) -> dict[str, Any]:
    """Assemble duty regime, MCX Tender Period alert, macro watch dates, and options PCR context."""
    reg = resolve_policy_regime(as_of_date, commodity, regimes)
    total_customs_pct = round((reg.bcd_pct + reg.aidc_pct) * 100.0, 2)
    igst_pct = round(reg.igst_pct * 100.0, 2)

    tender_info: dict[str, Any] = {
        "active_contract": active_contract,
        "expiry_date": expiry_date.isoformat() if expiry_date else None,
        "trading_days_to_expiry": None,
        "trading_days_to_tender": None,
        "in_tender_window": False,
        "tender_warning": False,
        "tender_message": "Active expiry date unavailable.",
    }
    if expiry_date is not None:
        td_to_exp = mcx_calendar.trading_days_between(as_of_date, expiry_date)
        # Staggered delivery tender period covers final `tender_days` trading days ending on expiry_date
        td_to_tender = max(0, td_to_exp - (tender_days - 1))
        in_tender = td_to_exp <= (tender_days - 1)
        warn = td_to_exp <= (tender_days + 3)
        if in_tender:
            msg = (
                f"TENDER PERIOD ACTIVE ({td_to_exp} trading days to expiry {expiry_date.isoformat()}): "
                "Compulsory delivery & steep margin ramps apply; roll to next month."
            )
        elif warn:
            msg = (
                f"Tender period starts in {td_to_tender} trading day(s) "
                f"(expiry {expiry_date.isoformat()}). Prepare contract rollover."
            )
        else:
            msg = f"{td_to_exp} trading days to expiry ({expiry_date.isoformat()}); tender starts in {td_to_tender} td."
        tender_info = {
            "active_contract": active_contract,
            "expiry_date": expiry_date.isoformat(),
            "trading_days_to_expiry": td_to_exp,
            "trading_days_to_tender": td_to_tender,
            "in_tender_window": in_tender,
            "tender_warning": warn,
            "tender_message": msg,
        }

    season_label, season_note = _seasonal_indian_demand_context(as_of_date)
    next_cftc = _next_cftc_release(as_of_date)
    next_cbic = _next_cbic_tariff_window(as_of_date)

    if opt_pcr_oi is None:
        pcr_stance = "Options PCR unavailable (upload full MCX Bhavcopy with OPTFUT rows)"
    elif opt_pcr_oi >= 1.2:
        pcr_stance = f"Elevated Put OI Support (PCR={opt_pcr_oi:.2f})"
    elif opt_pcr_oi <= 0.7:
        pcr_stance = f"Heavy Call OI Overhead / Resistance (PCR={opt_pcr_oi:.2f})"
    else:
        pcr_stance = f"Balanced Options Positioning (PCR={opt_pcr_oi:.2f})"

    return {
        "as_of_date": as_of_date.isoformat(),
        "commodity": commodity,
        "duty_regime": {
            "regime_id": reg.regime_id,
            "customs_duty_pct": total_customs_pct,
            "igst_pct": igst_pct,
            "notification_ref": reg.notification_ref,
        },
        "tender": tender_info,
        "events": [
            {
                "event": "MCX Front Contract Tender / Expiry",
                "target_date": expiry_date.isoformat() if expiry_date else "N/A",
                "note": tender_info["tender_message"],
            },
            {
                "event": "CFTC Disaggregated COT Release",
                "target_date": next_cftc.isoformat(),
                "note": "Weekly Managed Money positioning published Friday 15:30 ET.",
            },
            {
                "event": "CBIC Customs Tariff Value Revision Window",
                "target_date": next_cbic.isoformat(),
                "note": "Fortnightly Section 14(2) USD tariff base update for bullion imports.",
            },
        ],
        "seasonality": {"label": season_label, "note": season_note},
        "options_pcr": {"pcr_oi": opt_pcr_oi, "stance": pcr_stance},
    }
