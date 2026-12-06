"""MCX bullion contract tier specs (Gold/GoldM/Petal, Silver/SilverM/SilverMic) & risk sizing math."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class MCXContractVariant:
    variant_id: str
    commodity: str
    label: str
    lot_size_grams: float
    base_quote_grams: float
    approx_margin_pct: float
    tick_size_inr: float = 1.0

    @property
    def quote_multiplier(self) -> float:
        """Factor converting base quote price (INR/10g Gold or INR/1kg Silver) to full 1-lot value."""
        return self.lot_size_grams / self.base_quote_grams


MCX_VARIANTS: dict[str, MCXContractVariant] = {
    "GOLD": MCXContractVariant("GOLD", "GOLD", "Gold Standard (1 kg · quoted per 10g)", 1000.0, 10.0, 8.5),
    "GOLDM": MCXContractVariant("GOLDM", "GOLD", "Gold Mini (100g · quoted per 10g)", 100.0, 10.0, 8.5),
    "GOLDGUINEA": MCXContractVariant("GOLDGUINEA", "GOLD", "Gold Guinea (8g)", 8.0, 10.0, 8.5),
    "GOLDPETAL": MCXContractVariant("GOLDPETAL", "GOLD", "Gold Petal (1g)", 1.0, 10.0, 8.5),
    "SILVER": MCXContractVariant("SILVER", "SILVER", "Silver Standard (30 kg · INR/kg)", 30000.0, 1000.0, 16.0),
    "SILVERM": MCXContractVariant("SILVERM", "SILVER", "Silver Mini (5 kg · INR/kg)", 5000.0, 1000.0, 16.0),
    "SILVERMIC": MCXContractVariant("SILVERMIC", "SILVER", "Silver Micro (1 kg · INR/kg)", 1000.0, 1000.0, 16.0),
}


def list_variants_for_commodity(commodity: str) -> list[MCXContractVariant]:
    comm = commodity.upper()
    return [v for v in MCX_VARIANTS.values() if v.commodity == comm]


def compute_position_risk(
    *,
    variant_id: str,
    spot_price: float,
    p10_price: float | None = None,
    atr_14: float | None = None,
    max_risk_budget_inr: float = 25000.0,
) -> dict[str, Any]:
    """Compute educational 1-lot exposure, margin estimate, P10/ATR risk, and suggested lot count."""
    v = MCX_VARIANTS[variant_id]
    mult = v.quote_multiplier
    notional_per_lot = spot_price * mult
    est_margin_per_lot = notional_per_lot * (v.approx_margin_pct / 100.0)
    inr_per_quote_point = mult

    p10_loss_quote = max(0.0, spot_price - float(p10_price)) if p10_price is not None else spot_price * 0.02
    p10_loss_per_lot = max(1.0, p10_loss_quote * mult)
    atr_risk_per_lot = (float(atr_14) * mult) if atr_14 is not None else p10_loss_per_lot
    basis_risk = max(p10_loss_per_lot, atr_risk_per_lot)
    suggested_lots = int(math.floor(max(0.0, max_risk_budget_inr) / basis_risk)) if basis_risk > 0 else 0

    return {
        "variant_id": v.variant_id,
        "label": v.label,
        "notional_per_lot_inr": round(notional_per_lot, 2),
        "approx_margin_pct": v.approx_margin_pct,
        "est_initial_margin_inr": round(est_margin_per_lot, 2),
        "pnl_per_1_point_inr": round(inr_per_quote_point, 2),
        "p10_downside_per_lot_inr": round(p10_loss_per_lot, 2),
        "atr_14_1day_per_lot_inr": round(atr_risk_per_lot, 2),
        "suggested_max_lots": suggested_lots,
        "margin_required_for_suggested_inr": round(suggested_lots * est_margin_per_lot, 2),
        "note": "Educational position sizing math only — check live broker SPAN+ELM margins before trading.",
    }
