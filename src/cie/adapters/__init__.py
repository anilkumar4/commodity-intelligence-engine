"""Adapters package."""

from cie.adapters.base import SourceAdapter, assert_ml_training_allowed
from cie.adapters.macro_feeds import (
    AlphaVantageFXAdapter,
    BLSMacroAdapter,
    CFTCCOTAdapter,
    ComexDatabentoAdapter,
    FRBG17Adapter,
    FRBH10Adapter,
    USTreasuryYieldAdapter,
    WorldBankPinkSheetAdapter,
)
from cie.adapters.mcx_bhavcopy import AngelSmartAPIAdapter, MCXBhavcopyAdapter

__all__ = [
    "AlphaVantageFXAdapter",
    "AngelSmartAPIAdapter",
    "BLSMacroAdapter",
    "CFTCCOTAdapter",
    "ComexDatabentoAdapter",
    "FRBG17Adapter",
    "FRBH10Adapter",
    "MCXBhavcopyAdapter",
    "SourceAdapter",
    "USTreasuryYieldAdapter",
    "WorldBankPinkSheetAdapter",
    "assert_ml_training_allowed",
]
