"""Adapters package."""

from cie.adapters.base import SourceAdapter, assert_ml_training_allowed
from cie.adapters.ibja_spot import IBJASpotAdapter
from cie.adapters.macro_feeds import (
    AlphaVantageFXAdapter,
    BLSMacroAdapter,
    CFTCCOTAdapter,
    ComexDatabentoAdapter,
    FrankfurterFXAdapter,
    FRBG17Adapter,
    FRBH10Adapter,
    StooqGlobalBullionAdapter,
    USTreasuryYieldAdapter,
    WorldBankPinkSheetAdapter,
)
from cie.adapters.mcx_bhavcopy import AngelSmartAPIAdapter, MCXBhavcopyAdapter, MCXMarketWatchAdapter

__all__ = [
    "AlphaVantageFXAdapter",
    "AngelSmartAPIAdapter",
    "BLSMacroAdapter",
    "CFTCCOTAdapter",
    "ComexDatabentoAdapter",
    "FRBG17Adapter",
    "FRBH10Adapter",
    "FrankfurterFXAdapter",
    "IBJASpotAdapter",
    "MCXBhavcopyAdapter",
    "MCXMarketWatchAdapter",
    "SourceAdapter",
    "StooqGlobalBullionAdapter",
    "USTreasuryYieldAdapter",
    "WorldBankPinkSheetAdapter",
    "assert_ml_training_allowed",
]
