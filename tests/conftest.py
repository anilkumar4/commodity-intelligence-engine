"""Shared deterministic offline fixtures for CIE unit, integration, ML-leakage, and E2E tests."""

from __future__ import annotations

import shutil
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cie.config import CIESettings, load_calendars, load_policy_regimes
from cie.domain.calendar import ExchangeCalendar
from cie.domain.units import usd_per_oz_to_inr_per_unit
from cie.quant.parity_engine import resolve_policy_regime


@pytest.fixture()
def tmp_cie_settings(tmp_path: Path) -> CIESettings:
    root = tmp_path / "repo"
    root.mkdir()
    shutil.copytree(Path("config"), root / "config")
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    return CIESettings(
        cie_env="test",
        cie_root_dir=root,
        cie_data_dir=data_dir,
        cie_db_path=data_dir / "db" / "cie_ledger.db",
    )


@pytest.fixture()
def synthetic_market_and_macro(tmp_cie_settings: CIESettings) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate 360 trading days of realistic MCX GOLD/SILVER + COMEX + FX + Treasury + CFTC data."""
    cals = load_calendars(tmp_cie_settings.config_dir)
    mcx_cal = cals["MCX"]
    regimes = load_policy_regimes(tmp_cie_settings.config_dir)

    rng = np.random.default_rng(123)
    end_d = date(2026, 12, 4)
    start_d = end_d - timedelta(days=560)
    days: list[date] = []
    c = start_d
    while c <= end_d:
        if mcx_cal.is_trading_day(c):
            days.append(c)
        c += timedelta(days=1)
    days = days[-360:]

    mkt_rows = []
    macro_rows = []
    px_g = 2400.0
    px_s = 28.5
    fx = 83.5
    tips = 1.9
    ust10 = 4.2
    ust2 = 4.4

    for d in days:
        tips += float(rng.normal(0, 0.015))
        ust10 += float(rng.normal(0, 0.015))
        ust2 += float(rng.normal(0, 0.015))
        fx *= float(np.exp(rng.normal(0.0001, 0.0018)))
        px_g *= float(np.exp(rng.normal(0.0002, 0.007)))
        px_s *= float(np.exp(rng.normal(0.0002, 0.011)))

        reg = resolve_policy_regime(d, "GOLD", regimes)
        g_inr = usd_per_oz_to_inr_per_unit(px_g, fx, 10.0, reg.bcd_pct, reg.aidc_pct, igst_pct=0.0)
        s_inr = usd_per_oz_to_inr_per_unit(px_s, fx, 1000.0, reg.bcd_pct, reg.aidc_pct, igst_pct=0.0)

        for comm, inst_id, px in (
            ("GOLD", "MCX:GOLD:FRONT_CONTINUOUS", g_inr),
            ("SILVER", "MCX:SILVER:FRONT_CONTINUOUS", s_inr),
        ):
            # Include both front and next month contracts to exercise deterministic roll!
            m1_exp = date(d.year + (1 if d.month == 12 else 0), (d.month % 12) + 1, 28)
            m2_m = ((d.month + 1) % 12) + 1
            m2_y = d.year + (1 if d.month >= 11 else 0)
            m2_exp = date(m2_y, m2_m, 28)
            for exp_d, mult in ((m1_exp, 1.0), (m2_exp, 1.003)):
                cid = f"MCX:{comm}:{exp_d.strftime('%Y%m%d')}"
                p = px * mult
                sp = abs(float(rng.normal(0, 0.003))) * p
                mkt_rows.append(
                    {
                        "obs_id": f"{cid}:{d.isoformat()}",
                        "contract_id": cid,
                        "instrument_id": inst_id,
                        "expiry_date": exp_d,
                        "session_date": d,
                        "open": p,
                        "high": p + sp,
                        "low": max(1.0, p - sp),
                        "close": p,
                        "settlement": p,
                        "volume": 10000,
                        "open_interest": 20000,
                        "source_id": "mcx_bhavcopy",
                        "ingested_at_utc": datetime.now(UTC),
                    }
                )

        pub_cx = ExchangeCalendar.comex_settlement_utc(d)
        pub_fx = datetime(d.year, d.month, d.day, 22, 0, tzinfo=UTC)
        for sid, val, src, pub in (
            ("COMEX_GOLD_USD_OZ", px_g, "comex_databento", pub_cx),
            ("COMEX_SILVER_USD_OZ", px_s, "comex_databento", pub_cx),
            ("USDINR_DAILY", fx, "alpha_fx", pub_fx),
            ("UST_10Y", ust10, "us_treasury", pub_fx),
            ("UST_2Y", ust2, "us_treasury", pub_fx),
            ("TIPS_10Y_REAL", tips, "us_treasury", pub_fx),
        ):
            macro_rows.append(
                {
                    "macro_id": f"{sid}:{d.isoformat()}",
                    "series_id": sid,
                    "observation_date": d,
                    "published_at_utc": pub,
                    "vintage_id": "v0",
                    "value": float(val),
                    "source_id": src,
                }
            )
        if d.weekday() == 1:
            pub_cot = ExchangeCalendar.cftc_release_utc(d)
            for comm in ("GOLD", "SILVER"):
                macro_rows.append(
                    {
                        "macro_id": f"CFTC_MM_NET_PCT_OI_{comm}:{d.isoformat()}",
                        "series_id": f"CFTC_MM_NET_PCT_OI_{comm}",
                        "observation_date": d,
                        "published_at_utc": pub_cot,
                        "vintage_id": "v0",
                        "value": float(np.clip(rng.normal(0.15, 0.05), -0.5, 0.5)),
                        "source_id": "cftc_cot",
                    }
                )

    return pd.DataFrame(mkt_rows), pd.DataFrame(macro_rows)
