"""Adapters for COMEX (Databento), Alpha Vantage FX_DAILY, US Treasury XML, FRB, BLS, CFTC, WB."""

from __future__ import annotations

import csv
import io
import json
import re
import xml.etree.ElementTree as ET
from datetime import UTC, date, datetime, time, timedelta
from typing import Any

import httpx

from cie.adapters.base import SourceAdapter
from cie.domain.calendar import ExchangeCalendar
from cie.domain.errors import SourceAdapterTransientError
from cie.domain.models import DataSourcePolicy


class AlphaVantageFXAdapter(SourceAdapter):
    """Daily USD/INR FX_DAILY adapter (1 call/day within free 25 req/day; ML-legal)."""

    source_id = "alpha_fx"

    def __init__(self, policy: DataSourcePolicy, api_key: str = "") -> None:
        super().__init__(policy)
        self.api_key = api_key

    def fetch_raw(self, start_date: date, end_date: date) -> bytes:
        outputsize = "full" if (end_date - start_date).days > 90 else "compact"
        try:
            with httpx.Client(timeout=20.0) as client:
                resp = client.get(
                    "https://www.alphavantage.co/query",
                    params={
                        "function": "FX_DAILY",
                        "from_symbol": "USD",
                        "to_symbol": "INR",
                        "outputsize": outputsize,
                        "apikey": self.api_key,
                    },
                )
                if resp.status_code >= 500 or resp.status_code == 429:
                    raise SourceAdapterTransientError(f"AlphaVantage HTTP {resp.status_code}")
                resp.raise_for_status()
                return resp.content
        except httpx.HTTPError as exc:
            raise SourceAdapterTransientError(f"AlphaVantage FX failed: {exc}") from exc

    def parse_raw(self, raw_bytes: bytes) -> list[dict[str, Any]]:
        payload = json.loads(raw_bytes.decode("utf-8"))
        series = payload.get("Time Series FX (Daily)", {})
        rows: list[dict[str, Any]] = []
        for dt_str, vals in series.items():
            obs_date = date.fromisoformat(dt_str)
            # Daily FX daily bar closes 22:00 UTC (17:00 ET FX rollover)
            pub_utc = datetime.combine(obs_date, time(22, 0), tzinfo=UTC)
            rows.append(
                {
                    "macro_id": f"USDINR:{obs_date.isoformat()}",
                    "series_id": "USDINR_DAILY",
                    "observation_date": obs_date,
                    "published_at_utc": pub_utc,
                    "vintage_id": "v0",
                    "value": float(vals["4. close"]),
                    "source_id": self.source_id,
                }
            )
        return rows


class FrankfurterFXAdapter(SourceAdapter):
    """Zero-key ECB reference USD/INR daily rates via Frankfurter API (open-source, ML-legal)."""

    source_id = "frankfurter_fx"

    def fetch_raw(self, start_date: date, end_date: date) -> bytes:
        base_url = "https://api.frankfurter.app"
        if start_date >= end_date:
            url = f"{base_url}/{end_date.isoformat()}"
        else:
            url = f"{base_url}/{start_date.isoformat()}..{end_date.isoformat()}"
        try:
            with httpx.Client(timeout=20.0, follow_redirects=True) as client:
                resp = client.get(url, params={"base": "USD", "symbols": "INR"})
                if resp.status_code >= 500 or resp.status_code == 429:
                    raise SourceAdapterTransientError(f"Frankfurter HTTP {resp.status_code}")
                resp.raise_for_status()
                return resp.content
        except httpx.HTTPError as exc:
            raise SourceAdapterTransientError(f"Frankfurter FX failed: {exc}") from exc

    def parse_raw(self, raw_bytes: bytes) -> list[dict[str, Any]]:
        payload = json.loads(raw_bytes.decode("utf-8"))
        rates = payload.get("rates", {})
        rows: list[dict[str, Any]] = []
        # Single-date response: {"date": "2026-12-04", "rates": {"INR": 84.5}}
        if "INR" in rates and isinstance(rates["INR"], int | float):
            obs_date = date.fromisoformat(str(payload["date"])[:10])
            pub_utc = datetime.combine(obs_date, time(15, 0), tzinfo=UTC)
            rows.append(
                {
                    "macro_id": f"USDINR:{obs_date.isoformat()}",
                    "series_id": "USDINR_DAILY",
                    "observation_date": obs_date,
                    "published_at_utc": pub_utc,
                    "vintage_id": "v0",
                    "value": float(rates["INR"]),
                    "source_id": self.source_id,
                }
            )
            return rows

        # Time-series response: {"rates": {"2026-12-03": {"INR": 84.4}, ...}}
        for dt_str, vals in sorted(rates.items()):
            if not isinstance(vals, dict) or "INR" not in vals:
                continue
            obs_date = date.fromisoformat(str(dt_str)[:10])
            pub_utc = datetime.combine(obs_date, time(15, 0), tzinfo=UTC)
            rows.append(
                {
                    "macro_id": f"USDINR:{obs_date.isoformat()}",
                    "series_id": "USDINR_DAILY",
                    "observation_date": obs_date,
                    "published_at_utc": pub_utc,
                    "vintage_id": "v0",
                    "value": float(vals["INR"]),
                    "source_id": self.source_id,
                }
            )
        return rows


class USTreasuryYieldAdapter(SourceAdapter):
    """U.S. Dept. of the Treasury Nominal & TIPS Real Yield Curve XML adapter (Public Domain)."""

    source_id = "us_treasury"

    def __init__(self, policy: DataSourcePolicy, data_type: str = "daily_treasury_real_yield_curve") -> None:
        super().__init__(policy)
        self.data_type = data_type

    def fetch_raw(self, start_date: date, end_date: date) -> bytes:
        url = "https://home.treasury.gov/resource-center/data-chart-center/interest-rates/pages/xml"
        try:
            with httpx.Client(timeout=25.0) as client:
                resp = client.get(
                    url,
                    params={"data": self.data_type, "field_tdr_date_value": str(end_date.year)},
                )
                if resp.status_code >= 500 or resp.status_code == 429:
                    raise SourceAdapterTransientError(f"Treasury XML HTTP {resp.status_code}")
                resp.raise_for_status()
                return resp.content
        except httpx.HTTPError as exc:
            raise SourceAdapterTransientError(f"Treasury XML failed: {exc}") from exc

    def parse_raw(self, raw_bytes: bytes) -> list[dict[str, Any]]:
        root = ET.fromstring(raw_bytes.decode("utf-8"))
        rows: list[dict[str, Any]] = []
        for entry in root.iter():
            if not entry.tag.endswith("properties"):
                continue
            fields: dict[str, str] = {}
            for child in entry:
                tag = child.tag.split("}")[-1]
                if child.text is not None:
                    fields[tag] = child.text.strip()
            dt_raw = fields.get("NEW_DATE", "")
            if not dt_raw:
                continue
            obs_date = datetime.fromisoformat(dt_raw[:10]).date()
            # Treasury CMT yields publish ~21:30 UTC
            pub_utc = datetime.combine(obs_date, time(21, 30), tzinfo=UTC)
            for key, series_id in (
                ("TC_10YEAR", "TIPS_10Y_REAL"),
                ("BC_10YEAR", "UST_10Y"),
                ("BC_2YEAR", "UST_2Y"),
            ):
                if key in fields and fields[key]:
                    rows.append(
                        {
                            "macro_id": f"{series_id}:{obs_date.isoformat()}",
                            "series_id": series_id,
                            "observation_date": obs_date,
                            "published_at_utc": pub_utc,
                            "vintage_id": "v0",
                            "value": float(fields[key]),
                            "source_id": self.source_id,
                        }
                    )
        return rows


class CFTCCOTAdapter(SourceAdapter):
    """U.S. CFTC Disaggregated COT (72hh-3qpy) with strict Friday 15:30 ET release lag."""

    source_id = "cftc_cot"
    ENDPOINT = "https://publicreporting.cftc.gov/resource/72hh-3qpy.json"

    def fetch_raw(self, start_date: date, end_date: date) -> bytes:
        where = (
            f"report_date_as_yyyy_mm_dd >= '{start_date.isoformat()}' "
            f"AND report_date_as_yyyy_mm_dd <= '{end_date.isoformat()}' "
            "AND commodity_name in ('GOLD', 'SILVER')"
        )
        try:
            with httpx.Client(timeout=25.0) as client:
                resp = client.get(self.ENDPOINT, params={"$where": where, "$limit": 5000})
                if resp.status_code >= 500 or resp.status_code == 429:
                    raise SourceAdapterTransientError(f"CFTC Socrata HTTP {resp.status_code}")
                resp.raise_for_status()
                return resp.content
        except httpx.HTTPError as exc:
            raise SourceAdapterTransientError(f"CFTC fetch failed: {exc}") from exc

    def parse_raw(self, raw_bytes: bytes) -> list[dict[str, Any]]:
        payload = json.loads(raw_bytes.decode("utf-8"))
        rows: list[dict[str, Any]] = []
        for item in payload:
            comm = str(item.get("commodity_name", "")).upper()
            if comm not in {"GOLD", "SILVER"}:
                continue
            tue_date = date.fromisoformat(str(item["report_date_as_yyyy_mm_dd"])[:10])
            pub_utc = ExchangeCalendar.cftc_release_utc(tue_date)
            oi = float(item.get("open_interest_all") or 0.0)
            mm_long = float(item.get("m_money_positions_long_all") or 0.0)
            mm_short = float(item.get("m_money_positions_short_all") or 0.0)
            net_pct_oi = (mm_long - mm_short) / oi if oi > 0 else 0.0
            series_id = f"CFTC_MM_NET_PCT_OI_{comm}"
            rows.append(
                {
                    "macro_id": f"{series_id}:{tue_date.isoformat()}",
                    "series_id": series_id,
                    "observation_date": tue_date,
                    "published_at_utc": pub_utc,
                    "vintage_id": "v0",
                    "value": net_pct_oi,
                    "source_id": self.source_id,
                }
            )
        return rows


class ComexDatabentoAdapter(SourceAdapter):
    """COMEX GC/SI EOD ohlcv-1d adapter (Databento GLBX.MDP3 T+1 or fixture CSV)."""

    source_id = "comex_databento"

    def __init__(self, policy: DataSourcePolicy, api_key: str = "") -> None:
        super().__init__(policy)
        self.api_key = api_key

    def fetch_raw(self, start_date: date, end_date: date) -> bytes:
        # Uses Databento HTTP historical timeseries endpoint for ohlcv-1d
        try:
            with httpx.Client(timeout=30.0) as client:
                resp = client.post(
                    "https://hist.databento.com/v0/timeseries.get_range",
                    auth=(self.api_key, ""),
                    data={
                        "dataset": "GLBX.MDP3",
                        "symbols": "GC.c.0,SI.c.0",
                        "stype_in": "continuous",
                        "schema": "ohlcv-1d",
                        "encoding": "csv",
                        "start": start_date.isoformat(),
                        "end": end_date.isoformat(),
                    },
                )
                if resp.status_code >= 500 or resp.status_code == 429:
                    raise SourceAdapterTransientError(f"Databento HTTP {resp.status_code}")
                resp.raise_for_status()
                return resp.content
        except httpx.HTTPError as exc:
            raise SourceAdapterTransientError(f"Databento COMEX failed: {exc}") from exc

    def parse_raw(self, raw_bytes: bytes) -> list[dict[str, Any]]:
        text = raw_bytes.decode("utf-8-sig")
        reader = csv.DictReader(io.StringIO(text))
        rows: list[dict[str, Any]] = []
        for row in reader:
            sym = row.get("symbol", "").upper()
            comm = "GOLD" if sym.startswith("GC") else "SILVER" if sym.startswith("SI") else ""
            if not comm:
                continue
            obs_date = date.fromisoformat(str(row.get("ts_event") or row["date"])[:10])
            pub_utc = ExchangeCalendar.comex_settlement_utc(obs_date)
            series_id = f"COMEX_{comm}_USD_OZ"
            rows.append(
                {
                    "macro_id": f"{series_id}:{obs_date.isoformat()}",
                    "series_id": series_id,
                    "observation_date": obs_date,
                    "published_at_utc": pub_utc,
                    "vintage_id": "v0",
                    "value": float(row["close"]),
                    "source_id": self.source_id,
                }
            )
        return rows


class FRBH10Adapter(SourceAdapter):
    """Federal Reserve Board H.10 Broad US Dollar Index adapter (Public Domain)."""

    source_id = "frb_h10"
    URL = "https://www.federalreserve.gov/releases/h10/summary/jrxwtfb_nb.htm"

    def fetch_raw(self, start_date: date, end_date: date) -> bytes:
        try:
            with httpx.Client(timeout=25.0, follow_redirects=True) as client:
                resp = client.get(self.URL)
                if resp.status_code >= 500 or resp.status_code == 429:
                    raise SourceAdapterTransientError(f"FRB H.10 HTTP {resp.status_code}")
                resp.raise_for_status()
                return resp.content
        except httpx.HTTPError as exc:
            raise SourceAdapterTransientError(f"FRB H.10 fetch failed: {exc}") from exc

    @staticmethod
    def _parse_h10_date(dt_str: str) -> date | None:
        dt_clean = dt_str.strip()
        for fmt in ("%d-%b-%y", "%d-%b-%Y"):
            try:
                return datetime.strptime(dt_clean.title(), fmt).date()
            except ValueError:
                continue
        try:
            return date.fromisoformat(dt_clean[:10])
        except ValueError:
            return None

    def parse_raw(self, raw_bytes: bytes) -> list[dict[str, Any]]:
        text = raw_bytes.decode("utf-8-sig", errors="replace")
        obs_pairs: list[tuple[date, float]] = []

        if "<tr" in text.lower():
            for dt_raw, val_raw in re.findall(
                r"<tr[^>]*>\s*<t[hd][^>]*>\s*([^<]+?)\s*</t[hd]>\s*<t[hd][^>]*>\s*([^<]+?)\s*</t[hd]>",
                text,
                flags=re.IGNORECASE,
            ):
                val_s = val_raw.strip()
                if not val_s or val_s in {"ND", "NA", "."}:
                    continue
                obs_dt = self._parse_h10_date(dt_raw)
                if obs_dt is None:
                    continue
                try:
                    obs_pairs.append((obs_dt, float(val_s)))
                except ValueError:
                    continue
        elif "," in text.splitlines()[0] if text.strip() else False:
            reader = csv.DictReader(io.StringIO(text))
            for row in reader:
                dt_str = (row.get("date") or row.get("Time Period") or "").strip()
                val_str = (row.get("DTWEXBGS") or row.get("value") or "").strip()
                if not dt_str or not val_str or val_str in {"ND", "NA", "."}:
                    continue
                obs_dt = self._parse_h10_date(dt_str)
                if obs_dt is None:
                    continue
                try:
                    obs_pairs.append((obs_dt, float(val_str)))
                except ValueError:
                    continue
        else:
            for line in text.splitlines():
                m = re.match(r"^\s*(\d{1,2}-[A-Za-z]{3}-\d{2,4})\s+([0-9]+(?:\.[0-9]+)?)\s*$", line)
                if m:
                    obs_dt = self._parse_h10_date(m.group(1))
                    if obs_dt is not None:
                        obs_pairs.append((obs_dt, float(m.group(2))))

        rows: list[dict[str, Any]] = []
        for obs_date, val in obs_pairs:
            # H.10 publishes weekly on Monday ~21:15 UTC covering prior week
            days_to_mon = (7 - obs_date.weekday()) % 7 or 7
            pub_date = obs_date + timedelta(days=days_to_mon)
            pub_utc = datetime.combine(pub_date, time(21, 15), tzinfo=UTC)
            rows.append(
                {
                    "macro_id": f"FRB_BROAD_USD:{obs_date.isoformat()}",
                    "series_id": "FRB_BROAD_USD",
                    "observation_date": obs_date,
                    "published_at_utc": pub_utc,
                    "vintage_id": "v0",
                    "value": float(val),
                    "source_id": self.source_id,
                }
            )
        return rows


class FRBG17Adapter(SourceAdapter):
    """Federal Reserve Board G.17 Industrial Production CSV adapter (Silver industrial demand proxy)."""

    source_id = "frb_g17"
    URL = "https://www.federalreserve.gov/releases/g17/related_data/US3_IP.csv"

    def fetch_raw(self, start_date: date, end_date: date) -> bytes:
        try:
            with httpx.Client(timeout=25.0, follow_redirects=True) as client:
                resp = client.get(self.URL)
                if resp.status_code >= 500 or resp.status_code == 429:
                    raise SourceAdapterTransientError(f"FRB G.17 HTTP {resp.status_code}")
                resp.raise_for_status()
                return resp.content
        except httpx.HTTPError as exc:
            raise SourceAdapterTransientError(f"FRB G.17 fetch failed: {exc}") from exc

    def parse_raw(self, raw_bytes: bytes) -> list[dict[str, Any]]:
        text = raw_bytes.decode("utf-8-sig")
        lines = text.splitlines()
        parsed: list[tuple[date, float]] = []

        header_idx = next((i for i, ln in enumerate(lines) if ln.startswith("INDICATOR,")), None)
        if header_idx is not None:
            reader = csv.DictReader(io.StringIO("\n".join(lines[header_idx:])))
            for row in reader:
                if (row.get("INDICATOR") or "").strip() != "AIP_SA_IX":
                    continue
                for col, val_str in row.items():
                    if not col or not re.match(r"^\d{4}-\d{2}$", col.strip()):
                        continue
                    v_clean = (val_str or "").strip()
                    if not v_clean or v_clean in {"ND", "NA", "."}:
                        continue
                    try:
                        yr, mo = map(int, col.strip().split("-"))
                        parsed.append((date(yr, mo, 1), float(v_clean)))
                    except ValueError:
                        continue
                break
        else:
            reader = csv.DictReader(io.StringIO(text))
            for row in reader:
                dt_str = (row.get("observation_date") or row.get("date") or "").strip()
                val_str = (row.get("INDPRO") or row.get("B50001") or row.get("value") or "").strip()
                if not dt_str or not val_str or val_str in {"ND", "NA", "."}:
                    continue
                parsed.append((date.fromisoformat(dt_str[:10]), float(val_str)))

        parsed.sort(key=lambda x: x[0])
        rows: list[dict[str, Any]] = []
        for idx, (obs_date, val) in enumerate(parsed):
            yoy = (val / parsed[idx - 12][1] - 1.0) * 100.0 if idx >= 12 and parsed[idx - 12][1] > 0 else 0.0
            # G.17 monthly IP releases mid-following-month (~45 days lag conservatively)
            pub_utc = datetime.combine(obs_date + timedelta(days=45), time(14, 15), tzinfo=UTC)
            rows.append(
                {
                    "macro_id": f"FRB_IP_YOY:{obs_date.isoformat()}",
                    "series_id": "FRB_IP_YOY",
                    "observation_date": obs_date,
                    "published_at_utc": pub_utc,
                    "vintage_id": "v0",
                    "value": float(yoy),
                    "source_id": self.source_id,
                }
            )
        return rows


class BLSMacroAdapter(SourceAdapter):
    """U.S. Bureau of Labor Statistics v2 API adapter (CPI YoY, Public Domain)."""

    source_id = "bls_macro"

    def __init__(self, policy: DataSourcePolicy, api_key: str = "") -> None:
        super().__init__(policy)
        self.api_key = api_key

    def fetch_raw(self, start_date: date, end_date: date) -> bytes:
        payload: dict[str, Any] = {
            "seriesid": ["CUSR0000SA0"],
            "startyear": str(max(2005, start_date.year - 1)),
            "endyear": str(end_date.year),
        }
        if self.api_key:
            payload["registrationkey"] = self.api_key
        try:
            with httpx.Client(timeout=25.0) as client:
                resp = client.post("https://api.bls.gov/publicAPI/v2/timeseries/data/", json=payload)
                if resp.status_code >= 500 or resp.status_code == 429:
                    raise SourceAdapterTransientError(f"BLS HTTP {resp.status_code}")
                resp.raise_for_status()
                return resp.content
        except httpx.HTTPError as exc:
            raise SourceAdapterTransientError(f"BLS fetch failed: {exc}") from exc

    def parse_raw(self, raw_bytes: bytes) -> list[dict[str, Any]]:
        payload = json.loads(raw_bytes.decode("utf-8"))
        series_list = payload.get("Results", {}).get("series", [])
        if not series_list:
            return []
        obs_pts: list[tuple[date, float]] = []
        for item in series_list[0].get("data", []):
            period = str(item.get("period", ""))
            if not period.startswith("M") or period == "M13":
                continue
            try:
                yr = int(item["year"])
                mo = int(period[1:])
                val = float(item["value"])
            except (KeyError, TypeError, ValueError):
                continue
            obs_pts.append((date(yr, mo, 1), val))
        obs_pts.sort(key=lambda x: x[0])
        rows: list[dict[str, Any]] = []
        from datetime import timedelta

        for idx, (obs_date, val) in enumerate(obs_pts):
            yoy = (val / obs_pts[idx - 12][1] - 1.0) * 100.0 if idx >= 12 and obs_pts[idx - 12][1] > 0 else 0.0
            # CPI releases ~13th of following month at 13:30 UTC (43d conservative lag from month start)
            pub_utc = datetime.combine(obs_date + timedelta(days=43), time(13, 30), tzinfo=UTC)
            rows.append(
                {
                    "macro_id": f"BLS_CPI_YOY:{obs_date.isoformat()}",
                    "series_id": "BLS_CPI_YOY",
                    "observation_date": obs_date,
                    "published_at_utc": pub_utc,
                    "vintage_id": "v0",
                    "value": float(yoy),
                    "source_id": self.source_id,
                }
            )
        return rows


class WorldBankPinkSheetAdapter(SourceAdapter):
    """World Bank Commodity Markets Pink Sheet Excel adapter (CC BY 4.0)."""

    source_id = "world_bank"
    URL = "https://thedocs.worldbank.org/en/doc/5d903e848db1d1b83e0ec8f744e55570-0350012021/related/CMO-Historical-Data-Monthly.xlsx"

    def fetch_raw(self, start_date: date, end_date: date) -> bytes:
        try:
            with httpx.Client(timeout=30.0, follow_redirects=True) as client:
                resp = client.get(self.URL)
                if resp.status_code >= 500 or resp.status_code == 429:
                    raise SourceAdapterTransientError(f"World Bank HTTP {resp.status_code}")
                resp.raise_for_status()
                return resp.content
        except httpx.HTTPError as exc:
            raise SourceAdapterTransientError(f"World Bank fetch failed: {exc}") from exc

    def parse_raw(self, raw_bytes: bytes) -> list[dict[str, Any]]:
        from datetime import timedelta

        import pandas as _pd

        xl = _pd.read_excel(io.BytesIO(raw_bytes), sheet_name="Monthly Prices", skiprows=4)
        rows: list[dict[str, Any]] = []
        date_col = xl.columns[0]
        for _, r in xl.iterrows():
            raw_m = str(r[date_col]).strip()
            if "M" not in raw_m:
                continue
            try:
                yr_s, mo_s = raw_m.split("M")
                obs_date = date(int(yr_s), int(mo_s), 1)
            except Exception:
                continue
            pub_utc = datetime.combine(obs_date + timedelta(days=35), time(15, 0), tzinfo=UTC)
            for col_name, sid in (("Gold", "WB_GOLD_USD_OZ"), ("Silver", "WB_SILVER_USD_OZ")):
                if col_name in xl.columns and _pd.notna(r[col_name]):
                    try:
                        val = float(r[col_name])
                    except (TypeError, ValueError):
                        continue
                    rows.append(
                        {
                            "macro_id": f"{sid}:{obs_date.isoformat()}",
                            "series_id": sid,
                            "observation_date": obs_date,
                            "published_at_utc": pub_utc,
                            "vintage_id": "v0",
                            "value": val,
                            "source_id": self.source_id,
                        }
                    )
        return rows


class StooqGlobalBullionAdapter(SourceAdapter):
    """Zero-key daily COMEX Gold/Silver futures fallback via Stooq CSV (gc.f, si.f)."""

    source_id = "stooq_comex"
    BASE_URL = "https://stooq.com/q/d/l/"

    def __init__(self, policy: DataSourcePolicy, symbol: str = "gc.f") -> None:
        super().__init__(policy)
        self.symbol = symbol.lower()

    def fetch_raw(self, start_date: date, end_date: date) -> bytes:
        params = {
            "s": self.symbol,
            "d1": start_date.strftime("%Y%m%d"),
            "d2": end_date.strftime("%Y%m%d"),
            "i": "d",
        }
        try:
            with httpx.Client(
                timeout=20.0,
                follow_redirects=True,
                headers={"User-Agent": "Mozilla/5.0 (compatible; CIE-StageA-Research/1.0)"},
            ) as client:
                resp = client.get(self.BASE_URL, params=params)
                if resp.status_code >= 500 or resp.status_code == 429 or resp.status_code == 403:
                    raise SourceAdapterTransientError(f"Stooq HTTP {resp.status_code} for {self.symbol}")
                resp.raise_for_status()
                text_head = resp.text.lstrip()[:200]
                if "Date,Open,High,Low,Close" not in text_head:
                    if "requires javascript" in text_head.lower() or "<html" in text_head.lower():
                        raise SourceAdapterTransientError(
                            f"Stooq blocked automated CSV fetch for {self.symbol} (anti-bot JS gate); "
                            "set DATABENTO_API_KEY in .env for live COMEX EOD."
                        )
                    raise SourceAdapterTransientError(
                        f"Stooq returned non-CSV response for {self.symbol} (missing header)."
                    )
                return resp.content
        except httpx.HTTPError as exc:
            raise SourceAdapterTransientError(f"Stooq fetch failed for {self.symbol}: {exc}") from exc

    def parse_raw(self, raw_bytes: bytes) -> list[dict[str, Any]]:
        text = raw_bytes.decode("utf-8-sig")
        reader = csv.DictReader(io.StringIO(text))
        comm = "GOLD" if self.symbol.startswith("gc") else "SILVER"
        series_id = f"COMEX_{comm}_USD_OZ"
        rows: list[dict[str, Any]] = []
        for row in reader:
            dt_str = (row.get("Date") or "").strip()
            close_str = (row.get("Close") or "").strip()
            if not dt_str or not close_str:
                continue
            try:
                obs_date = date.fromisoformat(dt_str[:10])
                val = float(close_str)
            except ValueError:
                continue
            if val <= 0:
                continue
            rows.append(
                {
                    "macro_id": f"{series_id}:{obs_date.isoformat()}",
                    "series_id": series_id,
                    "observation_date": obs_date,
                    "published_at_utc": ExchangeCalendar.comex_settlement_utc(obs_date),
                    "vintage_id": "v0",
                    "value": val,
                    "source_id": self.source_id,
                }
            )
        return rows
