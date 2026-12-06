"""MCX India Bhavcopy CSV adapter, Market Watch live snapshot adapter & Angel SmartAPI adapter."""

from __future__ import annotations

import csv
import io
import json
from datetime import UTC, date, datetime
from typing import Any
from zoneinfo import ZoneInfo

import httpx

from cie.adapters.base import SourceAdapter
from cie.domain.calendar import ExchangeCalendar
from cie.domain.errors import SourceAdapterTransientError
from cie.domain.models import DataSourcePolicy

IST = ZoneInfo("Asia/Kolkata")


def _parse_mcx_date(raw: str) -> date:
    raw = raw.strip()
    for fmt in ("%d-%b-%Y", "%d%b%Y", "%Y-%m-%d", "%d/%m/%Y", "%d %b %Y"):
        try:
            return datetime.strptime(raw.upper(), fmt).date()
        except ValueError:
            continue
    raise ValueError(f"Unrecognized MCX date format: {raw}")


class MCXBhavcopyAdapter(SourceAdapter):
    """Parser and downloader for MCX daily EOD Bhavcopy CSVs (GOLD & SILVER)."""

    source_id = "mcx_bhavcopy"

    def __init__(
        self,
        policy: DataSourcePolicy,
        target_symbols: set[str] | None = None,
        base_url: str = "https://www.mcxindia.com/backpage.aspx/GetDateWiseBhavCopy",
    ) -> None:
        super().__init__(policy)
        self.target_symbols = target_symbols or {"GOLD", "SILVER"}
        self.base_url = base_url

    def fetch_raw(self, start_date: date, end_date: date) -> bytes:
        """Fetch MCX Bhavcopy payload via HTTP (stage-A personal research)."""
        try:
            with httpx.Client(timeout=20.0) as client:
                resp = client.get(
                    self.base_url,
                    params={"from": start_date.isoformat(), "to": end_date.isoformat()},
                )
                if resp.status_code >= 500 or resp.status_code == 429:
                    raise SourceAdapterTransientError(f"MCX HTTP {resp.status_code}")
                resp.raise_for_status()
                return resp.content
        except httpx.HTTPError as exc:
            raise SourceAdapterTransientError(f"MCX fetch failed: {exc}") from exc

    def parse_raw(self, raw_bytes: bytes) -> list[dict[str, Any]]:
        """Parse MCX Bhavcopy CSV text into canonical observation dicts."""
        text = raw_bytes.decode("utf-8-sig")
        reader = csv.DictReader(io.StringIO(text))
        now_utc = datetime.now(UTC)
        records: list[dict[str, Any]] = []
        for row in reader:
            norm = {k.strip().lower().replace(" ", "_"): (v or "").strip() for k, v in row.items() if k}
            inst_type = norm.get("instrument_name", norm.get("instrument", "FUTCOM"))
            symbol = norm.get("symbol", "").upper()
            if inst_type != "FUTCOM" or symbol not in self.target_symbols:
                continue
            session_dt = _parse_mcx_date(norm.get("date") or norm.get("trade_date", ""))
            expiry_dt = _parse_mcx_date(norm["expiry_date"])
            instrument_id = f"MCX:{symbol}:FRONT_CONTINUOUS"
            contract_id = f"MCX:{symbol}:{expiry_dt.strftime('%Y%m%d')}"
            close_px = float(norm.get("close") or norm.get("close_price") or norm["settlement_price"])
            settle_px = float(norm.get("settlement_price") or norm.get("settle_price") or close_px)
            records.append(
                {
                    "obs_id": f"{contract_id}:{session_dt.isoformat()}",
                    "contract_id": contract_id,
                    "instrument_id": instrument_id,
                    "expiry_date": expiry_dt,
                    "session_date": session_dt,
                    "open": float(norm.get("open") or norm.get("open_price") or close_px),
                    "high": float(norm.get("high") or norm.get("high_price") or close_px),
                    "low": float(norm.get("low") or norm.get("low_price") or close_px),
                    "close": close_px,
                    "settlement": settle_px,
                    "volume": int(float(norm.get("volume") or norm.get("volume_(lots)") or 0)),
                    "open_interest": int(float(norm.get("open_interest") or norm.get("oi") or 0)),
                    "source_id": self.source_id,
                    "ingested_at_utc": now_utc,
                }
            )
        return records

    def parse_options_summary(self, raw_bytes: bytes) -> list[dict[str, Any]]:
        """Extract daily MCX OPTFUT Put-Call OI Ratio (PCR) into PIT macro observation dicts."""
        text = raw_bytes.decode("utf-8-sig")
        reader = csv.DictReader(io.StringIO(text))
        agg: dict[tuple[str, date], dict[str, float]] = {}
        for row in reader:
            norm = {k.strip().lower().replace(" ", "_"): (v or "").strip() for k, v in row.items() if k}
            inst_type = norm.get("instrument_name", norm.get("instrument", "")).upper()
            symbol = norm.get("symbol", "").upper()
            if inst_type != "OPTFUT" or symbol not in self.target_symbols:
                continue
            opt_type = norm.get("option_type", norm.get("opt_type", "")).upper()
            if opt_type not in {"CE", "PE"}:
                continue
            dt_str = norm.get("date") or norm.get("trade_date", "")
            if not dt_str:
                continue
            session_dt = _parse_mcx_date(dt_str)
            oi_val = float(norm.get("open_interest") or norm.get("oi") or 0.0)
            bucket = agg.setdefault((symbol, session_dt), {"CE": 0.0, "PE": 0.0})
            bucket[opt_type] += max(0.0, oi_val)

        out: list[dict[str, Any]] = []
        for (symbol, session_dt), oi_map in sorted(agg.items()):
            ce = oi_map["CE"]
            pe = oi_map["PE"]
            if ce <= 0 and pe <= 0:
                continue
            pcr = pe / max(ce, 1.0)
            sid = f"MCX_OPT_PCR_OI_{symbol}"
            out.append(
                {
                    "macro_id": f"{sid}:{session_dt.isoformat()}",
                    "series_id": sid,
                    "observation_date": session_dt,
                    "published_at_utc": ExchangeCalendar.mcx_close_utc(session_dt),
                    "vintage_id": "v0",
                    "value": round(float(pcr), 4),
                    "source_id": self.source_id,
                }
            )
        return out


class AngelSmartAPIAdapter(SourceAdapter):
    """Personal broker EOD candle adapter (backup MCX historical feed via SmartAPI getCandleData)."""

    source_id = "angel_smartapi"

    def __init__(self, policy: DataSourcePolicy, api_key: str = "", jwt_token: str = "") -> None:
        super().__init__(policy)
        self.api_key = api_key
        self.jwt_token = jwt_token

    def fetch_raw(self, start_date: date, end_date: date) -> bytes:
        import json as _json

        if not self.api_key or not self.jwt_token:
            raise SourceAdapterTransientError("Angel SmartAPI credentials/session token not configured.")
        payload = {
            "exchange": "MCX",
            "symboltoken": "GOLD",
            "interval": "ONE_DAY",
            "fromdate": f"{start_date.isoformat()} 09:00",
            "todate": f"{end_date.isoformat()} 23:55",
        }
        try:
            with httpx.Client(timeout=20.0) as client:
                resp = client.post(
                    "https://apiconnect.angelone.in/rest/secure/angelbroking/historical/v1/getCandleData",
                    headers={"X-PrivateKey": self.api_key, "Authorization": f"Bearer {self.jwt_token}"},
                    json=payload,
                )
                if resp.status_code >= 500 or resp.status_code == 429:
                    raise SourceAdapterTransientError(f"SmartAPI HTTP {resp.status_code}")
                resp.raise_for_status()
                return resp.content
        except httpx.HTTPError as exc:
            raise SourceAdapterTransientError(f"SmartAPI fetch failed: {exc}") from exc
        return _json.dumps({}).encode("utf-8")

    def parse_raw(self, raw_bytes: bytes) -> list[dict[str, Any]]:
        import json as _json

        body = _json.loads(raw_bytes.decode("utf-8"))
        candles = body.get("data", [])
        symbol = str(body.get("symbol", "GOLD")).upper()
        expiry_dt = _parse_mcx_date(str(body.get("expiry_date", "2026-12-31")))
        instrument_id = f"MCX:{symbol}:FRONT_CONTINUOUS"
        contract_id = f"MCX:{symbol}:{expiry_dt.strftime('%Y%m%d')}"
        now_utc = datetime.now(UTC)
        rows: list[dict[str, Any]] = []
        for c in candles:
            # SmartAPI format: [timestamp, open, high, low, close, volume]
            s_dt = datetime.fromisoformat(str(c[0])[:10]).date()
            close_px = float(c[4])
            rows.append(
                {
                    "obs_id": f"{contract_id}:{s_dt.isoformat()}",
                    "contract_id": contract_id,
                    "instrument_id": instrument_id,
                    "expiry_date": expiry_dt,
                    "session_date": s_dt,
                    "open": float(c[1]),
                    "high": float(c[2]),
                    "low": float(c[3]),
                    "close": close_px,
                    "settlement": close_px,
                    "volume": int(c[5]) if len(c) > 5 else 0,
                    "open_interest": int(c[6]) if len(c) > 6 else 0,
                    "source_id": self.source_id,
                    "ingested_at_utc": now_utc,
                }
            )
        return rows


class MCXMarketWatchAdapter(SourceAdapter):
    """Live MCX Market Watch JSON snapshot extractor (zero-key; Stage-A personal research)."""

    source_id = "mcx_marketwatch"
    ENDPOINT = "https://www.mcxindia.com/backpage.aspx/GetMarketWatch"

    def __init__(
        self,
        policy: DataSourcePolicy,
        target_symbols: set[str] | None = None,
        endpoint: str = ENDPOINT,
    ) -> None:
        super().__init__(policy)
        self.target_symbols = target_symbols or {"GOLD", "SILVER"}
        self.endpoint = endpoint

    def fetch_raw(self, start_date: date, end_date: date) -> bytes:
        headers = {
            "Origin": "https://www.mcxindia.com",
            "Referer": "https://www.mcxindia.com/market-data/market-watch",
            "X-Requested-With": "XMLHttpRequest",
            "Content-Type": "application/json; charset=UTF-8",
            "Accept": "application/json, text/javascript, */*; q=0.01",
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
            ),
        }
        try:
            with httpx.Client(timeout=20.0, follow_redirects=True) as client:
                resp = client.post(self.endpoint, headers=headers, json={})
                if resp.status_code in {403, 404, 429} or resp.status_code >= 500:
                    raise SourceAdapterTransientError(
                        f"MCX MarketWatch HTTP {resp.status_code}; upload official MCX Bhavcopy CSV in UI instead."
                    )
                resp.raise_for_status()
                body_text = resp.text.lstrip()
                if not body_text.startswith("{") and not body_text.startswith("["):
                    raise SourceAdapterTransientError(
                        "MCX MarketWatch returned non-JSON response (possible anti-bot gate); "
                        "upload MCX Bhavcopy CSV manually."
                    )
                return resp.content
        except httpx.HTTPError as exc:
            raise SourceAdapterTransientError(f"MCX MarketWatch failed: {exc}") from exc

    def parse_raw(self, raw_bytes: bytes) -> list[dict[str, Any]]:
        payload = json.loads(raw_bytes.decode("utf-8"))
        inner = payload.get("d", payload) if isinstance(payload, dict) else payload
        if isinstance(inner, str):
            inner = json.loads(inner)
        if isinstance(inner, dict):
            items = inner.get("Data") or inner.get("data") or []
        elif isinstance(inner, list):
            items = inner
        else:
            items = []

        now_utc = datetime.now(UTC)
        fallback_dt = datetime.now(IST).date()
        records: list[dict[str, Any]] = []
        for item in items:
            if not isinstance(item, dict):
                continue
            norm = {str(k).strip().lower(): v for k, v in item.items()}
            symbol = str(norm.get("symbol") or norm.get("productname") or "").strip().upper()
            inst_type = str(norm.get("instrumentname") or norm.get("instrument") or "FUTCOM").strip().upper()
            if inst_type != "FUTCOM" or symbol not in self.target_symbols:
                continue
            exp_raw = str(norm.get("expirydate") or norm.get("expiry_date") or norm.get("expiry") or "").strip()
            if not exp_raw:
                continue
            try:
                expiry_dt = _parse_mcx_date(exp_raw)
            except ValueError:
                continue

            dt_raw = str(norm.get("ddate") or norm.get("tradedate") or norm.get("date") or "").strip()
            if dt_raw:
                try:
                    session_dt = _parse_mcx_date(dt_raw[:11])
                except ValueError:
                    session_dt = fallback_dt
            else:
                session_dt = fallback_dt

            ltp = float(norm.get("ltp") or 0.0)
            close_px = float(norm.get("close") or norm.get("prevclose") or ltp)
            settle_px = ltp if ltp > 0 else close_px
            if settle_px <= 0:
                continue
            open_px = float(norm.get("open") or settle_px)
            if open_px <= 0:
                open_px = settle_px
            high_px = max(float(norm.get("high") or settle_px), open_px, settle_px)
            low_px = float(norm.get("low") or settle_px)
            if low_px <= 0:
                low_px = min(open_px, settle_px)
            low_px = min(low_px, open_px, settle_px)

            instrument_id = f"MCX:{symbol}:FRONT_CONTINUOUS"
            contract_id = f"MCX:{symbol}:{expiry_dt.strftime('%Y%m%d')}"
            records.append(
                {
                    "obs_id": f"{contract_id}:{session_dt.isoformat()}",
                    "contract_id": contract_id,
                    "instrument_id": instrument_id,
                    "expiry_date": expiry_dt,
                    "session_date": session_dt,
                    "open": open_px,
                    "high": high_px,
                    "low": low_px,
                    "close": settle_px,
                    "settlement": settle_px,
                    "volume": int(float(norm.get("volume") or norm.get("volumeinthousands") or 0)),
                    "open_interest": int(float(norm.get("openinterest") or norm.get("oi") or 0)),
                    "source_id": self.source_id,
                    "ingested_at_utc": now_utc,
                }
            )
        return records
