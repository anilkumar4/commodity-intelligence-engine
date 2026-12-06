"""MCX India Bhavcopy CSV adapter & Angel One SmartAPI candle adapter."""

from __future__ import annotations

import csv
import io
from datetime import UTC, date, datetime
from typing import Any

import httpx

from cie.adapters.base import SourceAdapter
from cie.domain.errors import SourceAdapterTransientError
from cie.domain.models import DataSourcePolicy


def _parse_mcx_date(raw: str) -> date:
    raw = raw.strip()
    for fmt in ("%d-%b-%Y", "%Y-%m-%d", "%d/%m/%Y", "%d%b%Y"):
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
