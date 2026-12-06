"""IBJA (India Bullion and Jewellers Association) official physical spot benchmark adapter (Display-only)."""

from __future__ import annotations

import html
import json
import re
from datetime import date, datetime
from typing import Any

import httpx

from cie.adapters.base import SourceAdapter
from cie.domain.errors import SourceAdapterTransientError
from cie.domain.models import DataSourcePolicy


def _parse_ibja_date(raw: str) -> date:
    raw = raw.strip()
    for fmt in ("%d/%m/%Y", "%Y-%m-%d", "%d-%m-%Y"):
        try:
            return datetime.strptime(raw, fmt).date()
        except ValueError:
            continue
    raise ValueError(f"Unrecognized IBJA date format: {raw}")


class IBJASpotAdapter(SourceAdapter):
    """Fetches daily Indian physical spot rates (Gold 999/995/916/750 & Silver 999) from ibjarates.com."""

    source_id = "ibja_spot"
    URL = "https://ibjarates.com/"

    def __init__(self, policy: DataSourcePolicy, url: str = URL) -> None:
        super().__init__(policy)
        self.url = url

    def fetch_raw(self, start_date: date, end_date: date) -> bytes:
        try:
            with httpx.Client(
                timeout=20.0,
                follow_redirects=True,
                headers={"User-Agent": "Mozilla/5.0 (compatible; CIE-StageA-Display/1.0)"},
            ) as client:
                resp = client.get(self.url)
                if resp.status_code >= 500 or resp.status_code == 429 or resp.status_code == 403:
                    raise SourceAdapterTransientError(f"IBJA HTTP {resp.status_code}")
                resp.raise_for_status()
                if "HdnGold" not in resp.text and "GoldRatesCompare999" not in resp.text:
                    raise SourceAdapterTransientError("IBJA response missing rate tables/JSON.")
                return resp.content
        except httpx.HTTPError as exc:
            raise SourceAdapterTransientError(f"IBJA fetch failed: {exc}") from exc

    def parse_raw(self, raw_bytes: bytes) -> list[dict[str, Any]]:
        text = raw_bytes.decode("utf-8", errors="replace")
        # Extract embedded historical series from HdnGold and HdnSilver inputs
        gold_json: dict[str, Any] = {}
        silver_json: dict[str, Any] = {}

        m_gold = re.search(r"""id="HdnGold"[^>]*value=(?:"([^"]+)"|'([^']+)')""", text)
        if m_gold:
            raw_g = m_gold.group(1) or m_gold.group(2)
            gold_json = json.loads(html.unescape(raw_g))
        m_silver = re.search(r"""id="HdnSilver"[^>]*value=(?:"([^"]+)"|'([^']+)')""", text)
        if m_silver:
            raw_s = m_silver.group(1) or m_silver.group(2)
            silver_json = json.loads(html.unescape(raw_s))

        by_date: dict[date, dict[str, Any]] = {}
        g_labels = gold_json.get("labels", [])
        g_999 = gold_json.get("purity999", [])
        g_916 = gold_json.get("purity916", [])
        for dt_s, v999, v916 in zip(g_labels, g_999, g_916, strict=False):
            try:
                obs_dt = _parse_ibja_date(str(dt_s))
            except ValueError:
                continue
            v999_f = float(v999)
            v916_f = float(v916)
            by_date.setdefault(obs_dt, {"session_date": obs_dt})
            by_date[obs_dt]["gold_999_10g"] = v999_f
            by_date[obs_dt]["gold_995_10g"] = round(v999_f * (995.0 / 999.0), 2)
            by_date[obs_dt]["gold_916_10g"] = v916_f
            by_date[obs_dt]["gold_750_10g"] = round(v999_f * (750.0 / 999.0), 2)

        s_labels = silver_json.get("labels", [])
        s_999 = silver_json.get("silverRate", [])
        for dt_s, v_silver in zip(s_labels, s_999, strict=False):
            try:
                obs_dt = _parse_ibja_date(str(dt_s))
            except ValueError:
                continue
            v_sil_f = float(v_silver)
            by_date.setdefault(obs_dt, {"session_date": obs_dt})
            by_date[obs_dt]["silver_999_1kg"] = v_sil_f
            by_date[obs_dt]["silver_925_1kg"] = round(v_sil_f * (925.0 / 999.0), 2)

        # Override latest date with exact published compare spans if present (per 1g * 10 = per 10g)
        if by_date:
            latest_dt = max(by_date.keys())
            span_999 = re.search(r'id="GoldRatesCompare999"[^>]*>\s*([0-9,.]+)', text)
            span_995 = re.search(r'id="GoldRatesCompare995"[^>]*>\s*([0-9,.]+)', text)
            span_916 = re.search(r'id="GoldRatesCompare916"[^>]*>\s*([0-9,.]+)', text)
            span_750 = re.search(r'id="GoldRatesCompare750"[^>]*>\s*([0-9,.]+)', text)
            if span_999:
                v = float(span_999.group(1).replace(",", "")) * 10.0
                if v > 0:
                    by_date[latest_dt]["gold_999_10g"] = v
            if span_995:
                v = float(span_995.group(1).replace(",", "")) * 10.0
                if v > 0:
                    by_date[latest_dt]["gold_995_10g"] = v
            if span_916:
                v = float(span_916.group(1).replace(",", "")) * 10.0
                if v > 0:
                    by_date[latest_dt]["gold_916_10g"] = v
            if span_750:
                v = float(span_750.group(1).replace(",", "")) * 10.0
                if v > 0:
                    by_date[latest_dt]["gold_750_10g"] = v

        rows = sorted(by_date.values(), key=lambda r: r["session_date"])
        for r in rows:
            r["source_id"] = self.source_id
        return rows
