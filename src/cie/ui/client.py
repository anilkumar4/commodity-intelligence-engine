"""Shared HTTP client & UI presentation helpers for CIE Streamlit pages."""

from __future__ import annotations

import os
from typing import Any

import httpx
import streamlit as st


def get_api_url() -> str:
    return os.getenv("CIE_API_URL", "http://127.0.0.1:8000").rstrip("/")


def _is_local_url(url: str) -> bool:
    return url.startswith(("http://127.0.0.1", "http://localhost"))


def api_get(path: str, params: dict[str, Any] | None = None, timeout: float = 15.0) -> tuple[int, Any]:
    url = f"{get_api_url()}{path}"
    try:
        with httpx.Client(timeout=timeout, trust_env=not _is_local_url(url)) as client:
            resp = client.get(url, params=params)
            try:
                return resp.status_code, resp.json()
            except ValueError:
                return resp.status_code, {"detail": resp.text}
    except httpx.HTTPError as exc:
        return 503, {"detail": f"Backend API unreachable at {get_api_url()}: {exc}"}


def api_post(path: str, json_body: dict[str, Any] | None = None, timeout: float = 120.0) -> tuple[int, Any]:
    url = f"{get_api_url()}{path}"
    try:
        with httpx.Client(timeout=timeout, trust_env=not _is_local_url(url)) as client:
            resp = client.post(url, json=json_body or {})
            try:
                return resp.status_code, resp.json()
            except ValueError:
                return resp.status_code, {"detail": resp.text}
    except httpx.HTTPError as exc:
        return 503, {"detail": f"Backend API unreachable at {get_api_url()}: {exc}"}


def render_data_origin_badge(origin: dict[str, Any]) -> None:
    mode = str(origin.get("mode", "EMPTY"))
    latest_dt = origin.get("latest_mcx_date") or "none"
    if mode == "LIVE_ONLY":
        st.badge("Live feeds active", icon=":material/sensors:", color="green")
    elif mode == "HYBRID_DEMO_PLUS_LIVE":
        st.badge("Hybrid: demo + live feeds", icon=":material/sync:", color="blue")
    elif mode == "SYNTHETIC_DEMO":
        st.badge("Synthetic demo history", icon=":material/science:", color="orange")
    else:
        st.badge("No market data yet", icon=":material/database:", color="red")
    st.caption(
        f"Latest MCX session: {latest_dt} | "
        f"Market rows: {origin.get('market_rows', 0):,} | "
        f"Macro rows: {origin.get('macro_rows', 0):,}"
    )


def render_card_header(title: str, subtitle: str = "") -> None:
    st.markdown(f"**{title}**")
    if subtitle:
        st.caption(subtitle)
