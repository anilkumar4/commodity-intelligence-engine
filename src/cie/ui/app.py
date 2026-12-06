"""Streamlit multi-page Research Workbench entrypoint for Commodity Intelligence Engine (CIE)."""

from __future__ import annotations

from typing import Literal

import streamlit as st

from cie.ui.client import api_get, render_data_origin_badge


def main() -> None:
    st.set_page_config(
        page_title="Commodity Intelligence Engine",
        page_icon=":material/monitoring:",
        layout="wide",
    )

    inst_code, insts = api_get("/v1/instruments")
    if inst_code != 200 or not isinstance(insts, list) or not insts:
        st.title("Commodity Intelligence Engine", icon=":material/monitoring:")
        st.error(
            "Unable to reach the FastAPI backend or no instruments are configured. "
            "Start the API (`uvicorn cie.api.main:app --port 8000`) and refresh this page.",
            icon=":material/error:",
        )
        return

    inst_ids = [i["instrument_id"] for i in insts]
    inst_labels = {
        i["instrument_id"]: f"{i['commodity'].title()} ({i['venue']} · {i['quote_unit']})"
        for i in insts
    }

    with st.sidebar:
        st.caption("Research filters")
        selected_inst = st.selectbox(
            "Instrument",
            options=inst_ids,
            format_func=lambda iid: inst_labels.get(iid, iid),
            key="global_instrument_id",
        )
        selected_h = st.segmented_control(
            "Primary horizon",
            options=[1, 5, 20],
            default=5,
            format_func=lambda h: f"{h}D",
            key="global_horizon_td",
        )
        if selected_h is None:
            st.session_state["global_horizon_td"] = 5

        st.toggle("Live auto-refresh (60s)", value=False, key="global_auto_refresh")

        o_code, origin = api_get("/v1/data-origin")
        if o_code == 200 and isinstance(origin, dict):
            render_data_origin_badge(origin)

        h_code, health = api_get("/v1/data-health")
        if h_code == 200 and isinstance(health, dict):
            gate = str(health.get("overall_gate", "UNKNOWN"))
            gate_color: Literal["green", "orange", "red"] = (
                "green" if gate == "OK" else ("orange" if gate == "DEGRADED" else "red")
            )
            st.badge(f"Quality gate: {gate}", icon=":material/verified_user:", color=gate_color)

        st.caption(f"Selected: `{selected_inst}`")

    pages = [
        st.Page(
            "app_pages/overview.py",
            title="Overview & signal",
            icon=":material/monitoring:",
            url_path="overview",
            default=True,
            help=(
                "Live MCX prices, plain-English research signal bias, upside/downside asymmetry, "
                "and 1D/5D/20D forecast confidence fan."
            ),
        ),
        st.Page(
            "app_pages/live_data.py",
            title="Live data & pipeline",
            icon=":material/cloud_sync:",
            url_path="live_data",
            help=(
                "Extract live market and macro data, upload MCX Bhavcopy CSVs, run walk-forward "
                "backtests, and refresh daily predictions."
            ),
        ),
        st.Page(
            "app_pages/strategy_lab.py",
            title="Strategy & indicator lab",
            icon=":material/candlestick_chart:",
            url_path="strategy_lab",
            help=(
                "Design custom TradingView-style Pine formulas and technical/parity rules, plot signals "
                "on candlesticks, and backtest net returns after MCX transaction costs."
            ),
        ),
        st.Page(
            "app_pages/drivers.py",
            title="Forecast drivers",
            icon=":material/analytics:",
            url_path="drivers",
            help=(
                "Inspect statistical feature attribution, prior-vs-current input shifts, and matured "
                "forecast outcome comparisons."
            ),
        ),
        st.Page(
            "app_pages/scorecard.py",
            title="Models & performance",
            icon=":material/model_training:",
            url_path="scorecard",
            help=(
                "Inspect model architecture, hyperparameters, day-by-day forecast accuracy "
                "(directional hit rate and 80% coverage), and export immutable ledger rows."
            ),
        ),
        st.Page(
            "app_pages/diagnostics.py",
            title="Health & defects",
            icon=":material/health_and_safety:",
            url_path="diagnostics",
            help=(
                "Inspect source freshness, system diagnostics, and resolve open data quality or "
                "ingestion incidents."
            ),
        ),
    ]

    page = st.navigation(pages, position="top")
    st.title(page.title, icon=page.icon)
    page.run()


main()
