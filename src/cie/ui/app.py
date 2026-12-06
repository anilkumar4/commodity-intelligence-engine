"""Streamlit 4-Screen Research Workbench for Commodity Intelligence Engine (CIE)."""

from __future__ import annotations

import os
from typing import Any

import httpx
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

API_URL = os.getenv("CIE_API_URL", "http://127.0.0.1:8000")


def _api_get(path: str, params: dict[str, Any] | None = None) -> tuple[int, Any]:
    with httpx.Client(timeout=15.0) as client:
        resp = client.get(f"{API_URL}{path}", params=params)
        return resp.status_code, resp.json()


def main() -> None:
    st.set_page_config(page_title="Commodity Intelligence Engine (CIE)", layout="wide")
    st.title("Commodity Intelligence Engine (CIE)")
    st.caption("Stage A Local Probabilistic Research Workbench — Not Personalized Investment Advice")

    page = st.sidebar.radio(
        "Navigation",
        [
            "1. Overview Dashboard",
            "2. Forecast Detail & Drivers",
            "3. Model Scorecard & Ledger",
            "4. Data & Pipeline Health",
        ],
    )

    inst_code, insts = _api_get("/v1/instruments")
    if inst_code != 200 or not insts:
        st.error("Unable to connect to FastAPI backend or no instruments configured.")
        return
    inst_ids = [i["instrument_id"] for i in insts]
    instrument_id = st.sidebar.selectbox("Instrument", inst_ids)
    horizon_td = st.sidebar.selectbox("Horizon (Trading Days)", [1, 5, 20], index=1)

    if page == "1. Overview Dashboard":
        _render_overview(instrument_id, horizon_td)
    elif page == "2. Forecast Detail & Drivers":
        _render_forecast_detail(instrument_id, horizon_td)
    elif page == "3. Model Scorecard & Ledger":
        _render_scorecard(instrument_id, horizon_td)
    else:
        _render_data_health()


def _render_overview(instrument_id: str, horizon_td: int) -> None:
    st.subheader(f"Overview Dashboard — {instrument_id}")
    code_h, health = _api_get("/v1/data-health")
    gate = health.get("overall_gate", "UNKNOWN") if code_h == 200 else "UNKNOWN"
    st.info(f"Pipeline Data Health Gate: **{gate}** | As-of values use UTC persisted / IST displayed.")

    cols = st.columns(3)
    horizon_payloads: dict[int, dict[str, Any]] = {}
    for idx, h in enumerate([1, 5, 20]):
        st_code, payload = _api_get(
            "/v1/forecasts/latest",
            params={"instrument_id": instrument_id, "horizon_td": h, "role": "CHAMPION"},
        )
        with cols[idx]:
            if st_code == 503:
                st.error(f"{h}D Forecast BLOCKED: {payload.get('reason')}")
            elif st_code != 200:
                st.warning(f"{h}D Forecast unavailable")
            else:
                horizon_payloads[h] = payload
                pred = payload["prediction"]
                unit = payload["instrument"]["unit"]
                st.metric(
                    label=f"{h}-Day Forecast (Target: {payload['target_date']})",
                    value=f"{pred['p50_price']:,.1f} {unit}",
                    delta=f"P50: {pred['p50_ret'] * 100:+.2f}%",
                )
                st.write(
                    f"**Nominal 80% Interval:** [{pred['p10_price']:,.1f}, {pred['p90_price']:,.1f}] "
                    f"({pred['p10_ret'] * 100:+.2f}% .. {pred['p90_ret'] * 100:+.2f}%)"
                )
                st.caption(
                    f"Model: `{payload['model_version_id']}` | Quality: `{payload['data_quality_flag']}` | "
                    f"Contract: `{payload['instrument'].get('active_contract')}`"
                )

    m_code, mkt = _api_get(f"/v1/market-data/{instrument_id}", params={"limit": 120})
    if m_code == 200 and mkt.get("series"):
        df = pd.DataFrame(mkt["series"])
        latest = df.iloc[-1]
        c1, c2, c3 = st.columns(3)
        c1.metric("Observed MCX Settlement", f"{latest['settlement']:,.1f} {mkt['quote_unit']}")
        if latest.get("calculated_parity_inr") is not None:
            c2.metric("Calculated COMEX-INR Parity (Not Exchange Price)", f"{latest['calculated_parity_inr']:,.1f}")
            c3.metric("Implied Domestic Basis", f"{latest['domestic_basis_pct'] * 100:+.2f}%")

        fig = go.Figure()
        fig.add_trace(go.Scatter(x=df["session_date"], y=df["settlement"], name="Observed MCX Settlement"))
        if df["calculated_parity_inr"].notna().any():
            fig.add_trace(
                go.Scatter(
                    x=df["session_date"],
                    y=df["calculated_parity_inr"],
                    name="Calculated Parity (COMEX+FX+Duty)",
                    line={"dash": "dot"},
                )
            )
        if horizon_payloads:
            last_dt = str(latest["session_date"])
            last_px = float(latest["settlement"])
            pts = sorted(horizon_payloads.items(), key=lambda kv: kv[0])
            fan_x = [last_dt] + [p["target_date"] for _, p in pts]
            fan_p50 = [last_px] + [float(p["prediction"]["p50_price"]) for _, p in pts]
            fan_p90 = [last_px] + [float(p["prediction"]["p90_price"]) for _, p in pts]
            fan_p10 = [last_px] + [float(p["prediction"]["p10_price"]) for _, p in pts]
            fig.add_trace(go.Scatter(x=fan_x, y=fan_p90, mode="lines", line={"width": 0}, showlegend=False))
            fig.add_trace(
                go.Scatter(
                    x=fan_x,
                    y=fan_p10,
                    mode="lines",
                    fill="tonexty",
                    name="Forecast 80% Fan (P10-P90)",
                    line={"width": 0},
                )
            )
            fig.add_trace(go.Scatter(x=fan_x, y=fan_p50, mode="lines+markers", name="Forecast Median (P50)"))
        fig.update_layout(title=f"{instrument_id} — Observed MCX, Parity & Forecast Fan", height=420)
        st.plotly_chart(fig, use_container_width=True)

    if horizon_td in horizon_payloads:
        drivers = horizon_payloads[horizon_td].get("explanation", {}).get("top_drivers", [])
        if drivers:
            st.markdown(f"**Top Drivers ({horizon_td}D — Statistical Attribution, Not Causation)**")
            st.dataframe(pd.DataFrame(drivers), use_container_width=True)


def _render_forecast_detail(instrument_id: str, horizon_td: int) -> None:
    st.subheader(f"Forecast Detail & Attribution — {instrument_id} ({horizon_td}D)")
    st_code, latest = _api_get(
        "/v1/forecasts/latest",
        params={"instrument_id": instrument_id, "horizon_td": horizon_td, "role": "CHAMPION"},
    )
    if st_code != 200:
        st.warning(f"No active forecast available (HTTP {st_code}): {latest}")
        return

    _, detail = _api_get(f"/v1/forecasts/{latest['forecast_id']}")
    st.write(f"**Forecast ID:** `{latest['forecast_id']}` | **Status:** `{latest['status']}`")
    st.write(
        f"**Model Version:** `{latest['model_version_id']}` | "
        f"**Features:** `{detail['model_version']['feature_version']}` | "
        f"**Git:** `{detail['model_version']['git_commit']}`"
    )
    if detail.get("prior_p50_ret") is not None:
        st.info(
            f"Snapshot Comparison vs prior `{detail['prior_forecast_id']}`: "
            f"Prior P50 `{detail['prior_p50_ret'] * 100:+.2f}%` -> "
            f"Current P50 `{latest['prediction']['p50_ret'] * 100:+.2f}%`"
        )
    if detail.get("snapshot_diff"):
        st.markdown("**Input Snapshot Diff (Prior vs. Current)**")
        st.dataframe(pd.DataFrame(detail["snapshot_diff"]), use_container_width=True)
    st.markdown("**Top Statistical Drivers** *(Correlation attribution only — not proven causal effect)*")
    drivers = latest["explanation"]["top_drivers"]
    if drivers:
        st.dataframe(pd.DataFrame(drivers), use_container_width=True)
    if detail.get("outcome"):
        st.success(f"Matured Outcome: {detail['outcome']}")


def _render_scorecard(instrument_id: str, horizon_td: int) -> None:
    st.subheader(f"Model Scorecard & Tournament — {instrument_id} ({horizon_td}D)")
    mode = st.radio("Evaluation Mode", ["walk_forward", "live"], horizontal=True)
    code, data = _api_get(
        "/v1/scorecard", params={"instrument_id": instrument_id, "horizon_td": horizon_td, "mode": mode}
    )
    if code != 200:
        st.error(data)
        return

    if mode == "walk_forward":
        rows = data.get("rows", [])
        st.dataframe(pd.DataFrame(rows) if rows else pd.DataFrame(), use_container_width=True)
    else:
        summary = data.get("summary", [])
        st.markdown("### Champion vs. Shadow & Baseline Tournament")
        st.dataframe(pd.DataFrame(summary) if summary else pd.DataFrame(), use_container_width=True)
        ledger = data.get("ledger", [])
        if ledger:
            ldf = pd.DataFrame(ledger)
            st.markdown("### Immutable Scored Ledger")
            st.dataframe(ldf, use_container_width=True)
            st.download_button("Export Ledger CSV", ldf.to_csv(index=False), file_name="cie_ledger.csv")


def _render_data_health() -> None:
    st.subheader("Data & Pipeline Health")
    code, health = _api_get("/v1/data-health")
    if code != 200:
        st.error("Unable to load data health.")
        return
    st.metric("Overall Quality Gate", health["overall_gate"])
    st.markdown("### Source Licensing & Ingestion Cadence")
    st.dataframe(pd.DataFrame(health["sources"]), use_container_width=True)
    if health["recent_issues"]:
        st.markdown("### Recent Data Quality Issues")
        st.dataframe(pd.DataFrame(health["recent_issues"]), use_container_width=True)

    d_code, diag = _api_get("/v1/diagnostics")
    if d_code == 200:
        st.markdown(f"### System Diagnostics (`{diag['overall_status']}`)")
        st.dataframe(pd.DataFrame(diag["checks"]), use_container_width=True)

    f_code, defs = _api_get("/v1/defects")
    if f_code == 200 and defs.get("defects"):
        st.markdown(f"### Open Defects ({defs['open_count']})")
        st.dataframe(pd.DataFrame(defs["defects"]), use_container_width=True)


if __name__ == "__main__":
    main()
