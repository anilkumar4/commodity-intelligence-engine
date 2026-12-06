"""Forecast statistical attribution, snapshot diff, and outcome verification."""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from cie.ui.client import api_get, render_card_header

instrument_id: str = st.session_state.get("global_instrument_id", "MCX:GOLD:FRONT_CONTINUOUS")
horizon_td: int = int(st.session_state.get("global_horizon_td") or 5)

st.caption("Feature contribution weights (correlation attribution only, not proven causality) and prior-run diffs.")

st_code, latest = api_get(
    "/v1/forecasts/latest",
    params={"instrument_id": instrument_id, "horizon_td": horizon_td, "role": "CHAMPION"},
)
if st_code != 200 or not isinstance(latest, dict):
    st.warning(f"No active {horizon_td}D forecast available (HTTP {st_code}). Run pipeline refresh first.")
    st.stop()

d_code, detail = api_get(f"/v1/forecasts/{latest['forecast_id']}")
if d_code != 200 or not isinstance(detail, dict):
    st.error(f"Unable to load forecast detail for `{latest['forecast_id']}`.")
    st.stop()

with st.grid(4, gap="small"):
    st.metric("Forecast ID", latest["forecast_id"][-14:], border=True)
    st.metric("Model version", latest["model_version_id"], border=True)
    st.metric("Feature schema", detail["model_version"].get("feature_version") or "v1", border=True)
    st.metric("Quality flag", latest["data_quality_flag"], border=True)

drivers = latest.get("explanation", {}).get("top_drivers", [])
if drivers:
    ddf = pd.DataFrame(drivers)
    with st.container(border=True):
        render_card_header(
            "Top statistical drivers",
            "Signed horizontal bar chart showing relative feature contributions to the median projection.",
        )
        signed_vals = [round(float(r.get("contribution", 0.0)), 6) for _, r in ddf.iterrows()]
        bar_option: dict[str, Any] = {
            "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
            "grid": {"left": "3%", "right": "5%", "top": 20, "bottom": 24, "containLabel": True},
            "xAxis": {"type": "value"},
            "yAxis": {"type": "category", "data": ddf["feature"].astype(str).tolist(), "inverse": True},
            "series": [
                {
                    "name": "Contribution",
                    "type": "bar",
                    "data": signed_vals,
                }
            ],
        }
        st.echarts_chart(
            bar_option,
            height=300,
            key="drivers_importance_bar",
            alt=f"Horizontal bar chart of top feature contributions for {instrument_id} {horizon_td}D forecast.",
        )
    st.dataframe(
        ddf,
        hide_index=True,
        width="stretch",
        alt="Detailed statistical feature attribution table.",
    )

if detail.get("prior_p50_ret") is not None:
    st.info(
        f"Prior forecast `{detail['prior_forecast_id']}` projected "
        f"`{detail['prior_p50_ret'] * 100:+.2f}%` vs. current `{latest['prediction']['p50_ret'] * 100:+.2f}%`.",
        icon=":material/compare_arrows:",
    )

if detail.get("snapshot_diff"):
    with st.container(border=True):
        render_card_header("Input snapshot change vs. prior run")
        st.dataframe(
            pd.DataFrame(detail["snapshot_diff"]),
            hide_index=True,
            width="stretch",
            alt="Comparison table between prior and current model input snapshot values.",
        )

if detail.get("outcome"):
    with st.container(border=True):
        render_card_header("Matured forecast outcome")
        out = detail["outcome"]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Actual price", f"{out['actual_price']:,.1f}")
        c2.metric("Actual log return", f"{out['actual_log_ret'] * 100:+.2f}%")
        c3.metric("Pinball loss", f"{out['pinball_loss_mean']:.4f}")
        c4.metric("Inside 80% interval", "Yes" if out["covered_80pct"] else "No")
