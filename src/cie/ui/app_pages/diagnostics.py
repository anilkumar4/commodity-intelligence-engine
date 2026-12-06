"""Source cadence, system diagnostics, and open quality defect management."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from cie.ui.client import api_get, api_post, render_card_header

st.caption("Monitor ML licensing compliance, feed freshness, system health checks, and resolve open defects.")

code, health = api_get("/v1/data-health")
if code != 200 or not isinstance(health, dict):
    st.error("Unable to load data health from backend API.")
    st.stop()

d_code, diag = api_get("/v1/diagnostics")
f_code, defs = api_get("/v1/defects")

with st.grid(3, gap="small"):
    st.metric("Overall quality gate", str(health.get("overall_gate", "UNKNOWN")), border=True)
    st.metric(
        "System diagnostics",
        str(diag.get("overall_status", "UNKNOWN")) if d_code == 200 else "UNKNOWN",
        border=True,
    )
    st.metric(
        "Open quality defects",
        int(defs.get("open_count", 0)) if f_code == 200 else 0,
        border=True,
    )

with st.container(border=True):
    render_card_header("Configured data sources & latest ingestion runs")
    sources = health.get("sources", [])
    if sources:
        st.dataframe(
            pd.DataFrame(sources),
            hide_index=True,
            width="stretch",
            column_config={
                "allow_ml_training": st.column_config.CheckboxColumn("ML permitted"),
                "allow_commercial_display": st.column_config.CheckboxColumn("Commercial display"),
                "rows_upserted": st.column_config.NumberColumn("Rows upserted", format="%d"),
            },
            alt="Table of configured market and macro data sources with licensing flags and last run status.",
        )

if d_code == 200 and diag.get("checks"):
    with st.container(border=True):
        render_card_header("Non-destructive runtime diagnostics")
        st.dataframe(
            pd.DataFrame(diag["checks"]),
            hide_index=True,
            width="stretch",
            alt="Diagnostic checks for configuration schemas, SQLite WAL triggers, Parquet stores, and secret safety.",
        )

if f_code == 200 and defs.get("defects"):
    defects_list = defs["defects"]
    with st.container(border=True):
        render_card_header("Open defects awaiting resolution")
        st.dataframe(
            pd.DataFrame(defects_list),
            hide_index=True,
            width="stretch",
            alt="Open data quality or ingestion defects logged in SQLite.",
        )
        issue_ids = [str(d["issue_id"]) for d in defects_list]
        c_sel, c_note, c_btn = st.columns([2, 3, 2], vertical_alignment="bottom")
        with c_sel:
            chosen_id = st.selectbox("Defect ID", options=issue_ids, key="defect_resolve_id")
        with c_note:
            note = st.text_input("Resolution note", value="resolved_from_ui", key="defect_resolve_note")
        with c_btn:
            if st.button("Resolve defect", icon=":material/task_alt:", key="btn_resolve_defect", width="stretch"):
                r_code, r_res = api_post(f"/v1/actions/defects/{chosen_id}/resolve", {"note": note})
                if r_code == 200:
                    st.success(f"Resolved `{chosen_id}`.")
                    st.rerun()
                else:
                    st.error(f"Resolve failed: {r_res}")

if health.get("recent_issues"):
    with st.container(border=True):
        render_card_header("Recent quality audit history")
        st.dataframe(
            pd.DataFrame(health["recent_issues"]),
            hide_index=True,
            width="stretch",
            alt="Recent quality gate warnings, degrades, and blocks.",
        )
