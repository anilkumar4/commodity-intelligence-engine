"""Live runtime data extraction, CSV upload, backtest & pipeline control."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from cie.ui.client import api_get, api_post, render_card_header, render_data_origin_badge

instrument_id: str = st.session_state.get("global_instrument_id", "MCX:GOLD:FRONT_CONTINUOUS")
horizon_td: int = int(st.session_state.get("global_horizon_td") or 5)

st.caption(
    "Extract live public and keyed market feeds at runtime, upload MCX Bhavcopy CSVs, "
    "or execute walk-forward backtests directly from the workbench."
)

o_code, origin = api_get("/v1/data-origin")
if o_code == 200 and isinstance(origin, dict):
    with st.container(border=True):
        render_card_header("Current dataset provenance")
        render_data_origin_badge(origin)

col_left, col_right = st.columns(2, gap="medium")

with col_left, st.container(border=True):
    render_card_header(
        "1. Runtime live data extraction",
        "Pulls zero-key live feeds (Frankfurter ECB USD/INR, US Treasury Nominal & TIPS, "
        "CFTC COT, FRB H.10/G.17, BLS, World Bank), configured keyed APIs, and MCX Market Watch.",
    )
    lookback = st.slider("Lookback window (days)", min_value=7, max_value=180, value=30, key="live_lookback")
    include_mcx = st.toggle("Attempt live MCX Market Watch snapshot", value=True, key="live_include_mcx")
    auto_refresh = st.toggle(
        "Rebuild features & refresh forecasts after extraction",
        value=True,
        key="live_auto_refresh",
    )
    if st.button(
        "Extract live market & macro feeds",
        type="primary",
        icon=":material/cloud_download:",
        key="btn_extract_live",
        width="stretch",
    ):
        with st.status("Running runtime live data extraction...", expanded=True) as status_box:
            status_box.write("Contacting configured public and keyed sources...")
            code, res = api_post(
                "/v1/actions/extract-live",
                {
                    "lookback_days": int(lookback),
                    "include_mcx": bool(include_mcx),
                    "auto_refresh": bool(auto_refresh),
                },
                timeout=180.0,
            )
            if code == 200 and isinstance(res, dict):
                ing = res.get("ingest", {})
                status_box.update(
                    label=f"Extraction finished ({ing.get('succeeded', 0)} succeeded, {ing.get('failed', 0)} failed)",
                    state="complete",
                )
                st.session_state["last_live_extract_results"] = ing.get("results", [])
                if res.get("refresh"):
                    st.toast("Features rebuilt & forecasts refreshed", icon=":material/check_circle:")
            else:
                status_box.update(label="Extraction request failed", state="error")
                st.error(f"Extraction error: {res}")

    last_res = st.session_state.get("last_live_extract_results")
    if last_res:
        st.dataframe(
            pd.DataFrame(last_res),
            hide_index=True,
            width="stretch",
            alt="Per-source status table from the latest live data extraction run.",
        )

with col_right:
    with st.container(border=True):
        render_card_header(
            "2. Upload MCX Bhavcopy CSV",
            "If automated MCX Market Watch polling is unavailable after hours or blocked by MCX bot checks, "
            "upload an official MCX Bhavcopy CSV downloaded from mcxindia.com.",
        )
        uploaded = st.file_uploader(
            "Choose MCX Bhavcopy CSV file",
            type=["csv"],
            key="mcx_csv_uploader",
        )
        upload_refresh = st.toggle(
            "Refresh predictions after CSV ingest",
            value=True,
            key="csv_auto_refresh",
        )
        btn_ingest_csv = st.button(
            "Ingest MCX Bhavcopy CSV",
            icon=":material/upload_file:",
            disabled=uploaded is None,
            key="btn_ingest_csv",
            width="stretch",
        )
        if btn_ingest_csv and uploaded is not None:
            csv_text = uploaded.getvalue().decode("utf-8-sig", errors="replace")
            with st.spinner(f"Ingesting {uploaded.name}..."):
                code_u, res_u = api_post(
                    "/v1/actions/upload-mcx-csv",
                    {
                        "filename": uploaded.name,
                        "csv_text": csv_text,
                        "auto_refresh": bool(upload_refresh),
                    },
                )
            if code_u == 200:
                up = res_u.get("upload", {})
                st.success(
                    f"Ingested {up.get('rows_upserted', 0)} rows through {up.get('latest_session_date')}."
                )
            else:
                st.error(f"CSV ingestion failed: {res_u}")

    with st.container(border=True):
        render_card_header(
            "3. Backtest, refresh & demo sandbox",
            "Score matured forecasts, validate historical edge (MASE < 1.00), or reset with 420-day demo history.",
        )
        e_code, engs = api_get("/v1/engines", params={"instrument_id": instrument_id, "horizon_td": horizon_td})
        has_engs = e_code == 200 and isinstance(engs, list) and bool(engs)
        eng_ids = [e["engine_plugin_id"] for e in engs] if has_engs else ["lgbm_quantile_m2"]
        chosen_engine = st.selectbox("Engine to backtest", options=eng_ids, key="live_bt_engine")

        b1, b2 = st.columns(2)
        with b1:
            if st.button(
                "Run walk-forward backtest",
                icon=":material/query_stats:",
                key="btn_run_backtest",
                width="stretch",
            ):
                with st.spinner(f"Running expanding walk-forward backtest for {chosen_engine} ({horizon_td}D)..."):
                    code_b, res_b = api_post(
                        "/v1/actions/backtest",
                        {
                            "engine": chosen_engine,
                            "instrument_id": instrument_id,
                            "horizon_td": horizon_td,
                        },
                        timeout=180.0,
                    )
                if code_b == 200 and isinstance(res_b, dict):
                    st.success(
                        f"Backtest finished: MASE={res_b['mase']:.3f}, "
                        f"80% Cov={res_b['coverage_80pct'] * 100:.1f}%, "
                        f"Gate={'PASS' if res_b['passed_gate'] else 'FAIL'}"
                    )
                else:
                    st.error(f"Backtest failed: {res_b}")
        with b2:
            if st.button(
                "Run full pipeline refresh",
                icon=":material/play_arrow:",
                key="btn_run_pipeline",
                width="stretch",
            ):
                with st.spinner("Scoring matured forecasts, building features & running tournament..."):
                    code_p, res_p = api_post("/v1/actions/run-pipeline", {}, timeout=120.0)
                if code_p == 200 and isinstance(res_p, dict):
                    st.success(f"Refreshed as of {res_p.get('as_of_date')} (scored {res_p.get('scored_count')} rows).")
                else:
                    st.error(f"Pipeline refresh failed: {res_p}")

        if st.button(
            "Seed 420-day synthetic demo history",
            icon=":material/science:",
            key="btn_demo_seed",
            width="stretch",
        ):
            with st.spinner("Generating synthetic 420-day MCX + macro history..."):
                code_s, res_s = api_post("/v1/actions/demo-seed", {"days": 420, "auto_refresh": True}, timeout=120.0)
            if code_s == 200:
                st.success("Seeded synthetic history and generated tournament forecasts.")
                st.rerun()
            else:
                st.error(f"Demo seed failed: {res_s}")
