"""Overview & Plain-English Research Signal page."""

from __future__ import annotations

from typing import Any, Literal

import pandas as pd
import streamlit as st

from cie.quant.risk_sizing import compute_position_risk, list_variants_for_commodity
from cie.quant.signal_summary import DISCLAIMER_TEXT
from cie.ui.client import api_get, api_post, render_card_header

instrument_id: str = st.session_state.get("global_instrument_id", "MCX:GOLD:FRONT_CONTINUOUS")
horizon_td: int = int(st.session_state.get("global_horizon_td") or 5)

st.caption("Probabilistic MCX price bands, import-parity basis, and non-advisory quantitative bias summary.")

if st.session_state.get("global_auto_refresh"):
    @st.fragment(run_every=60)
    def _live_pulse() -> None:
        _, orig_now = api_get("/v1/data-origin")
        st.caption(
            f"Auto-refresh enabled (60s) · Latest MCX session: "
            f"{orig_now.get('latest_mcx_date', 'N/A') if isinstance(orig_now, dict) else 'N/A'}"
        )

    _live_pulse()

horizon_payloads: dict[int, dict[str, Any]] = {}
blocked_reasons: dict[int, str] = {}
for h in (1, 5, 20):
    st_code, payload = api_get(
        "/v1/forecasts/latest",
        params={"instrument_id": instrument_id, "horizon_td": h, "role": "CHAMPION"},
    )
    if st_code == 200 and isinstance(payload, dict):
        horizon_payloads[h] = payload
    elif st_code == 503 and isinstance(payload, dict):
        blocked_reasons[h] = str(payload.get("detail") or payload.get("reason") or "Blocked by quality gate")

m_code, mkt = api_get(f"/v1/market-data/{instrument_id}", params={"limit": 120})
series_rows = mkt.get("series", []) if (m_code == 200 and isinstance(mkt, dict)) else []

ctx_code, ctx = api_get(f"/v1/market-context/{instrument_id}")
if ctx_code == 200 and isinstance(ctx, dict):
    tender = ctx.get("tender", {})
    if tender.get("in_tender_window"):
        st.error(tender.get("tender_message", "Tender period active."), icon=":material/warning:")
    elif tender.get("tender_warning"):
        st.warning(tender.get("tender_message", "Tender period approaching."), icon=":material/schedule:")
    duty_info = ctx.get("duty_regime", {})
    season_info = ctx.get("seasonality", {})
    pcr_info = ctx.get("options_pcr", {})
    with st.container(horizontal=True, gap="small"):
        st.badge(
            f"Duty: {duty_info.get('customs_duty_pct', 0)}% + {duty_info.get('igst_pct', 3)}% IGST",
            icon=":material/account_balance:",
            color="blue",
        )
        st.badge(str(season_info.get("label", "Seasonal context")), icon=":material/calendar_month:", color="violet")
        st.badge(str(pcr_info.get("stance", "Options PCR")), icon=":material/candlestick_chart:", color="gray")

orig_code, orig = api_get("/v1/data-origin")
data_origin_mode = str(orig.get("mode", "")) if (orig_code == 200 and isinstance(orig, dict)) else ""
is_demo_mcx = data_origin_mode in {"SYNTHETIC_DEMO", "HYBRID_DEMO_PLUS_LIVE"}

# Top Live India Market Price Strip (Real IBJA Physical + 24/7 Global Spot Parity)
phys_code, phys = api_get(f"/v1/physical-rates/{instrument_id}")
if phys_code != 200:
    st.warning(
        f"Live IBJA & physical rates unavailable: {phys.get('detail', phys) if isinstance(phys, dict) else phys}",
        icon=":material/warning:",
    )
elif isinstance(phys, dict):
    with st.container(border=True):
        c_ph_hdr, c_ph_btn = st.columns([3, 1], vertical_alignment="bottom")
        with c_ph_hdr:
            render_card_header(
                "Live India bullion market prices (IBJA 24K/22K/999 + Global Spot Parity · zero making charges)",
                phys.get("note", ""),
            )
        with c_ph_btn:
            if st.button(
                "Fetch live IBJA rates",
                icon=":material/currency_rupee:",
                key="btn_fetch_ibja_overview",
                width="stretch",
            ):
                with st.spinner("Fetching live official IBJA physical rates from ibjarates.com..."):
                    ic, ir = api_post("/v1/actions/fetch-ibja", {})
                if ic == 200 and isinstance(ir, dict) and ir.get("status") == "SUCCESS":
                    st.success(f"Updated live IBJA physical rates ({ir.get('rows_upserted', 0)} days archived).")
                    st.rerun()
                else:
                    st.error(f"IBJA fetch failed: {ir}")

        live_ibja = phys.get("live_ibja")
        gspot = phys.get("global_spot_parity")
        mcx_der = phys.get("mcx_derived")

        top_cards: list[tuple[str, str, str]] = []
        is_gold = phys.get("commodity") == "GOLD"
        if live_ibja and live_ibja.get("breakdown"):
            st.badge(
                f"Official IBJA Close ({live_ibja['session_date']})",
                icon=":material/verified:",
                color="green",
            )
            ibja_rows = live_ibja["breakdown"]
            if is_gold:
                for ppt, label in ((999, "IBJA 24K Gold (999)"), (916, "IBJA 22K Gold (916)")):
                    row_m = next((r for r in ibja_rows if r.get("fineness_ppt") == ppt), None)
                    if row_m:
                        top_cards.append(
                            (
                                label,
                                f"₹{row_m['ex_gst_per_10g']:,.0f} / 10g",
                                f"Ex-GST · ₹{row_m['incl_gst_per_10g']:,.0f} incl. 3% GST",
                            )
                        )
            else:
                for ppt, label in ((999, "IBJA Silver (999)"), (925, "IBJA Sterling (925)")):
                    row_m = next((r for r in ibja_rows if r.get("fineness_ppt") == ppt), None)
                    if row_m:
                        top_cards.append(
                            (
                                label,
                                f"₹{row_m['ex_gst_per_1kg']:,.0f} / kg",
                                f"Ex-GST · ₹{row_m['incl_gst_per_1kg']:,.0f} incl. 3% GST",
                            )
                        )

        if gspot:
            unit_lbl = "10g" if is_gold else "kg"
            top_cards.append(
                (
                    f"Live Global Spot Parity ({gspot['symbol']} ${gspot['spot_usd_oz']:,.1f}/oz)",
                    f"₹{gspot['landed_ex_gst_inr']:,.0f} / {unit_lbl}",
                    f"FX ₹{gspot['usdinr']:.2f} + {gspot['customs_duty_pct']}% duty · "
                    f"₹{gspot['landed_incl_gst_inr']:,.0f} incl. 3% GST",
                )
            )

        if top_cards:
            with st.grid(min(3, len(top_cards)), gap="small"):
                for title, val, sub in top_cards:
                    st.metric(title, val, delta=sub, delta_color="off", border=True)

        if live_ibja and live_ibja.get("breakdown"):
            with st.expander("View full 24K · 22K · 18K / Silver 999 · 925 purity table (zero making charges)"):
                st.dataframe(
                    pd.DataFrame(live_ibja["breakdown"]),
                    hide_index=True,
                    width="stretch",
                    alt=f"Live IBJA official physical {phys.get('commodity')} purity breakdown without making charges.",
                )
        elif mcx_der and mcx_der.get("breakdown"):
            st.caption(
                f"MCX-derived physical purity estimate (from MCX {mcx_der['session_date']} settlement "
                f"₹{mcx_der['mcx_settlement_ex_gst']:,.1f} Ex-GST; click Fetch live IBJA rates for official spot)."
            )
            st.dataframe(
                pd.DataFrame(mcx_der["breakdown"]),
                hide_index=True,
                width="stretch",
                alt=f"MCX-derived {phys.get('commodity')} 24K/22K/18K or 999/925 purity table without making charges.",
            )

if not series_rows and not horizon_payloads:
    with st.container(border=True):
        render_card_header(
            "Workspace quickstart — no market data loaded yet",
            "Pull live public feeds or load synthetic 420-day research history to generate forecasts.",
        )
        c_live, c_demo = st.columns(2)
        with c_live:
            if st.button(
                "Extract live public feeds",
                type="primary",
                icon=":material/cloud_sync:",
                key="quickstart_extract_live",
                width="stretch",
            ):
                with st.spinner("Extracting live FX, Treasury, CFTC & MCX Market Watch feeds..."):
                    code_x, res_x = api_post(
                        "/v1/actions/extract-live",
                        {"lookback_days": 30, "include_mcx": True, "auto_refresh": True},
                    )
                if code_x == 200:
                    st.success("Live extraction finished. Open Live data & pipeline for source-by-source details.")
                    st.rerun()
                else:
                    st.error(f"Live extraction failed: {res_x}")
        with c_demo:
            if st.button(
                "Load 420-day demo history & forecast",
                icon=":material/science:",
                key="quickstart_demo_seed",
                width="stretch",
            ):
                with st.spinner("Seeding 420 trading days and generating tournament forecasts..."):
                    code_d, res_d = api_post("/v1/actions/demo-seed", {"days": 420, "auto_refresh": True})
                if code_d == 200:
                    st.success("Demo history seeded and initial forecasts generated.")
                    st.rerun()
                else:
                    st.error(f"Demo seed failed: {res_d}")
    st.stop()

latest_mkt = series_rows[-1] if series_rows else {}
quote_unit = str(mkt.get("quote_unit", "INR")) if isinstance(mkt, dict) else "INR"
active_fc = horizon_payloads.get(horizon_td)

if is_demo_mcx and series_rows:
    st.warning(
        "MCX futures chart and forecasts below are using Synthetic Demo Seed prices "
        f"(latest simulated bar: {float(latest_mkt.get('settlement', 0)):,.0f} {quote_unit}), "
        "not real MCX settlements. Live IBJA / Global Spot cards above show real market prices. "
        "Upload an official MCX Bhavcopy CSV on Live data & pipeline (or re-seed 2026 demo history) "
        "to align MCX futures.",
        icon=":material/science:",
    )

# 1. Research Signal & Bias Card
with st.container(border=True):
    render_card_header(
        f"Research signal & bias summary ({horizon_td}-trading-day horizon)",
        f"Instrument: {instrument_id} | Strictly quantitative context — not personalized investment advice.",
    )
    if horizon_td in blocked_reasons:
        st.error(
            f"{horizon_td}D forecast blocked by quality gate: {blocked_reasons[horizon_td]}",
            icon=":material/block:",
        )
    elif active_fc is None:
        st.warning(
            f"No active {horizon_td}D forecast yet. Use Live data & pipeline -> Run full pipeline refresh.",
            icon=":material/info:",
        )
    else:
        sig = active_fc.get("research_signal", {})
        pred = active_fc["prediction"]
        bias_label = str(sig.get("bias_label", "Neutral / Range-Bound"))
        raw_tone = str(sig.get("bias_tone", "orange"))
        bias_tone: Literal["green", "orange", "red"] = (
            "green" if raw_tone == "green" else ("red" if raw_tone == "red" else "orange")
        )
        parity_stance = str(sig.get("parity_stance", "Parity Unavailable"))
        edge_status = str(sig.get("edge_status", "Unverified"))

        with st.container(horizontal=True, gap="small"):
            st.badge(bias_label, icon=":material/explore:", color=bias_tone)
            st.badge(parity_stance, icon=":material/balance:", color="blue")
            st.badge(
                edge_status,
                icon=":material/fact_check:",
                color="green" if sig.get("has_historical_edge") else "orange",
            )

        with st.grid(4, gap="small"):
            obs_px = float(latest_mkt.get("settlement", active_fc["ref_price"]))
            retail_gst = latest_mkt.get("est_retail_incl_gst_inr")
            prefix = "Synthetic Demo · " if is_demo_mcx else ""
            gst_delta = (
                f"{prefix}Ex-GST · ~₹{float(retail_gst):,.0f} incl. 3% GST"
                if retail_gst
                else f"{prefix}Ex-GST exchange quote"
            )
            st.metric(
                "Observed MCX Settlement",
                f"{obs_px:,.1f} {quote_unit}",
                delta=gst_delta,
                delta_color="off",
                help="Latest MCX settlement (ex-Ahmedabad, ex-GST); physical retail adds ~3% GST.",
                border=True,
            )
            exp_pct = float(sig.get("expected_pct", pred["p50_ret"] * 100.0))
            st.metric(
                f"{horizon_td}D median target (P50)",
                f"{pred['p50_price']:,.1f} {quote_unit}",
                delta=f"{exp_pct:+.2f}% (target {active_fc['target_date']})",
                border=True,
            )
            asym = sig.get("asymmetry_ratio")
            up_pct = float(sig.get("upside_pct", pred["p90_ret"] * 100.0))
            dn_pct = float(sig.get("downside_pct", pred["p10_ret"] * 100.0))
            st.metric(
                "Upside / downside ratio (P90 vs P10)",
                f"{asym:.2f}x" if asym is not None else "N/A",
                delta=f"P90 {up_pct:+.1f}% | P10 {dn_pct:+.1f}%",
                delta_color="off",
                border=True,
            )
            st.metric(
                "Upside probability",
                f"{sig.get('dir_prob_up_pct', pred['dir_prob_up'] * 100.0):.0f}%",
                delta=str(sig.get("conviction", "Neutral")),
                delta_color="off",
                border=True,
            )

        st.write(sig.get("summary", ""))
        if sig.get("parity_detail"):
            st.caption(f"Import parity check: {sig['parity_detail']}")
        takeaways = sig.get("driver_takeaways", [])
        if takeaways:
            st.markdown("**Key statistical drivers today:**")
            for bullet in takeaways:
                st.markdown(f"- {bullet}")
        st.caption(sig.get("disclaimer", DISCLAIMER_TEXT))

# 2. All-Horizons Comparison Strip
with st.grid(3, gap="small"):
    for h in (1, 5, 20):
        with st.container(border=True):
            if h in blocked_reasons:
                st.metric(f"{h}-day horizon", "Blocked", delta=blocked_reasons[h][:40], delta_color="off")
            elif h not in horizon_payloads:
                st.metric(f"{h}-day horizon", "Unavailable", delta="Run pipeline", delta_color="off")
            else:
                fc = horizon_payloads[h]
                p = fc["prediction"]
                s = fc.get("research_signal", {})
                p_pct = float(s.get("expected_pct", p["p50_ret"] * 100.0))
                p_bias = str(s.get("bias_label", "Neutral"))
                st.metric(
                    label=f"{h}-day forecast (target {fc['target_date']})",
                    value=f"{p['p50_price']:,.1f} {quote_unit}",
                    delta=f"{p_pct:+.2f}% · {p_bias}",
                )
                st.caption(
                    f"80% range: [{p['p10_price']:,.1f}, {p['p90_price']:,.1f}] | "
                    f"Model: `{fc['model_version_id']}`"
                )

# 3. Interactive ECharts: Forecast Fan OR OHLC Candlesticks + Customizable Indicators
if series_rows:
    df = pd.DataFrame(series_rows)
    with st.container(border=True):
        render_card_header(
            "Market chart & technical overlays",
            "Switch between 80% Forecast Confidence Fan and TradingView-style OHLC Candlesticks + Indicators.",
        )
        chart_mode = st.segmented_control(
            "Chart view",
            options=["fan", "candles"],
            default="fan",
            format_func=lambda m: "80% Forecast Fan & Parity" if m == "fan" else "OHLC Candlesticks + Indicators",
            key="overview_chart_mode",
        )
        chart_mode = chart_mode or "fan"

        if chart_mode == "candles":
            c_ov, c_osc = st.columns([3, 1], vertical_alignment="bottom")
            with c_ov:
                overlays = st.pills(
                    "Price overlays",
                    options=["EMA 9", "EMA 21", "SMA 50", "Bollinger Bands", "SuperTrend", "Calculated Parity"],
                    default=["EMA 9", "EMA 21", "Calculated Parity"],
                    selection_mode="multi",
                    key="overview_candle_overlays",
                )
            with c_osc:
                bottom_pane = st.selectbox(
                    "Lower indicator pane",
                    options=["Volume", "RSI (14)", "MACD (12,26,9)", "ATR (14)", "Basis (%)"],
                    key="overview_bottom_pane",
                )
            custom_formula = st.text_input(
                "Custom Pine-style overlay formula (optional)",
                value="",
                placeholder="e.g. sma(close, 15) + atr(14)",
                key="overview_custom_formula",
            )
            dates_c = df["session_date"].astype(str).tolist()
            candles_c = [
                [float(r["open"]), float(r["close"]), float(r["low"]), float(r["high"])]
                for _, r in df.iterrows()
            ]
            c_series: list[dict[str, Any]] = [
                {
                    "name": "MCX OHLC",
                    "type": "candlestick",
                    "data": candles_c,
                    "itemStyle": {
                        "color": "#16a34a",
                        "color0": "#dc2626",
                        "borderColor": "#16a34a",
                        "borderColor0": "#dc2626",
                    },
                }
            ]
            overlay_map = {
                "EMA 9": ("ema_9", {"width": 1.6}),
                "EMA 21": ("ema_21", {"width": 1.6}),
                "SMA 50": ("sma_50", {"width": 1.8, "type": "dashed"}),
                "SuperTrend": ("supertrend", {"width": 2.0}),
                "Calculated Parity": ("calculated_parity_inr", {"width": 1.8, "type": "dotted"}),
            }
            for ov_name in overlays or []:
                if ov_name == "Bollinger Bands":
                    for b_lbl, b_col in (("BB Upper", "bb_upper"), ("BB Lower", "bb_lower")):
                        if b_col in df.columns:
                            c_series.append(
                                {
                                    "name": b_lbl,
                                    "type": "line",
                                    "data": [float(v) if pd.notna(v) else None for v in df[b_col]],
                                    "showSymbol": False,
                                    "lineStyle": {"width": 1.1, "type": "dashed"},
                                }
                            )
                elif ov_name in overlay_map:
                    col_k, lstyle = overlay_map[ov_name]
                    if col_k in df.columns and df[col_k].notna().any():
                        c_series.append(
                            {
                                "name": ov_name,
                                "type": "line",
                                "data": [float(v) if pd.notna(v) else None for v in df[col_k]],
                                "showSymbol": False,
                                "lineStyle": lstyle,
                            }
                        )

            if custom_formula.strip():
                cf_code, cf_res = api_post(
                    "/v1/actions/evaluate-indicator",
                    {"instrument_id": instrument_id, "expr": custom_formula.strip(), "limit": len(dates_c)},
                )
                if cf_code == 200 and isinstance(cf_res, dict) and len(cf_res.get("values", [])) == len(dates_c):
                    c_series.append(
                        {
                            "name": f"Custom ({custom_formula.strip()})",
                            "type": "line",
                            "data": cf_res["values"],
                            "showSymbol": False,
                            "lineStyle": {"width": 2.0},
                        }
                    )
                else:
                    st.warning(f"Custom formula error: {cf_res}")

            if bottom_pane == "Volume":
                c_series.append(
                    {
                        "name": "Volume",
                        "type": "bar",
                        "xAxisIndex": 1,
                        "yAxisIndex": 1,
                        "data": [int(v) if pd.notna(v) else 0 for v in df.get("volume", [0] * len(df))],
                    }
                )
            elif bottom_pane == "MACD (12,26,9)":
                for m_lbl, m_col, m_type in (("MACD Hist", "macd_hist", "bar"), ("MACD", "macd_line", "line")):
                    if m_col in df.columns:
                        c_series.append(
                            {
                                "name": m_lbl,
                                "type": m_type,
                                "xAxisIndex": 1,
                                "yAxisIndex": 1,
                                "data": [float(v) if pd.notna(v) else None for v in df[m_col]],
                                "showSymbol": False,
                            }
                        )
            else:
                pane_col = {
                    "RSI (14)": "rsi_14",
                    "ATR (14)": "atr_14",
                    "Basis (%)": "domestic_basis_pct",
                }[bottom_pane]
                scale_mult = 100.0 if pane_col == "domestic_basis_pct" else 1.0
                if pane_col in df.columns:
                    c_series.append(
                        {
                            "name": bottom_pane,
                            "type": "line",
                            "xAxisIndex": 1,
                            "yAxisIndex": 1,
                            "data": [float(v) * scale_mult if pd.notna(v) else None for v in df[pane_col]],
                            "showSymbol": False,
                            "lineStyle": {"width": 1.8},
                        }
                    )

            candle_opt: dict[str, Any] = {
                "tooltip": {"trigger": "axis", "axisPointer": {"type": "cross"}},
                "axisPointer": {"link": [{"xAxisIndex": "all"}]},
                "legend": {"top": 0},
                "grid": [
                    {"left": "4%", "right": "3%", "top": 42, "height": "55%", "containLabel": True},
                    {"left": "4%", "right": "3%", "top": "70%", "height": "17%", "containLabel": True},
                ],
                "xAxis": [
                    {"type": "category", "data": dates_c, "boundaryGap": True},
                    {"type": "category", "gridIndex": 1, "data": dates_c, "axisLabel": {"show": False}},
                ],
                "yAxis": [
                    {"type": "value", "scale": True},
                    {"type": "value", "gridIndex": 1, "scale": True, "splitNumber": 2},
                ],
                "dataZoom": [
                    {"type": "inside", "xAxisIndex": [0, 1], "start": 0, "end": 100},
                    {"type": "slider", "xAxisIndex": [0, 1], "start": 0, "end": 100, "bottom": 4},
                ],
                "series": c_series,
            }
            st.echarts_chart(
                candle_opt,
                height=520,
                key="overview_candles_chart",
                alt=f"Multi-pane OHLC candlestick and {bottom_pane} technical chart for {instrument_id}.",
            )
        else:
            x_dates: list[str] = df["session_date"].astype(str).tolist()
            obs_vals: list[float | None] = [float(v) for v in df["settlement"].tolist()]
            has_parity = "calculated_parity_inr" in df.columns and df["calculated_parity_inr"].notna().any()
            parity_vals: list[float | None] = (
                [float(v) if pd.notna(v) else None for v in df["calculated_parity_inr"].tolist()] if has_parity else []
            )

            p10_base: list[float | None] = [None] * len(x_dates)
            band_width: list[float | None] = [None] * len(x_dates)
            p50_line: list[float | None] = [None] * len(x_dates)

            if horizon_payloads:
                last_px = float(df["settlement"].iloc[-1])
                p10_base[-1] = last_px
                band_width[-1] = 0.0
                p50_line[-1] = last_px
                for _, fc_item in sorted(horizon_payloads.items(), key=lambda kv: kv[0]):
                    x_dates.append(str(fc_item["target_date"]))
                    obs_vals.append(None)
                    if has_parity:
                        parity_vals.append(None)
                    p10_v = float(fc_item["prediction"]["p10_price"])
                    p50_v = float(fc_item["prediction"]["p50_price"])
                    p90_v = float(fc_item["prediction"]["p90_price"])
                    p10_base.append(round(p10_v, 2))
                    band_width.append(round(max(0.0, p90_v - p10_v), 2))
                    p50_line.append(round(p50_v, 2))

            series_spec: list[dict[str, Any]] = [
                {
                    "name": "Observed MCX Settlement",
                    "type": "line",
                    "data": obs_vals,
                    "smooth": False,
                    "showSymbol": False,
                    "lineStyle": {"width": 2.5},
                }
            ]
            if has_parity:
                series_spec.append(
                    {
                        "name": "Calculated COMEX Parity",
                        "type": "line",
                        "data": parity_vals,
                        "smooth": False,
                        "showSymbol": False,
                        "lineStyle": {"width": 1.8, "type": "dashed"},
                    }
                )
            if horizon_payloads:
                series_spec.extend(
                    [
                        {
                            "name": "Forecast P10 floor",
                            "type": "line",
                            "stack": "ci_band",
                            "data": p10_base,
                            "lineStyle": {"opacity": 0},
                            "showSymbol": False,
                            "tooltip": {"show": False},
                        },
                        {
                            "name": "80% confidence band (P10-P90)",
                            "type": "line",
                            "stack": "ci_band",
                            "data": band_width,
                            "lineStyle": {"opacity": 0},
                            "areaStyle": {"opacity": 0.22},
                            "showSymbol": False,
                        },
                        {
                            "name": "Forecast median (P50)",
                            "type": "line",
                            "data": p50_line,
                            "showSymbol": True,
                            "symbolSize": 7,
                            "lineStyle": {"width": 2.5, "type": "dotted"},
                        },
                    ]
                )

            option: dict[str, Any] = {
                "tooltip": {"trigger": "axis"},
                "legend": {"top": 0},
                "grid": {"left": "3%", "right": "3%", "top": 42, "bottom": 60, "containLabel": True},
                "xAxis": {"type": "category", "data": x_dates, "boundaryGap": False},
                "yAxis": {"type": "value", "scale": True, "axisLabel": {"formatter": "{value}"}},
                "dataZoom": [
                    {"type": "inside", "start": 0, "end": 100},
                    {"type": "slider", "start": 0, "end": 100, "bottom": 8},
                ],
                "series": series_spec,
            }
            st.echarts_chart(
                option,
                height=420,
                key="overview_price_fan_chart",
                alt=(
                    f"Line chart of {instrument_id} MCX settlements, calculated import parity, "
                    "and 1D/5D/20D forecast confidence fan."
                ),
            )

    # 4. Educational MCX Position Sizing & Risk Calculator
    commodity = "GOLD" if "GOLD" in instrument_id else "SILVER"
    variants = list_variants_for_commodity(commodity)
    if variants:
        with st.expander("MCX lot sizing, margin & risk calculator (all bullion tiers)", icon=":material/calculate:"):
            c_var, c_bud = st.columns(2)
            with c_var:
                sel_var = st.selectbox(
                    "MCX contract variant",
                    options=[v.variant_id for v in variants],
                    format_func=lambda vid: next(v.label for v in variants if v.variant_id == vid),
                    key="risk_variant_id",
                )
            with c_bud:
                budget_inr = st.number_input(
                    "Max acceptable loss budget (INR)",
                    min_value=1000.0,
                    max_value=5000000.0,
                    value=25000.0,
                    step=5000.0,
                    key="risk_budget_inr",
                )
            spot_px = float(latest_mkt.get("settlement", 0.0))
            p10_px = float(active_fc["prediction"]["p10_price"]) if active_fc else None
            has_atr = "atr_14" in df.columns and pd.notna(df["atr_14"].iloc[-1])
            atr_val = float(df["atr_14"].iloc[-1]) if has_atr else None
            if spot_px > 0:
                risk = compute_position_risk(
                    variant_id=sel_var,
                    spot_price=spot_px,
                    p10_price=p10_px,
                    atr_14=atr_val,
                    max_risk_budget_inr=float(budget_inr),
                )
                with st.grid(4, gap="small"):
                    st.metric("1-lot contract value", f"₹{risk['notional_per_lot_inr']:,.0f}", border=True)
                    st.metric(
                        "Est. initial margin / lot",
                        f"₹{risk['est_initial_margin_inr']:,.0f}",
                        delta=f"~{risk['approx_margin_pct']:.1f}%",
                        delta_color="off",
                        border=True,
                    )
                    st.metric(
                        "P10 risk / lot",
                        f"₹{risk['p10_downside_per_lot_inr']:,.0f}",
                        delta=f"₹{risk['pnl_per_1_point_inr']:.1f} per ₹1 move",
                        delta_color="off",
                        border=True,
                    )
                    st.metric(
                        "Budget-bounded max lots",
                        str(risk["suggested_max_lots"]),
                        delta=f"Est margin ₹{risk['margin_required_for_suggested_inr']:,.0f}",
                        delta_color="off",
                        border=True,
                    )
                st.caption(risk["note"])

if active_fc and active_fc.get("explanation", {}).get("top_drivers"):
    drivers_df = pd.DataFrame(active_fc["explanation"]["top_drivers"])
    st.dataframe(
        drivers_df,
        hide_index=True,
        width="stretch",
        alt=f"Top statistical feature attributions for the {horizon_td}-day {instrument_id} forecast.",
    )
