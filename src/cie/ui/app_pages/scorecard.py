"""Model details, daily accuracy tracking, tournament scorecard, and immutable ledger."""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from cie.ui.client import api_get, api_post, render_card_header

instrument_id: str = st.session_state.get("global_instrument_id", "MCX:GOLD:FRONT_CONTINUOUS")
horizon_td: int = int(st.session_state.get("global_horizon_td") or 5)

st.caption(
    "Inspect registered model architectures, hyperparameters, day-by-day directional accuracy and "
    "80% coverage, and immutable tournament ledger scores."
)

eng_code, engines_raw = api_get("/v1/engines", params={"instrument_id": instrument_id, "horizon_td": horizon_td})
engines_list: list[dict[str, Any]] = engines_raw if (eng_code == 200 and isinstance(engines_raw, list)) else []
engine_ids = [e["engine_plugin_id"] for e in engines_list] or ["lgbm_quantile_m2"]
engine_names = {
    e["engine_plugin_id"]: f"{e.get('display_name', e['engine_plugin_id'])} [{e['role']}]"
    for e in engines_list
}

tab_daily, tab_models, tab_ledger = st.tabs(
    [
        ":material/show_chart: Daily performance",
        ":material/neurology: Model details & versions",
        ":material/table_chart: Tournament scorecard & ledger",
    ]
)

with tab_daily:
    with st.container(border=True):
        render_card_header(
            f"Daily accuracy tracker — {instrument_id} ({horizon_td}D)",
            "Check how accurately each model predicted returns, direction, and 80% intervals day by day.",
        )
        c_src, c_eng, c_btn = st.columns([2, 2, 2], vertical_alignment="bottom")
        with c_src:
            perf_source = st.segmented_control(
                "History source",
                options=["walk_forward", "live"],
                default="walk_forward",
                format_func=lambda s: "Walk-forward out-of-sample" if s == "walk_forward" else "Live scored ledger",
                key="daily_perf_source",
            )
            perf_source = perf_source or "walk_forward"
        with c_eng:
            sel_engine = st.selectbox(
                "Model plugin",
                options=engine_ids,
                format_func=lambda eid: engine_names.get(eid, eid),
                key="daily_perf_engine",
            )
        with c_btn:
            if st.button(
                "Run walk-forward check",
                icon=":material/play_arrow:",
                key="btn_daily_run_bt",
                width="stretch",
            ):
                with st.spinner(f"Running walk-forward backtest for {sel_engine} ({horizon_td}D)..."):
                    c_b, r_b = api_post(
                        "/v1/actions/backtest",
                        {"engine": sel_engine, "instrument_id": instrument_id, "horizon_td": horizon_td},
                        timeout=180.0,
                    )
                if c_b == 200 and isinstance(r_b, dict):
                    st.success(
                        f"Evaluated {r_b['n_samples']} holdout days: MASE={r_b['mase']:.3f}, "
                        f"Dir Acc={r_b.get('directional_accuracy_pct', 0.0):.1f}%, "
                        f"80% Cov={r_b['coverage_80pct'] * 100:.1f}%"
                    )
                    st.rerun()
                else:
                    st.error(f"Backtest failed: {r_b}")

    p_code, perf = api_get(
        "/v1/models/daily-performance",
        params={
            "instrument_id": instrument_id,
            "horizon_td": horizon_td,
            "engine_plugin_id": sel_engine,
            "source": perf_source,
        },
    )
    if p_code != 200 or not isinstance(perf, dict):
        st.error(f"Unable to fetch daily performance: {perf}")
    else:
        summary = perf.get("summary")
        daily = perf.get("daily", [])
        if not summary or not daily:
            if perf_source == "live":
                pending_n = perf.get("pending_count", 0)
                st.info(
                    f"No matured live forecasts scored yet for `{sel_engine}` ({pending_n} forecasts currently "
                    f"pending settlement). Switch to Walk-forward out-of-sample or replay the last 15 sessions below.",
                    icon=":material/schedule:",
                )
                if st.button(
                    "Replay last 15 matured sessions into live ledger",
                    type="primary",
                    icon=":material/replay:",
                    key="btn_replay_live_scoring",
                ):
                    with st.spinner("Replaying strict pre-window models over last 15 matured sessions..."):
                        rc_r, rr_r = api_post(
                            "/v1/actions/replay-scoring",
                            {"instrument_id": instrument_id, "horizon_td": horizon_td, "replay_days": 15},
                            timeout=180.0,
                        )
                    if rc_r == 200 and isinstance(rr_r, dict):
                        st.success(f"Replayed {rr_r['replay_days']} days ({rr_r['scored_count']} scored outcomes).")
                        st.rerun()
                    else:
                        st.error(f"Replay failed: {rr_r}")
            else:
                st.info(
                    f"No walk-forward daily evaluation stored yet for `{sel_engine}`. Click Run walk-forward check "
                    "above or benchmark all core models below.",
                    icon=":material/info:",
                )
                if st.button(
                    "Benchmark all 5 core models (LightGBM, HistGBR v2, ElasticNet, Ensemble, Random Walk)",
                    type="primary",
                    icon=":material/speed:",
                    key="btn_eval_suite_inline",
                ):
                    with st.spinner("Running walk-forward evaluation across core models..."):
                        ec, er = api_post(
                            "/v1/actions/evaluate-suite",
                            {"instrument_id": instrument_id, "horizon_td": horizon_td},
                            timeout=240.0,
                        )
                    if ec == 200:
                        st.success("Benchmark suite completed.")
                        st.rerun()
                    else:
                        st.error(f"Suite failed: {er}")
        else:
            brier_s = summary.get("brier_score")
            brier_txt = f" | Brier Score: {brier_s:.4f}" if brier_s is not None else ""
            st.caption(
                f"Evaluated window: {summary['train_start']} to {summary['holdout_end']} | "
                f"Holdout days: {summary['n_holdout_days']} | Total OOS days: {summary['n_total_days']}{brier_txt}"
            )
            with st.grid(5, gap="small"):
                st.metric(
                    "Directional hit rate",
                    f"{summary['directional_accuracy_pct']:.1f}%",
                    help="Share of evaluated days where predicted P50 sign matched actual return sign.",
                    border=True,
                )
                st.metric(
                    "80% interval coverage",
                    f"{summary['coverage_80pct']:.1f}%",
                    delta="Target 70%-90%",
                    delta_color="off",
                    border=True,
                )
                mase_v = float(summary["mase"])
                st.metric(
                    "MASE vs. random walk",
                    f"{mase_v:.3f}",
                    delta="Beats Random Walk" if mase_v < 1.0 else "Lags Random Walk",
                    delta_color="normal" if mase_v < 1.0 else "inverse",
                    border=True,
                )
                st.metric(
                    "Days beating random walk",
                    f"{summary['beat_random_walk_pct']:.1f}%",
                    help="Share of days where P50 absolute error was smaller than 0% naive drift.",
                    border=True,
                )
                st.metric(
                    "Mean abs error",
                    f"{summary['mae_pct']:.2f}%",
                    delta="Gate PASS" if summary["passed_gate"] else "Gate FAIL",
                    delta_color="normal" if summary["passed_gate"] else "inverse",
                    border=True,
                )

            ddf = pd.DataFrame(daily)
            dates_x = ddf["date"].astype(str).tolist()
            band_floor = [float(v) for v in ddf["pred_p10_pct"].tolist()]
            band_width = [
                round(max(0.0, float(hi - lo)), 3)
                for hi, lo in zip(ddf["pred_p90_pct"], ddf["pred_p10_pct"], strict=True)
            ]

            with st.container(border=True):
                render_card_header(
                    "Daily predicted vs. actual return (%) with 80% confidence band",
                    "Compares out-of-sample P50 prediction and [P10, P90] range against realized return on each date.",
                )
                daily_spec: dict[str, Any] = {
                    "tooltip": {"trigger": "axis"},
                    "legend": {"top": 0},
                    "grid": {"left": "3%", "right": "3%", "top": 40, "bottom": 60, "containLabel": True},
                    "xAxis": {"type": "category", "data": dates_x, "boundaryGap": False},
                    "yAxis": {"type": "value", "name": "Return (%)", "scale": True},
                    "dataZoom": [
                        {"type": "inside", "start": 0, "end": 100},
                        {"type": "slider", "start": 0, "end": 100, "bottom": 8},
                    ],
                    "series": [
                        {
                            "name": "P10 floor",
                            "type": "line",
                            "stack": "daily_ci",
                            "data": band_floor,
                            "lineStyle": {"opacity": 0},
                            "showSymbol": False,
                            "tooltip": {"show": False},
                        },
                        {
                            "name": "80% prediction band (P10-P90)",
                            "type": "line",
                            "stack": "daily_ci",
                            "data": band_width,
                            "lineStyle": {"opacity": 0},
                            "areaStyle": {"opacity": 0.22},
                            "showSymbol": False,
                        },
                        {
                            "name": "Predicted P50 (%)",
                            "type": "line",
                            "data": [float(v) for v in ddf["pred_p50_pct"].tolist()],
                            "showSymbol": False,
                            "lineStyle": {"width": 2, "type": "dashed"},
                        },
                        {
                            "name": "Actual return (%)",
                            "type": "line",
                            "data": [float(v) for v in ddf["actual_pct"].tolist()],
                            "showSymbol": False,
                            "lineStyle": {"width": 2.2},
                        },
                    ],
                }
                st.echarts_chart(
                    daily_spec,
                    height=360,
                    key="daily_pred_vs_actual_chart",
                    alt=f"Daily predicted vs actual return chart for {sel_engine} on {instrument_id}.",
                )

            with st.container(border=True):
                render_card_header(
                    "Rolling 20-day accuracy trend (%)",
                    "Tracks rolling 20-day directional hit rate and 80% coverage vs. the 80% nominal target.",
                )
                roll_dir = [float(v) if pd.notna(v) else None for v in ddf["rolling_20d_dir_acc_pct"].tolist()]
                roll_cov = [float(v) if pd.notna(v) else None for v in ddf["rolling_20d_cov_pct"].tolist()]
                roll_spec: dict[str, Any] = {
                    "tooltip": {"trigger": "axis"},
                    "legend": {"top": 0},
                    "grid": {"left": "3%", "right": "3%", "top": 40, "bottom": 36, "containLabel": True},
                    "xAxis": {"type": "category", "data": dates_x, "boundaryGap": False},
                    "yAxis": {"type": "value", "min": 0, "max": 100, "name": "%"},
                    "series": [
                        {
                            "name": "Rolling 20D directional hit (%)",
                            "type": "line",
                            "data": roll_dir,
                            "showSymbol": False,
                            "lineStyle": {"width": 2.2},
                        },
                        {
                            "name": "Rolling 20D interval coverage (%)",
                            "type": "line",
                            "data": roll_cov,
                            "showSymbol": False,
                            "lineStyle": {"width": 2.2},
                            "markLine": {"data": [{"yAxis": 80, "name": "80% nominal target"}]},
                        },
                    ],
                }
                st.echarts_chart(
                    roll_spec,
                    height=280,
                    key="daily_rolling_accuracy_chart",
                    alt=f"Rolling 20-day directional accuracy and coverage trend for {sel_engine}.",
                )

            with st.container(border=True):
                render_card_header("Day-by-day forecast outcome log")
                st.dataframe(
                    ddf.sort_values("date", ascending=False),
                    hide_index=True,
                    width="stretch",
                    column_config={
                        "date": st.column_config.TextColumn("Date"),
                        "split": st.column_config.TextColumn("Split / Engine"),
                        "ref_price": st.column_config.NumberColumn("Spot", format="%.1f"),
                        "pred_p50_price": st.column_config.NumberColumn("Pred P50", format="%.1f"),
                        "actual_price": st.column_config.NumberColumn("Actual", format="%.1f"),
                        "pred_p50_pct": st.column_config.NumberColumn("Pred %", format="%.2f%%"),
                        "actual_pct": st.column_config.NumberColumn("Actual %", format="%.2f%%"),
                        "abs_err_pct": st.column_config.NumberColumn("Abs err %", format="%.2f%%"),
                        "direction_hit": st.column_config.CheckboxColumn("Dir hit"),
                        "covered_80pct": st.column_config.CheckboxColumn("In 80% band"),
                        "beat_random_walk": st.column_config.CheckboxColumn("Beat RW"),
                        "pred_p10_pct": None,
                        "pred_p90_pct": None,
                        "rolling_20d_dir_acc_pct": None,
                        "rolling_20d_cov_pct": None,
                    },
                    alt=f"Day-by-day forecast vs actual accuracy table for {sel_engine}.",
                )
                st.download_button(
                    "Export daily accuracy CSV",
                    data=ddf.to_csv(index=False),
                    file_name=f"cie_daily_perf_{sel_engine}_{horizon_td}d.csv",
                    mime="text/csv",
                    icon=":material/download:",
                )

with tab_models, st.container(border=True):
    render_card_header(
        "Registered ForecastEngine plugins & architecture",
        "Every baseline, statistical challenger, ML quantile engine, and ensemble in config/engines.yaml.",
    )
    if engines_list:
        overview_rows = []
        all_version_ids: list[str] = []
        for e in engines_list:
            exp = e.get("latest_experiment") or {}
            for v in e.get("registered_versions", []):
                all_version_ids.append(v["model_version_id"])
            overview_rows.append(
                {
                    "engine_plugin_id": e["engine_plugin_id"],
                    "display_name": e.get("display_name"),
                    "role": e["role"],
                    "family": e.get("family"),
                    "latest_mase": exp.get("mase"),
                    "dir_acc_pct": exp.get("directional_accuracy_pct"),
                    "coverage_80pct": exp.get("coverage_80pct"),
                    "passed_gate": exp.get("passed_gate"),
                    "versions_count": len(e.get("registered_versions", [])),
                }
            )
        st.dataframe(
            pd.DataFrame(overview_rows),
            hide_index=True,
            width="stretch",
            column_config={
                "latest_mase": st.column_config.NumberColumn("Latest MASE", format="%.3f"),
                "dir_acc_pct": st.column_config.NumberColumn("Dir hit %", format="%.1f%%"),
                "coverage_80pct": st.column_config.ProgressColumn("80% cov", min_value=0.0, max_value=1.0),
                "passed_gate": st.column_config.CheckboxColumn("Passed gate"),
            },
            alt=f"Summary table of configured ForecastEngine models for {instrument_id} {horizon_td}D.",
        )

        for e in engines_list:
            exp_title = f"{e.get('display_name', e['engine_plugin_id'])} (`{e['engine_plugin_id']}` · {e['role']})"
            with st.expander(exp_title):
                st.write(e.get("description", ""))
                c_m1, c_m2, c_m3 = st.columns(3)
                c_m1.markdown(f"**Family:** {e.get('family')}")
                c_m2.markdown(f"**Intervals:** {e.get('interval_method')}")
                c_m3.markdown(f"**Attribution:** {e.get('explain_method')}")
                st.markdown("**Hyperparameters (`config/engines.yaml`):**")
                st.json(e.get("params", {}))
                if e.get("registered_versions"):
                    st.markdown("**Registered trained versions:**")
                    st.dataframe(
                        pd.DataFrame(e["registered_versions"]),
                        hide_index=True,
                        width="stretch",
                        alt=f"Registered trained versions for {e['engine_plugin_id']}.",
                    )

        if all_version_ids:
            with st.container(border=True):
                render_card_header("Model governance: promote or rollback CHAMPION")
                c_mv, c_pbtn, c_rbtn = st.columns([3, 2, 2], vertical_alignment="bottom")
                with c_mv:
                    mv_sel = st.selectbox("Model version ID", options=all_version_ids, key="gov_mv_id")
                with c_pbtn:
                    if st.button(
                        "Promote to CHAMPION",
                        icon=":material/upgrade:",
                        key="btn_promote_mv",
                        width="stretch",
                    ):
                        pc, pr = api_post("/v1/actions/promote-model", {"model_version_id": mv_sel})
                        if pc == 200:
                            st.success(f"Promoted `{mv_sel}` to CHAMPION.")
                            st.rerun()
                        else:
                            st.error(f"Promote failed: {pr}")
                with c_rbtn:
                    if st.button(
                        "Rollback CHAMPION",
                        icon=":material/undo:",
                        key="btn_rollback_mv",
                        width="stretch",
                    ):
                        rc, rr = api_post(
                            "/v1/actions/rollback-model",
                            {"instrument_id": instrument_id, "horizon_td": horizon_td},
                        )
                        if rc == 200:
                            st.success(f"Rolled back to `{rr['restored_model_version_id']}`.")
                            st.rerun()
                        else:
                            st.error(f"Rollback failed: {rr}")

with tab_ledger:
    mode = st.segmented_control(
        "Scorecard mode",
        options=["walk_forward", "live"],
        default="walk_forward",
        format_func=lambda m: "Walk-forward experiments" if m == "walk_forward" else "Live scored tournament",
        key="scorecard_mode_ctrl",
    )
    mode = mode or "walk_forward"

    code, data = api_get(
        "/v1/scorecard",
        params={"instrument_id": instrument_id, "horizon_td": horizon_td, "mode": mode},
    )
    if code != 200 or not isinstance(data, dict):
        st.error(f"Unable to fetch scorecard: {data}")
    elif mode == "walk_forward":
        rows = data.get("rows", [])
        if not rows:
            st.info(
                "No walk-forward experiment runs recorded yet. Use the Daily performance tab to run evaluations.",
                icon=":material/info:",
            )
        else:
            wdf = pd.DataFrame(rows)
            st.dataframe(
                wdf,
                hide_index=True,
                width="stretch",
                column_config={
                    "mase": st.column_config.NumberColumn("MASE", format="%.3f"),
                    "directional_accuracy_pct": st.column_config.NumberColumn("Dir hit %", format="%.1f%%"),
                    "coverage_80pct": st.column_config.ProgressColumn("80% coverage", min_value=0.0, max_value=1.0),
                    "pinball_loss": st.column_config.NumberColumn("Pinball loss", format="%.4f"),
                    "passed_gate": st.column_config.CheckboxColumn("Passed gate"),
                },
                alt=f"Walk-forward experiment runs table for {instrument_id} at {horizon_td}-day horizon.",
            )
    else:
        summary_live = data.get("summary", [])
        ledger = data.get("ledger", [])
        if not summary_live:
            st.info(
                "No matured live predictions scored yet. Once live forecasts pass their target settlement date "
                "and pipeline refresh runs, tournament comparisons appear here.",
                icon=":material/schedule:",
            )
        else:
            sdf = pd.DataFrame(summary_live)
            with st.container(border=True):
                render_card_header(
                    "Champion vs. Shadow & Baseline MASE comparison",
                    "Values below 1.00 outperform the Random Walk baseline.",
                )
                chart_spec: dict[str, Any] = {
                    "tooltip": {"trigger": "axis"},
                    "grid": {"left": "3%", "right": "4%", "top": 24, "bottom": 30, "containLabel": True},
                    "xAxis": {"type": "category", "data": sdf["model_version_id"].astype(str).tolist()},
                    "yAxis": {"type": "value", "name": "MASE"},
                    "series": [
                        {
                            "name": "MASE",
                            "type": "bar",
                            "data": [round(float(x), 4) for x in sdf["mase"].tolist()],
                            "markLine": {"data": [{"yAxis": 1.0, "name": "Random walk baseline"}]},
                        }
                    ],
                }
                st.echarts_chart(
                    chart_spec,
                    height=280,
                    key="scorecard_mase_bar",
                    alt=(
                        f"Bar chart comparing model MASE scores against the 1.0 random walk baseline "
                        f"for {instrument_id}."
                    ),
                )
            st.dataframe(
                sdf,
                hide_index=True,
                width="stretch",
                column_config={
                    "mase": st.column_config.NumberColumn("MASE", format="%.3f"),
                    "directional_accuracy_pct": st.column_config.NumberColumn("Dir hit %", format="%.1f%%"),
                    "coverage_80pct": st.column_config.ProgressColumn("80% coverage", min_value=0.0, max_value=1.0),
                    "pinball_loss": st.column_config.NumberColumn("Pinball loss", format="%.4f"),
                },
                alt=f"Champion, Shadow, and Baseline summary metrics table for {instrument_id}.",
            )
        if ledger:
            ldf = pd.DataFrame(ledger)
            with st.container(border=True):
                render_card_header("Immutable scored forecast ledger")
                st.dataframe(
                    ldf,
                    hide_index=True,
                    width="stretch",
                    alt=f"Immutable scored forecast history table for {instrument_id}.",
                )
                st.download_button(
                    "Export scored ledger CSV",
                    data=ldf.to_csv(index=False),
                    file_name=f"cie_ledger_{instrument_id.replace(':', '_')}_{horizon_td}d.csv",
                    mime="text/csv",
                    icon=":material/download:",
                )
