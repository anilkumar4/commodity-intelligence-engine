"""TradingView-style Custom Indicator Formula & Strategy Rule Backtest Lab."""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from cie.ui.client import api_get, api_post, render_card_header

instrument_id: str = st.session_state.get("global_instrument_id", "MCX:GOLD:FRONT_CONTINUOUS")

st.caption(
    "Build and backtest TradingView-style technical or parity rules using safe Pine-like formulas "
    "(causal t-1 execution with MCX transaction costs)."
)

p_code, presets_raw = api_get("/v1/strategy-presets")
presets: dict[str, dict[str, str]] = presets_raw if (p_code == 200 and isinstance(presets_raw, dict)) else {}

preset_options = list(presets.keys()) + ["custom"]
preset_labels = {k: v["label"] for k, v in presets.items()}
preset_labels["custom"] = "Custom Formula Rule"

with st.container(border=True):
    render_card_header(
        "Strategy rule & indicator designer",
        "Allowed variables: open, high, low, close, settlement, volume, open_interest, calculated_parity_inr, "
        "domestic_basis_pct, rsi_14, atr_14, supertrend_dir. Functions: sma, ema, rsi, atr, bb_upper, bb_lower, "
        "macd_hist, zscore, pct_change, shift, abs, clip.",
    )
    c1, c2, c3, c4 = st.columns([2, 1, 1, 1], vertical_alignment="bottom")
    with c1:
        sel_preset = st.selectbox(
            "Strategy template",
            options=preset_options,
            format_func=lambda k: preset_labels.get(k, k),
            key="strat_preset",
        )
    with c2:
        lookback = st.number_input("Lookback bars", min_value=60, max_value=1500, value=365, step=30, key="strat_lb")
    with c3:
        cost_bps = st.number_input(
            "Cost (bps/leg)", min_value=0.0, max_value=50.0, value=4.0, step=0.5, key="strat_bps"
        )
    with c4:
        capital_inr = st.number_input(
            "Capital (INR)", min_value=10000.0, max_value=10000000.0, value=100000.0, step=25000.0, key="strat_cap"
        )

    default_entry = presets[sel_preset]["entry_expr"] if sel_preset in presets else "ema(close, 9) > ema(close, 21)"
    default_exit = presets[sel_preset]["exit_expr"] if sel_preset in presets else "ema(close, 9) < ema(close, 21)"

    r1, r2, r3 = st.columns(3)
    with r1:
        entry_expr = st.text_input("Long entry condition", value=default_entry, key=f"entry_{sel_preset}")
    with r2:
        exit_expr = st.text_input("Exit condition", value=default_exit, key=f"exit_{sel_preset}")
    with r3:
        custom_ind = st.text_input(
            "Custom overlay formula (optional)",
            value="ema(close, 9) - ema(close, 21)",
            key="strat_custom_ind",
        )

    run_clicked = st.button(
        "Run strategy backtest",
        type="primary",
        icon=":material/candlestick_chart:",
        key="btn_run_strat_bt",
    )

if run_clicked or "last_strat_bt_result" not in st.session_state:
    payload = {
        "instrument_id": instrument_id,
        "preset": sel_preset,
        "entry_expr": entry_expr,
        "exit_expr": exit_expr,
        "custom_indicator_expr": custom_ind.strip() or None,
        "cost_bps_per_leg": float(cost_bps),
        "lookback_days": int(lookback),
        "initial_capital_inr": float(capital_inr),
    }
    b_code, b_res = api_post("/v1/actions/strategy-backtest", payload, timeout=60.0)
    if b_code == 200 and isinstance(b_res, dict):
        st.session_state["last_strat_bt_result"] = b_res
        st.session_state["last_strat_bt_err"] = None
    else:
        st.session_state["last_strat_bt_err"] = str(b_res.get("detail", b_res) if isinstance(b_res, dict) else b_res)

if st.session_state.get("last_strat_bt_err"):
    st.error(f"Strategy evaluation error: {st.session_state['last_strat_bt_err']}", icon=":material/error:")
    st.stop()

bt = st.session_state.get("last_strat_bt_result")
if not bt:
    st.info("Click Run strategy backtest above after loading market data.", icon=":material/info:")
    st.stop()

s = bt["summary"]
with st.grid(6, gap="small"):
    st.metric(
        "Net return",
        f"{s['net_return_pct']:+.2f}%",
        delta=f"Excess {s['excess_return_pct']:+.2f}% vs B&H",
        border=True,
    )
    st.metric("Buy & hold return", f"{s['buy_hold_return_pct']:+.2f}%", border=True)
    st.metric(
        "Sharpe ratio",
        f"{s['sharpe_ratio']:.2f}",
        delta=f"Sortino {s['sortino_ratio']:.2f}",
        delta_color="off",
        border=True,
    )
    st.metric("Max drawdown", f"-{s['max_drawdown_pct']:.2f}%", border=True)
    st.metric(
        "Win rate",
        f"{s['win_rate_pct']:.1f}%",
        delta=f"{s['total_trades']} trades",
        delta_color="off",
        border=True,
    )
    st.metric(
        "Profit factor",
        f"{s['profit_factor']:.2f}",
        delta=f"{s['in_market_pct']:.0f}% time in market",
        delta_color="off",
        border=True,
    )

ohlc = bt.get("ohlc", [])
curve = bt.get("equity_curve", [])
if ohlc and curve:
    dates = [r["date"] for r in ohlc]
    candles = [[r["open"], r["close"], r["low"], r["high"]] for r in ohlc]
    mark_pts = [
        {
            "name": "Buy",
            "coord": [m["date"], m["price"]],
            "value": "BUY",
            "itemStyle": {"color": "#16a34a"},
            "symbolRotate": 0,
        }
        for m in bt.get("entry_markers", [])
    ] + [
        {
            "name": "Sell",
            "coord": [m["date"], m["price"]],
            "value": "SELL",
            "itemStyle": {"color": "#dc2626"},
            "symbolRotate": 180,
        }
        for m in bt.get("exit_markers", [])
    ]

    with st.container(border=True):
        render_card_header(
            f"OHLC candlesticks & executed signals — {instrument_id}",
            f"Entry: `{s['entry_expr']}` | Exit: `{s['exit_expr']}`",
        )
        candle_spec: dict[str, Any] = {
            "tooltip": {"trigger": "axis", "axisPointer": {"type": "cross"}},
            "grid": {"left": "3%", "right": "3%", "top": 30, "bottom": 60, "containLabel": True},
            "xAxis": {"type": "category", "data": dates, "boundaryGap": True},
            "yAxis": {"type": "value", "scale": True},
            "dataZoom": [
                {"type": "inside", "start": 0, "end": 100},
                {"type": "slider", "start": 0, "end": 100, "bottom": 8},
            ],
            "series": [
                {
                    "name": "MCX OHLC",
                    "type": "candlestick",
                    "data": candles,
                    "itemStyle": {
                        "color": "#16a34a",
                        "color0": "#dc2626",
                        "borderColor": "#16a34a",
                        "borderColor0": "#dc2626",
                    },
                    "markPoint": {"symbol": "triangle", "symbolSize": 11, "data": mark_pts},
                }
            ],
        }
        st.echarts_chart(
            candle_spec,
            height=400,
            key="strat_candles_chart",
            alt=f"Candlestick chart with buy and sell signal markers for {instrument_id}.",
        )

    with st.container(border=True):
        render_card_header("Net equity curve vs. buy & hold (INR, after transaction costs)")
        eq_spec: dict[str, Any] = {
            "tooltip": {"trigger": "axis"},
            "legend": {"top": 0},
            "grid": {"left": "3%", "right": "3%", "top": 36, "bottom": 36, "containLabel": True},
            "xAxis": {"type": "category", "data": dates, "boundaryGap": False},
            "yAxis": {"type": "value", "scale": True},
            "series": [
                {
                    "name": "Strategy net equity (INR)",
                    "type": "line",
                    "data": [r["strategy_equity"] for r in curve],
                    "showSymbol": False,
                    "lineStyle": {"width": 2.4},
                },
                {
                    "name": "Buy & hold benchmark (INR)",
                    "type": "line",
                    "data": [r["buy_hold_equity"] for r in curve],
                    "showSymbol": False,
                    "lineStyle": {"width": 1.8, "type": "dashed"},
                },
            ],
        }
        st.echarts_chart(
            eq_spec,
            height=290,
            key="strat_equity_chart",
            alt=f"Equity curve comparison between custom rule strategy and buy-and-hold on {instrument_id}.",
        )

trades = bt.get("trades", [])
if trades:
    tdf = pd.DataFrame(trades)
    with st.container(border=True):
        render_card_header("Executed strategy trades")
        st.dataframe(
            tdf.iloc[::-1],
            hide_index=True,
            width="stretch",
            column_config={
                "entry_price": st.column_config.NumberColumn("Entry", format="%.1f"),
                "exit_price": st.column_config.NumberColumn("Exit", format="%.1f"),
                "net_pnl_pct": st.column_config.NumberColumn("Net PnL %", format="%.2f%%"),
            },
            alt=f"Executed trades table for custom strategy backtest on {instrument_id}.",
        )
        st.download_button(
            "Export trades CSV",
            data=tdf.to_csv(index=False),
            file_name=f"cie_strategy_trades_{instrument_id.replace(':', '_')}.csv",
            mime="text/csv",
            icon=":material/download:",
        )
