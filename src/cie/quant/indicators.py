"""Technical indicators (SMA, EMA, Bollinger, SuperTrend, RSI, MACD, ATR) & safe AST formula evaluator."""

from __future__ import annotations

import ast
from typing import Any

import numpy as np
import pandas as pd


def sma(series: pd.Series, window: int = 20) -> pd.Series:
    w = max(1, int(window))
    return series.astype(float).rolling(w, min_periods=1).mean()


def ema(series: pd.Series, span: int = 20) -> pd.Series:
    s = max(1, int(span))
    return series.astype(float).ewm(span=s, adjust=False, min_periods=1).mean()


def rsi(series: pd.Series, period: int = 14) -> pd.Series:
    p = max(2, int(period))
    delta = series.astype(float).diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / p, adjust=False, min_periods=1).mean()
    avg_loss = loss.ewm(alpha=1.0 / p, adjust=False, min_periods=1).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    out = 100.0 - (100.0 / (1.0 + rs))
    return out.fillna(50.0).clip(0.0, 100.0)


def macd(series: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> tuple[pd.Series, pd.Series, pd.Series]:
    macd_line = ema(series, fast) - ema(series, slow)
    signal_line = ema(macd_line, signal)
    hist = macd_line - signal_line
    return macd_line, signal_line, hist


def atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    p = max(1, int(period))
    h = high.astype(float)
    lo = low.astype(float)
    prev_c = close.astype(float).shift(1).fillna(close.astype(float))
    tr = pd.concat([(h - lo).abs(), (h - prev_c).abs(), (lo - prev_c).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1.0 / p, adjust=False, min_periods=1).mean()


def bollinger_bands(
    series: pd.Series, window: int = 20, num_std: float = 2.0
) -> tuple[pd.Series, pd.Series, pd.Series]:
    mid = sma(series, window)
    sd = series.astype(float).rolling(max(2, int(window)), min_periods=1).std().fillna(0.0)
    upper = mid + float(num_std) * sd
    lower = mid - float(num_std) * sd
    return upper, mid, lower


def supertrend(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    period: int = 10,
    multiplier: float = 3.0,
) -> tuple[pd.Series, pd.Series]:
    """Compute classic ATR SuperTrend line & direction (+1 uptrend, -1 downtrend)."""
    hl2 = (high.astype(float) + low.astype(float)) / 2.0
    atr_s = atr(high, low, close, period=period)
    basic_upper = (hl2 + float(multiplier) * atr_s).to_numpy()
    basic_lower = (hl2 - float(multiplier) * atr_s).to_numpy()
    c_arr = close.astype(float).to_numpy()
    n = len(c_arr)
    if n == 0:
        return pd.Series(dtype=float, index=close.index), pd.Series(dtype=float, index=close.index)

    final_upper = basic_upper.copy()
    final_lower = basic_lower.copy()
    st_val = np.zeros(n, dtype=float)
    st_dir = np.ones(n, dtype=float)
    st_val[0] = final_lower[0]

    for i in range(1, n):
        if basic_upper[i] < final_upper[i - 1] or c_arr[i - 1] > final_upper[i - 1]:
            final_upper[i] = basic_upper[i]
        else:
            final_upper[i] = final_upper[i - 1]

        if basic_lower[i] > final_lower[i - 1] or c_arr[i - 1] < final_lower[i - 1]:
            final_lower[i] = basic_lower[i]
        else:
            final_lower[i] = final_lower[i - 1]

        if st_dir[i - 1] > 0:
            if c_arr[i] < final_lower[i]:
                st_dir[i] = -1.0
                st_val[i] = final_upper[i]
            else:
                st_dir[i] = 1.0
                st_val[i] = final_lower[i]
        else:
            if c_arr[i] > final_upper[i]:
                st_dir[i] = 1.0
                st_val[i] = final_lower[i]
            else:
                st_dir[i] = -1.0
                st_val[i] = final_upper[i]

    return pd.Series(st_val, index=close.index), pd.Series(st_dir, index=close.index)


def zscore(series: pd.Series, window: int = 20) -> pd.Series:
    w = max(2, int(window))
    s = series.astype(float)
    m = s.rolling(w, min_periods=2).mean().fillna(s)
    sd = s.rolling(w, min_periods=2).std().replace(0.0, np.nan).fillna(1.0)
    return ((s - m) / sd).clip(-6.0, 6.0).fillna(0.0)


def compute_technical_overlay_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Attach standard indicator columns (`ema_9/21`, `sma_50`, `bb_*`, `supertrend`, `rsi_14`, `macd_*`, `atr_14`)."""
    out = df.copy()
    close_s = out["close"].astype(float) if "close" in out.columns else out["settlement"].astype(float)
    high_s = out["high"].astype(float) if "high" in out.columns else close_s
    low_s = out["low"].astype(float) if "low" in out.columns else close_s

    out["ema_9"] = ema(close_s, 9)
    out["ema_21"] = ema(close_s, 21)
    out["sma_50"] = sma(close_s, 50)
    bb_u, bb_m, bb_l = bollinger_bands(close_s, 20, 2.0)
    out["bb_upper"] = bb_u
    out["bb_mid"] = bb_m
    out["bb_lower"] = bb_l
    st_line, st_dir = supertrend(high_s, low_s, close_s, period=10, multiplier=3.0)
    out["supertrend"] = st_line
    out["supertrend_dir"] = st_dir
    out["rsi_14"] = rsi(close_s, 14)
    m_line, m_sig, m_hist = macd(close_s, 12, 26, 9)
    out["macd_line"] = m_line
    out["macd_signal"] = m_sig
    out["macd_hist"] = m_hist
    out["atr_14"] = atr(high_s, low_s, close_s, 14)
    return out


_SAFE_COL_ALIASES = {
    "open",
    "high",
    "low",
    "close",
    "settlement",
    "volume",
    "open_interest",
    "calculated_parity_inr",
    "domestic_basis_pct",
    "basis_z20",
    "rsi_14",
    "atr_14",
    "ema_9",
    "ema_21",
    "sma_50",
    "supertrend",
    "supertrend_dir",
    "macd_line",
    "macd_signal",
    "macd_hist",
    "bb_upper",
    "bb_lower",
}


def _to_series(val: Any, index: pd.Index) -> pd.Series:
    if isinstance(val, pd.Series):
        return val
    return pd.Series(val, index=index)


def evaluate_formula(expr: str, df: pd.DataFrame) -> pd.Series:
    """Safely parse and evaluate a constrained Pine-like formula expression against an OHLCV DataFrame."""
    cleaned = (expr or "").strip()
    if not cleaned:
        raise ValueError("Formula expression cannot be empty.")
    if len(cleaned) > 300:
        raise ValueError("Formula expression exceeds 300 characters.")

    try:
        tree = ast.parse(cleaned, mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"Invalid formula syntax: {exc.msg}") from exc

    work_df = compute_technical_overlay_frame(df)
    idx = work_df.index

    def _call_fn(name: str, args: list[Any]) -> Any:
        if name == "sma" and len(args) in (1, 2):
            return sma(_to_series(args[0], idx), int(args[1]) if len(args) == 2 else 20)
        if name == "ema" and len(args) in (1, 2):
            return ema(_to_series(args[0], idx), int(args[1]) if len(args) == 2 else 20)
        if name == "rsi" and len(args) in (1, 2):
            return rsi(_to_series(args[0], idx), int(args[1]) if len(args) == 2 else 14)
        if name == "zscore" and len(args) in (1, 2):
            return zscore(_to_series(args[0], idx), int(args[1]) if len(args) == 2 else 20)
        if name == "atr" and len(args) <= 1:
            p = int(args[0]) if args else 14
            return atr(work_df["high"], work_df["low"], work_df["close"], period=p)
        if name == "bb_upper" and len(args) in (1, 2, 3):
            w = int(args[1]) if len(args) >= 2 else 20
            sd = float(args[2]) if len(args) == 3 else 2.0
            return bollinger_bands(_to_series(args[0], idx), window=w, num_std=sd)[0]
        if name == "bb_lower" and len(args) in (1, 2, 3):
            w = int(args[1]) if len(args) >= 2 else 20
            sd = float(args[2]) if len(args) == 3 else 2.0
            return bollinger_bands(_to_series(args[0], idx), window=w, num_std=sd)[2]
        if name == "macd_hist" and len(args) in (1, 4):
            if len(args) == 1:
                return macd(_to_series(args[0], idx))[2]
            return macd(_to_series(args[0], idx), int(args[1]), int(args[2]), int(args[3]))[2]
        if name == "pct_change" and len(args) in (1, 2):
            p = int(args[1]) if len(args) == 2 else 1
            return _to_series(args[0], idx).astype(float).pct_change(p).fillna(0.0)
        if name == "shift" and len(args) == 2:
            return _to_series(args[0], idx).shift(int(args[1]))
        if name == "abs" and len(args) == 1:
            val = args[0]
            return val.abs() if isinstance(val, pd.Series) else abs(val)
        if name == "clip" and len(args) == 3:
            return _to_series(args[0], idx).clip(lower=float(args[1]), upper=float(args[2]))
        raise ValueError(f"Unsupported function call '{name}' or wrong argument count.")

    def _eval(node: ast.AST) -> Any:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, int | float | bool):
            return node.value
        if isinstance(node, ast.Name):
            ident = node.id
            if ident in _SAFE_COL_ALIASES and ident in work_df.columns:
                return work_df[ident]
            if ident == "close" and "settlement" in work_df.columns:
                return work_df["settlement"]
            raise ValueError(f"Unknown or disallowed variable '{ident}'. Allowed: {sorted(_SAFE_COL_ALIASES)}")
        if isinstance(node, ast.UnaryOp):
            operand = _eval(node.operand)
            if isinstance(node.op, ast.USub):
                return -operand
            if isinstance(node.op, ast.UAdd):
                return +operand
            if isinstance(node.op, ast.Not):
                return ~_to_series(operand, idx).astype(bool)
            raise ValueError("Unsupported unary operator.")
        if isinstance(node, ast.BinOp):
            left = _eval(node.left)
            right = _eval(node.right)
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                return left * right
            if isinstance(node.op, ast.Div):
                if isinstance(right, pd.Series):
                    return left / right.replace(0.0, np.nan)
                if right == 0:
                    raise ValueError("Division by zero in formula.")
                return left / right
            raise ValueError("Unsupported binary arithmetic operator.")
        if isinstance(node, ast.BoolOp):
            vals = [_to_series(_eval(v), idx).fillna(False).astype(bool) for v in node.values]
            acc = vals[0]
            for nxt in vals[1:]:
                acc = (acc & nxt) if isinstance(node.op, ast.And) else (acc | nxt)
            return acc
        if isinstance(node, ast.Compare):
            left = _eval(node.left)
            acc = pd.Series(True, index=idx)
            curr_left = left
            for op, comp_node in zip(node.ops, node.comparators, strict=True):
                right = _eval(comp_node)
                if isinstance(op, ast.Gt):
                    res = curr_left > right
                elif isinstance(op, ast.GtE):
                    res = curr_left >= right
                elif isinstance(op, ast.Lt):
                    res = curr_left < right
                elif isinstance(op, ast.LtE):
                    res = curr_left <= right
                elif isinstance(op, ast.Eq):
                    res = curr_left == right
                elif isinstance(op, ast.NotEq):
                    res = curr_left != right
                else:
                    raise ValueError("Unsupported comparison operator.")
                acc = acc & _to_series(res, idx).fillna(False).astype(bool)
                curr_left = right
            return acc
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.keywords:
                raise ValueError("Only simple positional function calls are permitted.")
            args = [_eval(a) for a in node.args]
            return _call_fn(node.func.id, args)
        raise ValueError(f"Disallowed formula construct: {type(node).__name__}")

    result = _eval(tree)
    return _to_series(result, idx)
