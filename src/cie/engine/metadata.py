"""Human-readable model architecture metadata & descriptions for CIE ForecastEngine plugins."""

from __future__ import annotations

from typing import Any

ENGINE_METADATA: dict[str, dict[str, str]] = {
    "lgbm_quantile_m2": {
        "display_name": "LightGBM Quantile + Conformal ACI",
        "family": "Gradient Boosted Trees (Non-linear)",
        "interval_method": "Direct P10/P50/P90 quantiles + Volatility-Normalized ACI",
        "explain_method": "TreeSHAP / split gain attribution",
        "description": (
            "Primary multi-quantile tree model capturing non-linear macro, parity basis, "
            "CFTC positioning, and cross-commodity regimes with finite-sample ACI interval calibration."
        ),
    },
    "ensemble_m3": {
        "display_name": "Weighted Blend Ensemble (ElasticNet + LightGBM)",
        "family": "Point-First Model Ensemble",
        "interval_method": "Post-combination Volatility-Normalized ACI",
        "explain_method": "Weighted attribution blend",
        "description": (
            "Combines ElasticNet linear macro trend projections (35%) with LightGBM non-linear "
            "quantile medians (65%) before conformal interval calibration."
        ),
    },
    "hgb_quantile_m4": {
        "display_name": "HistGBR Quantile V2 (Technicals + Macro + PCR)",
        "family": "Histogram Gradient Boosting (v2 Features)",
        "interval_method": "Direct P10/P50/P90 quantiles + Volatility-Normalized ACI",
        "explain_method": "Local baseline sensitivity (v2)",
        "description": (
            "Histogram-binned tree challenger trained on feature_set=v2 (10Y breakeven inflation, "
            "RSI, MACD, Bollinger %B, Gold/Silver momentum, Options PCR, duty-shock & festive seasonality)."
        ),
    },
    "elastic_net_m1": {
        "display_name": "Regularized ElasticNet Regression",
        "family": "Linear L1/L2 Penalized Model",
        "interval_method": "Residual-scaled Volatility-Normalized ACI",
        "explain_method": "Standardized linear coefficients",
        "description": (
            "Interpretable L1/L2 linear model over RobustScaler macro and parity features; "
            "serves as a transparent linear challenger against tree models."
        ),
    },
    "sarimax_b2": {
        "display_name": "SARIMAX(1,0,1) Univariate Time Series",
        "family": "Statistical ARIMA Baseline",
        "interval_method": "Volatility-Normalized ACI",
        "explain_method": "AR(1)/MA(1) lag dynamics",
        "description": (
            "Autoregressive moving-average time-series challenger fitted purely on historical "
            "roll-adjusted MCX log returns."
        ),
    },
    "drift_b1": {
        "display_name": "Rolling Median Drift Baseline",
        "family": "Statistical Historical Drift",
        "interval_method": "250-day empirical P10/P90 + ACI",
        "explain_method": "Empirical return median",
        "description": "Projects the trailing 250-trading-day median return and empirical quantile spread.",
    },
    "random_walk_b0": {
        "display_name": "Random Walk (Zero-Drift Benchmark)",
        "family": "Naive Efficient-Market Benchmark",
        "interval_method": "250-day empirical dispersion + ACI",
        "explain_method": "Zero expected drift (MASE = 1.00 reference)",
        "description": (
            "Predicts 0.0% return at every horizon. Every ML challenger must beat Random Walk "
            "out-of-sample (MASE < 1.00) to prove statistical edge."
        ),
    },
}


def get_engine_metadata(engine_plugin_id: str) -> dict[str, Any]:
    """Return human-readable metadata for built-in or custom pluggable engines."""
    if engine_plugin_id in ENGINE_METADATA:
        return dict(ENGINE_METADATA[engine_plugin_id])
    return {
        "display_name": engine_plugin_id.replace("_", " ").title(),
        "family": "Custom Pluggable Engine",
        "interval_method": "Volatility-Normalized ACI / Native Quantiles",
        "explain_method": "Plugin explain()",
        "description": "Custom registered ForecastEngine plugin configured in config/engines.yaml.",
    }
