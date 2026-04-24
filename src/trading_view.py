"""Trading translation utilities for the GB_GBN fair-value prototype."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from .config import TRADING_VIEW_MARKET_TUNED_PATH, ensure_project_dirs


DEFAULT_PEAK_HOURS: tuple[int, ...] = tuple(range(8, 20))
DEFAULT_DIRECTION_NEUTRAL_LABEL = "neutral"
DEFAULT_SHAPE_NEUTRAL_LABEL = "neutral-shape"


def build_daily_history(
    df_model: pd.DataFrame,
    timestamp_col: str = "timestamp",
    price_col: str = "day_ahead_price",
    peak_hours: Sequence[int] = DEFAULT_PEAK_HOURS,
) -> pd.DataFrame:
    """Build a daily actual-price history used for the proxy reference.

    The output keeps daily baseload, peak, off-peak, and peak-off-peak spread,
    along with simple calendar fields used to condition the reference.
    """
    df_daily = df_model.copy()
    df_daily[timestamp_col] = pd.to_datetime(df_daily[timestamp_col], utc=True)

    if "hour" not in df_daily.columns:
        df_daily["hour"] = df_daily[timestamp_col].dt.hour
    if "month" not in df_daily.columns:
        df_daily["month"] = df_daily[timestamp_col].dt.month
    if "day_of_week" not in df_daily.columns:
        df_daily["day_of_week"] = df_daily[timestamp_col].dt.dayofweek
    if "is_weekend" not in df_daily.columns:
        df_daily["is_weekend"] = df_daily["day_of_week"].isin([5, 6]).astype(int)

    df_daily["date"] = df_daily[timestamp_col].dt.date
    df_daily["is_peak"] = df_daily["hour"].isin(list(peak_hours)).astype(int)

    baseload = (
        df_daily.groupby("date", as_index=False)
        .agg(
            actual_baseload=(price_col, "mean"),
            month=("month", "first"),
            day_of_week=("day_of_week", "first"),
            is_weekend=("is_weekend", "first"),
        )
    )

    peak = (
        df_daily[df_daily["is_peak"] == 1]
        .groupby("date", as_index=False)
        .agg(actual_peak=(price_col, "mean"))
    )

    offpeak = (
        df_daily[df_daily["is_peak"] == 0]
        .groupby("date", as_index=False)
        .agg(actual_offpeak=(price_col, "mean"))
    )

    daily_history = baseload.merge(peak, on="date", how="inner")
    daily_history = daily_history.merge(offpeak, on="date", how="inner")
    daily_history["actual_peak_offpeak_spread"] = (
        daily_history["actual_peak"] - daily_history["actual_offpeak"]
    )
    daily_history = daily_history.sort_values("date").reset_index(drop=True)
    return daily_history


def build_market_proxy_reference(
    daily_history: pd.DataFrame,
    shape_group_cols: Sequence[str] = ("month", "day_of_week"),
    weight_day_1: float = 0.50,
    weight_day_7: float = 0.30,
    weight_weekday_month: float = 0.20,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build a market-aware proxy reference using only prior information.

    The daily level is anchored to recent baseload history plus a conditional
    historical average. All conditional averages are computed using only data
    available strictly before each day, avoiding full-sample reference leakage.
    """
    daily_ref = daily_history.copy().sort_values("date").reset_index(drop=True)

    # Recent level anchors
    daily_ref["baseload_d_minus_1"] = daily_ref["actual_baseload"].shift(1)
    daily_ref["baseload_d_minus_7"] = daily_ref["actual_baseload"].shift(7)

    # Expanding fallbacks using only prior rows
    daily_ref["overall_baseload_hist_avg"] = (
        daily_ref["actual_baseload"].expanding().mean().shift(1)
    )
    daily_ref["overall_shape_hist_avg"] = (
        daily_ref["actual_peak_offpeak_spread"].expanding().mean().shift(1)
    )

    # History-only conditional baseload average by month x day_of_week
    baseload_group = daily_ref.groupby(["month", "day_of_week"])["actual_baseload"]
    daily_ref["weekday_month_sum_prior"] = (
        baseload_group.cumsum() - daily_ref["actual_baseload"]
    )
    daily_ref["weekday_month_count_prior"] = baseload_group.cumcount()
    daily_ref["weekday_month_avg"] = (
        daily_ref["weekday_month_sum_prior"]
        / daily_ref["weekday_month_count_prior"].replace(0, np.nan)
    )
    daily_ref["weekday_month_avg"] = daily_ref["weekday_month_avg"].fillna(
        daily_ref["overall_baseload_hist_avg"]
    )

    # Weighted reference level using only available components
    level_components = pd.DataFrame(
        {
            "baseload_d_minus_1": daily_ref["baseload_d_minus_1"],
            "baseload_d_minus_7": daily_ref["baseload_d_minus_7"],
            "weekday_month_avg": daily_ref["weekday_month_avg"],
        }
    )
    level_weights = pd.Series(
        {
            "baseload_d_minus_1": weight_day_1,
            "baseload_d_minus_7": weight_day_7,
            "weekday_month_avg": weight_weekday_month,
        }
    )

    weighted_level_sum = level_components.mul(level_weights, axis=1).sum(axis=1, skipna=True)
    available_level_weight = (
        level_components.notna().mul(level_weights, axis=1).sum(axis=1)
    )
    daily_ref["ref_base_level"] = weighted_level_sum / available_level_weight.replace(0, np.nan)
    daily_ref["ref_base_level"] = daily_ref["ref_base_level"].fillna(
        daily_ref["overall_baseload_hist_avg"]
    )

    # History-only shape reference by month x day_of_week
    spread_group = daily_ref.groupby(list(shape_group_cols))["actual_peak_offpeak_spread"]
    daily_ref["shape_sum_prior"] = (
        spread_group.cumsum() - daily_ref["actual_peak_offpeak_spread"]
    )
    daily_ref["shape_count_prior"] = spread_group.cumcount()
    daily_ref["ref_peak_offpeak_spread"] = (
        daily_ref["shape_sum_prior"]
        / daily_ref["shape_count_prior"].replace(0, np.nan)
    )
    daily_ref["ref_peak_offpeak_spread"] = daily_ref["ref_peak_offpeak_spread"].fillna(
        daily_ref["overall_shape_hist_avg"]
    )

    daily_ref["market_reference_peak"] = (
        daily_ref["ref_base_level"] + 0.5 * daily_ref["ref_peak_offpeak_spread"]
    )
    daily_ref["market_reference_offpeak"] = (
        daily_ref["ref_base_level"] - 0.5 * daily_ref["ref_peak_offpeak_spread"]
    )
    daily_ref["market_reference_baseload"] = daily_ref["ref_base_level"]

    market_reference_daily = daily_ref[
        [
            "date",
            "market_reference_baseload",
            "market_reference_peak",
            "market_reference_offpeak",
            "ref_peak_offpeak_spread",
        ]
    ].copy()

    return daily_ref, market_reference_daily


def build_daily_summary_from_predictions(
    model_results_tuned: pd.DataFrame,
    timestamp_col: str = "timestamp",
    actual_col: str = "actual_price",
    baseline_col: str = "baseline_pred",
    model_col: str = "model_pred",
    lower_col: str = "pred_lower_80",
    upper_col: str = "pred_upper_80",
    peak_hours: Sequence[int] = DEFAULT_PEAK_HOURS,
) -> pd.DataFrame:
    """Aggregate hourly tuned predictions into daily baseload / peak / off-peak views."""
    df_daily = model_results_tuned.copy()
    df_daily[timestamp_col] = pd.to_datetime(df_daily[timestamp_col], utc=True)
    df_daily["date"] = df_daily[timestamp_col].dt.date
    df_daily["hour"] = df_daily[timestamp_col].dt.hour
    df_daily["is_peak"] = df_daily["hour"].isin(list(peak_hours)).astype(int)

    baseload = (
        df_daily.groupby("date", as_index=False)[[actual_col, baseline_col, model_col, lower_col, upper_col]]
        .mean()
        .rename(
            columns={
                actual_col: "actual_baseload",
                baseline_col: "baseline_baseload",
                model_col: "forecast_baseload",
                lower_col: "forecast_baseload_lower_80",
                upper_col: "forecast_baseload_upper_80",
            }
        )
    )

    peak = (
        df_daily[df_daily["is_peak"] == 1]
        .groupby("date", as_index=False)[[actual_col, baseline_col, model_col]]
        .mean()
        .rename(
            columns={
                actual_col: "actual_peak",
                baseline_col: "baseline_peak",
                model_col: "forecast_peak",
            }
        )
    )

    offpeak = (
        df_daily[df_daily["is_peak"] == 0]
        .groupby("date", as_index=False)[[actual_col, baseline_col, model_col]]
        .mean()
        .rename(
            columns={
                actual_col: "actual_offpeak",
                baseline_col: "baseline_offpeak",
                model_col: "forecast_offpeak",
            }
        )
    )

    daily_summary = baseload.merge(peak, on="date", how="inner")
    daily_summary = daily_summary.merge(offpeak, on="date", how="inner")
    daily_summary["forecast_peak_offpeak_spread"] = (
        daily_summary["forecast_peak"] - daily_summary["forecast_offpeak"]
    )
    daily_summary["actual_peak_offpeak_spread"] = (
        daily_summary["actual_peak"] - daily_summary["actual_offpeak"]
    )
    daily_summary["forecast_baseload_interval_width"] = (
        daily_summary["forecast_baseload_upper_80"] - daily_summary["forecast_baseload_lower_80"]
    )
    return daily_summary


def add_market_reference_signals(
    daily_summary: pd.DataFrame,
    market_reference_daily: pd.DataFrame,
) -> pd.DataFrame:
    """Merge the market-aware proxy reference into the daily summary."""
    daily_signals = daily_summary.merge(market_reference_daily, on="date", how="left")
    daily_signals["forecast_vs_market_baseload"] = (
        daily_signals["forecast_baseload"] - daily_signals["market_reference_baseload"]
    )
    daily_signals["forecast_vs_market_peak"] = (
        daily_signals["forecast_peak"] - daily_signals["market_reference_peak"]
    )
    daily_signals["forecast_vs_market_offpeak"] = (
        daily_signals["forecast_offpeak"] - daily_signals["market_reference_offpeak"]
    )
    daily_signals["forecast_vs_market_spread"] = (
        daily_signals["forecast_peak_offpeak_spread"] - daily_signals["ref_peak_offpeak_spread"]
    )
    return daily_signals


def classify_direction_market(x: float, threshold: float) -> str:
    """Classify the directional daily view relative to the proxy reference."""
    if x >= threshold:
        return "bullish"
    if x <= -threshold:
        return "bearish"
    return DEFAULT_DIRECTION_NEUTRAL_LABEL


def classify_shape_signal(x: float, threshold: float) -> str:
    """Classify whether the day looks more peak-led or more broad-based than reference."""
    if x > threshold:
        return "peak-led"
    if x < -threshold:
        return "broad-based"
    return DEFAULT_SHAPE_NEUTRAL_LABEL


def classify_conviction_ratio(x: float) -> str:
    """Classify conviction from signal magnitude relative to interval width."""
    if x < 0.5:
        return "low"
    if x < 1.0:
        return "medium"
    return "high"


def build_trading_view(
    daily_summary_with_reference: pd.DataFrame,
    directional_threshold: float,
    spread_signal_threshold: float | None = None,
) -> tuple[pd.DataFrame, float]:
    """Build the final trader-facing daily view table.

    Parameters
    ----------
    daily_summary_with_reference
        Daily tuned forecast summary already merged with the market-aware proxy
        reference and signal columns.
    directional_threshold
        Usually the tuned holdout MAE.
    spread_signal_threshold
        Optional explicit threshold for shape classification. If omitted, the
        median absolute spread signal is used.
    """
    trading_view = daily_summary_with_reference.copy()

    if spread_signal_threshold is None:
        spread_signal_threshold = float(
            trading_view["forecast_vs_market_spread"].abs().median()
        )

    trading_view["direction_view_market"] = trading_view["forecast_vs_market_baseload"].apply(
        lambda x: classify_direction_market(x, directional_threshold)
    )
    trading_view["shape_view_market"] = trading_view["forecast_vs_market_spread"].apply(
        lambda x: classify_shape_signal(x, spread_signal_threshold)
    )
    trading_view["signal_to_uncertainty"] = (
        trading_view["forecast_vs_market_baseload"].abs()
        / trading_view["forecast_baseload_interval_width"].replace(0, np.nan)
    )
    trading_view["signal_to_uncertainty"] = trading_view["signal_to_uncertainty"].fillna(0.0)
    trading_view["conviction_market"] = trading_view["signal_to_uncertainty"].apply(
        classify_conviction_ratio
    )

    final_columns = [
        "date",
        "forecast_baseload",
        "forecast_baseload_lower_80",
        "forecast_baseload_upper_80",
        "market_reference_baseload",
        "forecast_vs_market_baseload",
        "forecast_peak",
        "market_reference_peak",
        "forecast_offpeak",
        "market_reference_offpeak",
        "forecast_peak_offpeak_spread",
        "ref_peak_offpeak_spread",
        "forecast_vs_market_spread",
        "direction_view_market",
        "shape_view_market",
        "signal_to_uncertainty",
        "conviction_market",
    ]
    return trading_view[final_columns].copy(), spread_signal_threshold


def save_trading_view(
    trading_view: pd.DataFrame,
    output_path: Path | str | None = None,
) -> Path:
    """Save the final trading view and return the output path."""
    ensure_project_dirs()
    output_path = Path(output_path) if output_path is not None else TRADING_VIEW_MARKET_TUNED_PATH
    trading_view.to_csv(output_path, index=False)
    return output_path


__all__ = [
    "DEFAULT_PEAK_HOURS",
    "build_daily_history",
    "build_market_proxy_reference",
    "build_daily_summary_from_predictions",
    "add_market_reference_signals",
    "classify_direction_market",
    "classify_shape_signal",
    "classify_conviction_ratio",
    "build_trading_view",
    "save_trading_view",
]
