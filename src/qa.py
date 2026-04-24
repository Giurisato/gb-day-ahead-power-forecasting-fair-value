"""QA helpers for data checks and focused descriptive summaries."""

from __future__ import annotations

from typing import Sequence

import pandas as pd


def summarize_missingness(df: pd.DataFrame) -> pd.DataFrame:
    """Return missing counts and missing percentages by column."""
    missing_count = df.isna().sum()
    missing_pct = df.isna().mean() * 100
    return (
        pd.DataFrame({
            "column": missing_count.index,
            "missing_count": missing_count.values,
            "missing_pct": missing_pct.values,
        })
        .sort_values(["missing_count", "column"], ascending=[False, True])
        .reset_index(drop=True)
    )


def summarize_basic_coverage(df: pd.DataFrame, timestamp_col: str = "timestamp") -> dict[str, object]:
    """Return shape and timestamp coverage information."""
    timestamps = pd.to_datetime(df[timestamp_col], utc=True)
    return {
        "row_count": int(len(df)),
        "column_count": int(df.shape[1]),
        "start_timestamp": timestamps.min(),
        "end_timestamp": timestamps.max(),
    }


def check_duplicate_timestamps(df: pd.DataFrame, timestamp_col: str = "timestamp") -> int:
    """Count duplicate timestamps."""
    return int(df[timestamp_col].duplicated().sum())


def summarize_time_gaps(df: pd.DataFrame, timestamp_col: str = "timestamp") -> pd.DataFrame:
    """Return the frequency of time gaps between consecutive timestamps."""
    timestamps = pd.to_datetime(df[timestamp_col], utc=True).sort_values()
    return timestamps.diff().value_counts().rename_axis("gap").reset_index(name="count")


def summarize_weekday_price(
    df: pd.DataFrame,
    day_of_week_col: str = "day_of_week",
    price_col: str = "day_ahead_price",
) -> pd.DataFrame:
    """Average price by day of week."""
    return (
        df.groupby(day_of_week_col, as_index=False)[price_col]
        .mean()
        .rename(columns={price_col: "mean_price"})
        .sort_values(day_of_week_col)
        .reset_index(drop=True)
    )


def summarize_weekday_daily(
    daily_history: pd.DataFrame,
    day_of_week_col: str = "day_of_week",
) -> pd.DataFrame:
    """Average daily baseload / peak / off-peak summaries by day of week."""
    cols = [
        "actual_baseload",
        "actual_peak",
        "actual_offpeak",
        "actual_peak_offpeak_spread",
    ]
    return (
        daily_history.groupby(day_of_week_col, as_index=False)[cols]
        .mean()
        .sort_values(day_of_week_col)
        .reset_index(drop=True)
    )


def summarize_weekday_model_error(
    model_results: pd.DataFrame,
    timestamp_col: str = "timestamp",
    error_cols: Sequence[str] = ("baseline_abs_error", "model_abs_error"),
) -> pd.DataFrame:
    """Average model and baseline error by day of week."""
    df_error = model_results.copy()
    df_error[timestamp_col] = pd.to_datetime(df_error[timestamp_col], utc=True)
    df_error["day_of_week"] = df_error[timestamp_col].dt.dayofweek
    return (
        df_error.groupby("day_of_week", as_index=False)[list(error_cols)]
        .mean()
        .sort_values("day_of_week")
        .reset_index(drop=True)
    )


__all__ = [
    "summarize_missingness",
    "summarize_basic_coverage",
    "check_duplicate_timestamps",
    "summarize_time_gaps",
    "summarize_weekday_price",
    "summarize_weekday_daily",
    "summarize_weekday_model_error",
]
