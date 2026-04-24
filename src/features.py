"""Feature engineering utilities for the GB_GBN power price prototype."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Sequence

import pandas as pd

from .config import MODEL_GB_PATH, ensure_project_dirs


REQUIRED_MODEL_COLUMNS: tuple[str, ...] = (
    "day_ahead_price",
    "load_forecast",
    "wind_generation",
    "solar_generation",
)

DEFAULT_PRICE_LAGS: tuple[int, ...] = (24, 168)


def select_last_n_months(df: pd.DataFrame, months: int = 24, timestamp_col: str = "timestamp") -> pd.DataFrame:
    """Return the last ``months`` months of data based on the maximum timestamp.

    Parameters
    ----------
    df
        Canonical dataset containing a timestamp column.
    months
        Number of months to retain counting backward from the most recent row.
    timestamp_col
        Name of the timestamp column.
    """
    df_window = df.copy()
    df_window[timestamp_col] = pd.to_datetime(df_window[timestamp_col], utc=True)
    end_ts = df_window[timestamp_col].max()
    start_ts = end_ts - pd.DateOffset(months=months)
    return df_window[df_window[timestamp_col] >= start_ts].copy()


def filter_complete_cases(
    df: pd.DataFrame,
    required_columns: Sequence[str] = REQUIRED_MODEL_COLUMNS,
) -> pd.DataFrame:
    """Keep only rows where the required modelling fields are available."""
    return df.dropna(subset=list(required_columns)).copy()


def add_calendar_features(df: pd.DataFrame, timestamp_col: str = "timestamp") -> pd.DataFrame:
    """Add light calendar features used by the forecasting models."""
    df_features = df.copy()
    df_features[timestamp_col] = pd.to_datetime(df_features[timestamp_col], utc=True)
    df_features["hour"] = df_features[timestamp_col].dt.hour
    df_features["day_of_week"] = df_features[timestamp_col].dt.dayofweek
    df_features["is_weekend"] = df_features["day_of_week"].isin([5, 6]).astype(int)
    df_features["month"] = df_features[timestamp_col].dt.month
    return df_features


def add_exact_price_lags(
    df: pd.DataFrame,
    price_col: str = "day_ahead_price",
    timestamp_col: str = "timestamp",
    lag_hours: Iterable[int] = DEFAULT_PRICE_LAGS,
) -> pd.DataFrame:
    """Add exact timestamp-based price lags.

    Unlike a positional ``shift()``, this method aligns the lagged value to the
    row whose timestamp is exactly ``lag_hours`` later. This keeps the feature
    definition correct even when the filtered dataset contains a small number of
    time gaps.
    """
    df_lagged = df.copy()
    df_lagged[timestamp_col] = pd.to_datetime(df_lagged[timestamp_col], utc=True)

    price_lookup = df_lagged[[timestamp_col, price_col]].copy()

    for lag in lag_hours:
        lag_df = price_lookup.copy()
        lag_df[timestamp_col] = lag_df[timestamp_col] + pd.Timedelta(hours=int(lag))
        lag_df = lag_df.rename(columns={price_col: f"price_lag_{int(lag)}h"})
        df_lagged = df_lagged.merge(lag_df, on=timestamp_col, how="left")

    return df_lagged


def build_model_dataset(
    df_canonical: pd.DataFrame,
    months: int = 24,
    required_columns: Sequence[str] = REQUIRED_MODEL_COLUMNS,
    lag_hours: Iterable[int] = DEFAULT_PRICE_LAGS,
) -> pd.DataFrame:
    """Build the final modelling dataset from the canonical GB dataset.

    The modelling dataset is intentionally stricter than the canonical dataset:
    it keeps only the selected time window, complete rows for the chosen target
    and drivers, and rows where exact lag features are available.
    """
    df_model = select_last_n_months(df_canonical, months=months)
    df_model = filter_complete_cases(df_model, required_columns=required_columns)
    df_model = add_calendar_features(df_model)
    df_model = add_exact_price_lags(df_model, lag_hours=lag_hours)

    lag_columns = [f"price_lag_{int(lag)}h" for lag in lag_hours]
    df_model = df_model.dropna(subset=lag_columns).copy()
    df_model = df_model.sort_values("timestamp").reset_index(drop=True)
    return df_model


def save_model_dataset(df_model: pd.DataFrame, output_path: Path | str | None = None) -> Path:
    """Save the final modelling dataset and return the output path."""
    ensure_project_dirs()
    output_path = Path(output_path) if output_path is not None else MODEL_GB_PATH
    df_model.to_csv(output_path, index=False)
    return output_path


__all__ = [
    "REQUIRED_MODEL_COLUMNS",
    "DEFAULT_PRICE_LAGS",
    "select_last_n_months",
    "filter_complete_cases",
    "add_calendar_features",
    "add_exact_price_lags",
    "build_model_dataset",
    "save_model_dataset",
]
