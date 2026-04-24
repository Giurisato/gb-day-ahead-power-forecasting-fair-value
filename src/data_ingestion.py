"""Data loading and canonical dataset construction for the prototype."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping

import pandas as pd

from .config import CANONICAL_GB_PATH, OPSD_60MIN_PATH, ensure_project_dirs


GB_COLUMN_MAP: Mapping[str, str] = {
    "utc_timestamp": "timestamp",
    "GB_GBN_price_day_ahead": "day_ahead_price",
    "GB_GBN_load_forecast_entsoe_transparency": "load_forecast",
    "GB_GBN_wind_generation_actual": "wind_generation",
    "GB_GBN_solar_generation_actual": "solar_generation",
}


class MissingColumnsError(ValueError):
    """Raised when a required set of provider columns is not available."""


def load_opsd_timeseries(file_path: Path | str | None = None, low_memory: bool = False) -> pd.DataFrame:
    """Load the OPSD 60-minute time series dataset.

    Parameters
    ----------
    file_path
        Explicit path to the OPSD CSV. If omitted, the standard project path is
        used.
    low_memory
        Forwarded to :func:`pandas.read_csv`.

    Returns
    -------
    pd.DataFrame
        Raw OPSD dataset.
    """
    file_path = Path(file_path) if file_path is not None else OPSD_60MIN_PATH
    return pd.read_csv(file_path, low_memory=low_memory)


def _validate_required_columns(df_raw: pd.DataFrame, required_columns: list[str]) -> None:
    """Ensure the expected provider columns are present."""
    missing = [column for column in required_columns if column not in df_raw.columns]
    if missing:
        raise MissingColumnsError(
            "Missing required OPSD columns for GB_GBN canonical dataset: "
            + ", ".join(missing)
        )


def build_gb_canonical_dataset(df_raw: pd.DataFrame) -> pd.DataFrame:
    """Build the final GB_GBN canonical dataset.

    The returned dataset uses internal canonical column names so that downstream
    QA, feature engineering, modelling, and reporting do not depend on provider-
    specific field names.
    """
    required_columns = list(GB_COLUMN_MAP.keys())
    _validate_required_columns(df_raw, required_columns)

    df_gb = df_raw[required_columns].copy()
    df_gb = df_gb.rename(columns=GB_COLUMN_MAP)
    df_gb["timestamp"] = pd.to_datetime(df_gb["timestamp"], utc=True)
    df_gb["market"] = "GB_GBN"
    df_gb["data_source"] = "OPSD"

    return df_gb


def save_gb_canonical_dataset(df_gb: pd.DataFrame, output_path: Path | str | None = None) -> Path:
    """Save the canonical GB dataset to disk and return the output path."""
    ensure_project_dirs()
    output_path = Path(output_path) if output_path is not None else CANONICAL_GB_PATH
    df_gb.to_csv(output_path, index=False)
    return output_path


__all__ = [
    "GB_COLUMN_MAP",
    "MissingColumnsError",
    "load_opsd_timeseries",
    "build_gb_canonical_dataset",
    "save_gb_canonical_dataset",
]
