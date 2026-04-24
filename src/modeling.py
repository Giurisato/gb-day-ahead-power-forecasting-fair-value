"""Forecasting, validation, and uncertainty utilities."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import TimeSeriesSplit


BASELINE_LAG_COLUMN = "price_lag_24h"
DEFAULT_TARGET_COLUMN = "day_ahead_price"
DEFAULT_FEATURE_COLUMNS: tuple[str, ...] = (
    "load_forecast",
    "wind_generation",
    "solar_generation",
    "hour",
    "day_of_week",
    "is_weekend",
    "month",
    "price_lag_24h",
    "price_lag_168h",
)
DEFAULT_HGBR_PARAMS = {
    "loss": "squared_error",
    "learning_rate": 0.05,
    "max_iter": 300,
    "max_depth": 6,
    "min_samples_leaf": 20,
    "random_state": 42,
}


@dataclass(frozen=True)
class HoldoutMetrics:
    baseline_mae: float
    baseline_rmse: float
    model_mae: float
    model_rmse: float


def make_time_split(df_model: pd.DataFrame, train_fraction: float = 0.8) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split the modelling dataset chronologically into train and test."""
    split_idx = int(len(df_model) * train_fraction)
    train_df = df_model.iloc[:split_idx].copy()
    test_df = df_model.iloc[split_idx:].copy()
    return train_df, test_df


def evaluate_baseline(test_df: pd.DataFrame, target_col: str = DEFAULT_TARGET_COLUMN, baseline_col: str = BASELINE_LAG_COLUMN) -> dict[str, float]:
    """Evaluate the same-hour-previous-day baseline on the holdout test set."""
    y_test = test_df[target_col]
    baseline_pred = test_df[baseline_col]
    return {
        "baseline_mae": mean_absolute_error(y_test, baseline_pred),
        "baseline_rmse": float(np.sqrt(mean_squared_error(y_test, baseline_pred))),
    }


def build_baseline_results(
    test_df: pd.DataFrame,
    target_col: str = DEFAULT_TARGET_COLUMN,
    baseline_col: str = BASELINE_LAG_COLUMN,
) -> pd.DataFrame:
    """Return per-row baseline predictions and errors for the holdout test set."""
    results = test_df[["timestamp", target_col, baseline_col, "hour"]].copy()
    results = results.rename(columns={
        target_col: "actual_price",
        baseline_col: "baseline_pred",
    })
    results["baseline_abs_error"] = (results["actual_price"] - results["baseline_pred"]).abs()
    return results


def summarize_hourly_error(results_df: pd.DataFrame, error_columns: Sequence[str]) -> pd.DataFrame:
    """Average selected error columns by hour of day."""
    return (
        results_df.groupby("hour", as_index=False)[list(error_columns)]
        .mean()
        .sort_values("hour")
        .reset_index(drop=True)
    )


def fit_hgbr_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    params: dict | None = None,
) -> HistGradientBoostingRegressor:
    """Fit a HistGradientBoostingRegressor with the provided parameters."""
    model_params = DEFAULT_HGBR_PARAMS.copy()
    if params:
        model_params.update(params)

    model = HistGradientBoostingRegressor(**model_params)
    model.fit(X_train, y_train)
    return model


def evaluate_holdout_model(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_columns: Sequence[str] = DEFAULT_FEATURE_COLUMNS,
    target_col: str = DEFAULT_TARGET_COLUMN,
    params: dict | None = None,
) -> tuple[HistGradientBoostingRegressor, np.ndarray, HoldoutMetrics]:
    """Fit an HGBR model on the train split and evaluate it on the test split."""
    X_train = train_df[list(feature_columns)].copy()
    y_train = train_df[target_col].copy()
    X_test = test_df[list(feature_columns)].copy()
    y_test = test_df[target_col].copy()

    model = fit_hgbr_model(X_train, y_train, params=params)
    model_pred = model.predict(X_test)

    baseline = evaluate_baseline(test_df, target_col=target_col)
    metrics = HoldoutMetrics(
        baseline_mae=baseline["baseline_mae"],
        baseline_rmse=baseline["baseline_rmse"],
        model_mae=mean_absolute_error(y_test, model_pred),
        model_rmse=float(np.sqrt(mean_squared_error(y_test, model_pred))),
    )
    return model, model_pred, metrics


def run_time_series_cv(
    df_model: pd.DataFrame,
    feature_columns: Sequence[str] = DEFAULT_FEATURE_COLUMNS,
    target_col: str = DEFAULT_TARGET_COLUMN,
    params: dict | None = None,
    n_splits: int = 3,
) -> pd.DataFrame:
    """Run light chronological CV and compare model vs baseline on each fold."""
    X = df_model[list(feature_columns)].copy()
    y = df_model[target_col].copy()
    tscv = TimeSeriesSplit(n_splits=n_splits)

    rows: list[dict[str, float | int]] = []

    for fold, (train_idx, val_idx) in enumerate(tscv.split(X), start=1):
        X_train_cv = X.iloc[train_idx]
        y_train_cv = y.iloc[train_idx]
        X_val_cv = X.iloc[val_idx]
        y_val_cv = y.iloc[val_idx]

        baseline_pred_cv = X_val_cv[BASELINE_LAG_COLUMN]
        baseline_mae_cv = mean_absolute_error(y_val_cv, baseline_pred_cv)
        baseline_rmse_cv = float(np.sqrt(mean_squared_error(y_val_cv, baseline_pred_cv)))

        model_cv = fit_hgbr_model(X_train_cv, y_train_cv, params=params)
        model_pred_cv = model_cv.predict(X_val_cv)
        model_mae_cv = mean_absolute_error(y_val_cv, model_pred_cv)
        model_rmse_cv = float(np.sqrt(mean_squared_error(y_val_cv, model_pred_cv)))

        rows.append({
            "fold": fold,
            "train_size": int(len(train_idx)),
            "val_size": int(len(val_idx)),
            "baseline_mae": baseline_mae_cv,
            "baseline_rmse": baseline_rmse_cv,
            "model_mae": model_mae_cv,
            "model_rmse": model_rmse_cv,
            "mae_improvement": baseline_mae_cv - model_mae_cv,
            "rmse_improvement": baseline_rmse_cv - model_rmse_cv,
        })

    return pd.DataFrame(rows)


def tune_hgbr(
    df_model: pd.DataFrame,
    param_grid: Iterable[dict],
    feature_columns: Sequence[str] = DEFAULT_FEATURE_COLUMNS,
    target_col: str = DEFAULT_TARGET_COLUMN,
    n_splits: int = 3,
) -> pd.DataFrame:
    """Run a small manual parameter search with chronological CV."""
    X = df_model[list(feature_columns)].copy()
    y = df_model[target_col].copy()

    rows: list[dict[str, float | int]] = []

    for params in param_grid:
        tscv = TimeSeriesSplit(n_splits=n_splits)
        fold_maes: list[float] = []
        fold_rmses: list[float] = []

        for train_idx, val_idx in tscv.split(X):
            X_train_cv = X.iloc[train_idx]
            y_train_cv = y.iloc[train_idx]
            X_val_cv = X.iloc[val_idx]
            y_val_cv = y.iloc[val_idx]

            model_cv = fit_hgbr_model(X_train_cv, y_train_cv, params=params)
            pred_cv = model_cv.predict(X_val_cv)
            fold_maes.append(mean_absolute_error(y_val_cv, pred_cv))
            fold_rmses.append(float(np.sqrt(mean_squared_error(y_val_cv, pred_cv))))

        rows.append({
            **params,
            "cv_mae_mean": float(np.mean(fold_maes)),
            "cv_rmse_mean": float(np.mean(fold_rmses)),
            "cv_mae_std": float(np.std(fold_maes)),
            "cv_rmse_std": float(np.std(fold_rmses)),
        })

    return pd.DataFrame(rows).sort_values("cv_mae_mean").reset_index(drop=True)


def build_tuned_model_results(
    test_df: pd.DataFrame,
    model_pred: np.ndarray,
    lower_q: float | None = None,
    upper_q: float | None = None,
    target_col: str = DEFAULT_TARGET_COLUMN,
    baseline_col: str = BASELINE_LAG_COLUMN,
) -> pd.DataFrame:
    """Build the final holdout prediction table for the tuned model."""
    results = test_df[["timestamp", target_col, baseline_col]].copy()
    results = results.rename(columns={
        target_col: "actual_price",
        baseline_col: "baseline_pred",
    })
    results["model_pred"] = model_pred
    results["baseline_abs_error"] = (results["actual_price"] - results["baseline_pred"]).abs()
    results["model_abs_error"] = (results["actual_price"] - results["model_pred"]).abs()

    if lower_q is not None and upper_q is not None:
        results["pred_lower_80"] = results["model_pred"] + lower_q
        results["pred_upper_80"] = results["model_pred"] + upper_q

    return results


def build_empirical_prediction_interval(
    y_train: pd.Series,
    train_pred: np.ndarray,
    lower_quantile: float = 0.10,
    upper_quantile: float = 0.90,
) -> tuple[float, float]:
    """Estimate a simple empirical prediction interval from train residuals."""
    residuals = y_train - train_pred
    lower_q = float(np.quantile(residuals, lower_quantile))
    upper_q = float(np.quantile(residuals, upper_quantile))
    return lower_q, upper_q


__all__ = [
    "BASELINE_LAG_COLUMN",
    "DEFAULT_TARGET_COLUMN",
    "DEFAULT_FEATURE_COLUMNS",
    "DEFAULT_HGBR_PARAMS",
    "HoldoutMetrics",
    "make_time_split",
    "evaluate_baseline",
    "build_baseline_results",
    "summarize_hourly_error",
    "fit_hgbr_model",
    "evaluate_holdout_model",
    "run_time_series_cv",
    "tune_hgbr",
    "build_tuned_model_results",
    "build_empirical_prediction_interval",
]
