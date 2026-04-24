"""Run the end-to-end GB_GBN power price prototype pipeline.

This script is intentionally simple: it runs the final public-data prototype from
raw OPSD ingestion to canonical dataset creation, modelling dataset creation,
forecast validation, and trader-facing daily view generation.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.config import (
    BASELINE_HOURLY_ERROR_PATH,
    BASELINE_TEST_PREDICTIONS_PATH,
    DATA_PROCESSED,
    MODEL_TEST_PREDICTIONS_TUNED_PATH,
    TRADING_VIEW_MARKET_TUNED_PATH,
    ensure_project_dirs,
)
from src.data_ingestion import (
    build_gb_canonical_dataset,
    load_opsd_timeseries,
    save_gb_canonical_dataset,
)
from src.features import build_model_dataset, save_model_dataset
from src.modeling import (
    DEFAULT_FEATURE_COLUMNS,
    HoldoutMetrics,
    build_baseline_results,
    build_empirical_prediction_interval,
    build_tuned_model_results,
    evaluate_baseline,
    fit_hgbr_model,
    make_time_split,
    run_time_series_cv,
    summarize_hourly_error,
    tune_hgbr,
)
from src.qa import (
    check_duplicate_timestamps,
    summarize_basic_coverage,
    summarize_missingness,
    summarize_time_gaps,
)
from src.trading_view import (
    add_market_reference_signals,
    build_daily_history,
    build_daily_summary_from_predictions,
    build_market_proxy_reference,
    build_trading_view,
    save_trading_view,
)

DEFAULT_PARAM_GRID = [
    {"learning_rate": 0.03, "max_iter": 300, "max_depth": 4, "min_samples_leaf": 20},
    {"learning_rate": 0.05, "max_iter": 300, "max_depth": 4, "min_samples_leaf": 20},
    {"learning_rate": 0.05, "max_iter": 300, "max_depth": 6, "min_samples_leaf": 20},
    {"learning_rate": 0.05, "max_iter": 500, "max_depth": 6, "min_samples_leaf": 20},
    {"learning_rate": 0.05, "max_iter": 300, "max_depth": 6, "min_samples_leaf": 50},
    {"learning_rate": 0.08, "max_iter": 300, "max_depth": 6, "min_samples_leaf": 20},
]


def _save_dataframe(df: pd.DataFrame, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path


def main() -> None:
    ensure_project_dirs()

    # 1. Raw load + canonical dataset
    df_raw = load_opsd_timeseries()
    df_canonical = build_gb_canonical_dataset(df_raw)
    canonical_path = save_gb_canonical_dataset(df_canonical)

    # 2. Canonical QA
    canonical_missing = summarize_missingness(df_canonical)
    canonical_coverage = summarize_basic_coverage(df_canonical)
    canonical_duplicates = check_duplicate_timestamps(df_canonical)

    _save_dataframe(canonical_missing, DATA_PROCESSED / "canonical_missing_summary.csv")

    # 3. Modelling dataset
    df_model = build_model_dataset(df_canonical)
    model_dataset_path = save_model_dataset(df_model)

    model_missing = summarize_missingness(df_model)
    model_gap_summary = summarize_time_gaps(df_model)
    model_duplicates = check_duplicate_timestamps(df_model)

    _save_dataframe(model_missing, DATA_PROCESSED / "model_missing_summary.csv")
    _save_dataframe(model_gap_summary, DATA_PROCESSED / "model_gap_summary.csv")

    # 4. Split + baseline
    train_df, test_df = make_time_split(df_model)
    baseline_metrics = evaluate_baseline(test_df)
    baseline_results = build_baseline_results(test_df)
    baseline_hourly_error = summarize_hourly_error(baseline_results, ["baseline_abs_error"])

    _save_dataframe(baseline_results, BASELINE_TEST_PREDICTIONS_PATH)
    _save_dataframe(baseline_hourly_error, BASELINE_HOURLY_ERROR_PATH)

    # 5. Model validation and tuning
    cv_results = run_time_series_cv(df_model)
    tuning_results = tune_hgbr(df_model, DEFAULT_PARAM_GRID)
    best_params = tuning_results.iloc[0][["learning_rate", "max_iter", "max_depth", "min_samples_leaf"]].to_dict()
    best_params = {
        "learning_rate": float(best_params["learning_rate"]),
        "max_iter": int(best_params["max_iter"]),
        "max_depth": int(best_params["max_depth"]),
        "min_samples_leaf": int(best_params["min_samples_leaf"]),
    }

    X_train = train_df[list(DEFAULT_FEATURE_COLUMNS)].copy()
    y_train = train_df["day_ahead_price"].copy()
    X_test = test_df[list(DEFAULT_FEATURE_COLUMNS)].copy()
    y_test = test_df["day_ahead_price"].copy()

    tuned_model = fit_hgbr_model(X_train, y_train, params=best_params)
    tuned_model_pred = tuned_model.predict(X_test)
    train_pred = tuned_model.predict(X_train)

    lower_q, upper_q = build_empirical_prediction_interval(y_train, train_pred)
    tuned_results = build_tuned_model_results(
        test_df=test_df,
        model_pred=tuned_model_pred,
        lower_q=lower_q,
        upper_q=upper_q,
    )
    _save_dataframe(tuned_results, MODEL_TEST_PREDICTIONS_TUNED_PATH)
    _save_dataframe(cv_results, DATA_PROCESSED / "cv_results.csv")
    _save_dataframe(tuning_results, DATA_PROCESSED / "tuning_results.csv")

    tuned_metrics = HoldoutMetrics(
        baseline_mae=baseline_metrics["baseline_mae"],
        baseline_rmse=baseline_metrics["baseline_rmse"],
        model_mae=float((tuned_results["model_abs_error"]).mean()),
        model_rmse=float((((tuned_results["actual_price"] - tuned_results["model_pred"]) ** 2).mean()) ** 0.5),
    )

    # 6. Trading translation
    daily_history = build_daily_history(df_model)
    daily_history_full, market_reference_daily = build_market_proxy_reference(daily_history)
    daily_summary = build_daily_summary_from_predictions(tuned_results)
    daily_summary = add_market_reference_signals(daily_summary, market_reference_daily)
    trading_view, spread_signal_threshold = build_trading_view(
        daily_summary,
        directional_threshold=tuned_metrics.model_mae,
    )
    trading_view_path = save_trading_view(trading_view)

    _save_dataframe(daily_history_full, DATA_PROCESSED / "daily_history_full.csv")
    _save_dataframe(market_reference_daily, DATA_PROCESSED / "market_reference_daily.csv")
    _save_dataframe(daily_summary, DATA_PROCESSED / "daily_summary_tuned.csv")

    # 7. Compact pipeline summary for README / notes / LLM payloads later
    summary = {
        "canonical_dataset_path": str(canonical_path),
        "model_dataset_path": str(model_dataset_path),
        "baseline_predictions_path": str(BASELINE_TEST_PREDICTIONS_PATH),
        "baseline_hourly_error_path": str(BASELINE_HOURLY_ERROR_PATH),
        "tuned_predictions_path": str(MODEL_TEST_PREDICTIONS_TUNED_PATH),
        "trading_view_path": str(trading_view_path),
        "canonical_row_count": len(df_canonical),
        "model_row_count": len(df_model),
        "canonical_duplicate_timestamps": canonical_duplicates,
        "model_duplicate_timestamps": model_duplicates,
        "canonical_coverage": {
            "row_count": canonical_coverage["row_count"],
            "column_count": canonical_coverage["column_count"],
            "start_timestamp": str(canonical_coverage["start_timestamp"]),
            "end_timestamp": str(canonical_coverage["end_timestamp"]),
        },
        "baseline_metrics": baseline_metrics,
        "tuned_model_metrics": {
            "model_mae": tuned_metrics.model_mae,
            "model_rmse": tuned_metrics.model_rmse,
        },
        "prediction_interval": {
            "lower_q": lower_q,
            "upper_q": upper_q,
        },
        "best_hgbr_params": best_params,
        "spread_signal_threshold": spread_signal_threshold,
        "cv_mean": cv_results.mean(numeric_only=True).to_dict(),
    }

    summary_path = DATA_PROCESSED / "pipeline_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("Pipeline complete.")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
