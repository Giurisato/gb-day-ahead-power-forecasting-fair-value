"""Project-wide paths and small environment helpers.

This module keeps path handling explicit and reusable across notebooks,
scripts, and modules. The main goal is to avoid fragile notebook-specific
relative paths such as ``data/raw/...``.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable


def _find_project_root() -> Path:
    """Infer the project root.

    Priority:
    1. ``CASE_STUDY_ROOT`` environment variable, if explicitly provided.
    2. The parent directory of ``src/`` inferred from this file location.

    Using ``__file__`` makes the path logic stable regardless of where a
    notebook or script is launched from.
    """
    env_root = os.getenv("CASE_STUDY_ROOT")
    if env_root:
        return Path(env_root).expanduser().resolve()

    return Path(__file__).resolve().parents[1]


PROJECT_ROOT = _find_project_root()

DATA_DIR = PROJECT_ROOT / "data"
DATA_RAW = DATA_DIR / "raw"
DATA_INTERIM = DATA_DIR / "interim"
DATA_PROCESSED = DATA_DIR / "processed"

NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"
FIGURES_DIR = PROJECT_ROOT / "figures"
LOGS_DIR = PROJECT_ROOT / "logs"
QA_DIR = PROJECT_ROOT / "qa"
REPORT_DIR = PROJECT_ROOT / "report"
SRC_DIR = PROJECT_ROOT / "src"

OPSD_60MIN_FILENAME = "time_series_60min_singleindex.csv"
OPSD_60MIN_PATH = DATA_RAW / OPSD_60MIN_FILENAME

CANONICAL_GB_FILENAME = "gb_day_ahead_canonical_dataset.csv"
CANONICAL_GB_PATH = DATA_PROCESSED / CANONICAL_GB_FILENAME

MODEL_GB_FILENAME = "gb_day_ahead_model_dataset.csv"
MODEL_GB_PATH = DATA_PROCESSED / MODEL_GB_FILENAME

BASELINE_TEST_PREDICTIONS_PATH = DATA_PROCESSED / "baseline_test_predictions.csv"
BASELINE_HOURLY_ERROR_PATH = DATA_PROCESSED / "baseline_hourly_error.csv"
MODEL_TEST_PREDICTIONS_TUNED_PATH = DATA_PROCESSED / "model_test_predictions_tuned.csv"
TRADING_VIEW_MARKET_TUNED_PATH = DATA_PROCESSED / "trading_view_market_tuned.csv"

LLM_PROMPT_LOG_PATH = LOGS_DIR / "llm_prompt_log.json"
LLM_OUTPUT_LOG_PATH = LOGS_DIR / "llm_output_log.json"


REQUIRED_DIRS = (
    DATA_RAW,
    DATA_INTERIM,
    DATA_PROCESSED,
    NOTEBOOKS_DIR,
    FIGURES_DIR,
    LOGS_DIR,
    QA_DIR,
    REPORT_DIR,
)


def ensure_project_dirs(paths: Iterable[Path] = REQUIRED_DIRS) -> None:
    """Create the standard project directories if they do not exist."""
    for path in paths:
        path.mkdir(parents=True, exist_ok=True)


__all__ = [
    "PROJECT_ROOT",
    "DATA_DIR",
    "DATA_RAW",
    "DATA_INTERIM",
    "DATA_PROCESSED",
    "NOTEBOOKS_DIR",
    "FIGURES_DIR",
    "LOGS_DIR",
    "QA_DIR",
    "REPORT_DIR",
    "SRC_DIR",
    "OPSD_60MIN_FILENAME",
    "OPSD_60MIN_PATH",
    "CANONICAL_GB_PATH",
    "MODEL_GB_PATH",
    "BASELINE_TEST_PREDICTIONS_PATH",
    "BASELINE_HOURLY_ERROR_PATH",
    "MODEL_TEST_PREDICTIONS_TUNED_PATH",
    "TRADING_VIEW_MARKET_TUNED_PATH",
    "LLM_PROMPT_LOG_PATH",
    "LLM_OUTPUT_LOG_PATH",
    "ensure_project_dirs",
]