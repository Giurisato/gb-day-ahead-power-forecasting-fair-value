# GB Day-Ahead Power Forecasting and Fair Value Translation

A compact personal project on public-data power price forecasting and trader-facing fair-value translation.

## Overview

This repository contains a compact prototype for GB day-ahead power price forecasting built on public data.

The project is designed around a simple idea: do not stop at an hourly forecast. Start with public data ingestion and QA, build a clean modelling dataset, compare transparent benchmarks with a stronger non-linear model, and then translate the hourly output into a daily fair-value view that is easier to discuss from a market perspective.

The final market is **GB_GBN** within the public **Open Power System Data (OPSD)** hourly package. I chose it because it gave the cleanest jointly usable coverage for day-ahead price, load forecast, wind generation, and solar generation, while keeping the workflow reproducible and easy to review.

## What this project shows

This project demonstrates:

- public-data power market QA and source selection
- disciplined hourly forecasting with transparent benchmarks
- translation from raw hourly forecasts into a trader-facing daily view
- a narrow LLM layer used only for structured note generation

## Architecture at a glance

```text
OPSD raw data
    ↓
canonical dataset
    ↓
modelling dataset
    ↓
baseline / Ridge / tuned HGBR
    ↓
hourly holdout predictions + 80% interval
    ↓
daily baseload / peak / off-peak translation
    ↓
market-aware proxy reference
    ↓
direction / shape / conviction view
    ↓
LLM-generated analyst note from structured outputs
```

## Selected figures

### Holdout behaviour
![First week of holdout: actual vs baseline vs tuned forecast](figures/holdout_first_week_comparison.png)

### Daily fair-value translation
![First 30 holdout days: forecast baseload vs market-aware reference](figures/forecast_vs_market_reference_first_30_days.png)

## Data choice

### Why GB_GBN

The final selected market is **GB_GBN**.

This was not chosen because it is always the best market in absolute terms, but because within the public OPSD package used for the prototype it gave the cleanest jointly usable coverage for:

- day-ahead price
- load forecast
- wind generation
- solar generation

### Why OPSD

The main source used is the public **Open Power System Data (OPSD)** hourly time series dataset.

That was a deliberate decision. Stable public coverage and fast reproducibility were more valuable here than building a more fragile ingestion path around less stable endpoints. The goal was to spend time on forecast quality, validation, and trading translation rather than on source friction.

## Repository structure

```text
case_study/
├─ data/
│  ├─ raw/
│  │  └─ README.md
│  └─ processed/
├─ figures/
├─ logs/
├─ notebooks/
│  ├─ 01_data_selection_and_qa.ipynb
│  ├─ 02_modeling.ipynb
│  └─ 03_trading_translation_and_llm.ipynb
├─ qa/
├─ report/
│  └─ gb_day_ahead_fair_value_report.pdf
├─ src/
│  ├─ __init__.py
│  ├─ config.py
│  ├─ data_ingestion.py
│  ├─ features.py
│  ├─ modeling.py
│  ├─ qa.py
│  ├─ trading_view.py
│  ├─ llm_tools.py
│  └─ run_pipeline.py
├─ README.md
├─ requirements.txt
└─ .gitignore
```

## Project design

### 1. Canonical dataset vs modelling dataset

A key design choice in this repo is the separation between a **canonical dataset** and a stricter **modelling dataset**.

The canonical dataset standardises provider-specific raw fields into an internal schema:

- `timestamp`
- `day_ahead_price`
- `load_forecast`
- `wind_generation`
- `solar_generation`
- `market`
- `data_source`

This keeps downstream logic independent from source-specific column names and makes the workflow easier to extend.

The modelling dataset is intentionally stricter. It keeps:

- the selected final time window
- complete rows for the target and three core drivers
- rows where exact lag features are available

### 2. Stable logic in `src/`, notebooks as final narrative

The stable logic lives in `src/`. The notebooks are the final narrative layer rather than a place to store all project code.

This keeps the repo easier to review and makes the workflow more reproducible.

### 3. No imputation of target or core drivers

I do **not** impute the day-ahead price target or the main drivers in the core modelling path.

Instead, I use complete-case filtering and document the resulting gaps explicitly. In this case, that is more defensible than smoothing or interpolating away gaps in a power price forecasting workflow.

### 4. Exact timestamp-based lag features

Lag features are built using **exact timestamp alignment**, not simple positional shifting.

This matters because the retained modelling window contains a small number of clustered missing timestamps. Using exact timestamp lags keeps the feature definition correct even when the series is not perfectly contiguous.

## Pipeline summary

### 1. Data ingestion and canonicalisation

The ingestion layer loads the OPSD hourly dataset and maps the selected GB fields into a canonical internal schema.

Main steps:
- load public source data
- validate required fields
- rename to canonical names
- convert timestamps to UTC
- attach market and source metadata

Relevant module:
- `src/data_ingestion.py`

### 2. QA and market screening

The QA layer is used both for market selection and final data checks.

Checks include:
- coverage and date range
- missingness by column
- duplicate timestamps
- time-gap inspection
- focused descriptive summaries

The retained modelling window shows a small amount of missingness that is clustered rather than spread across the series. That looks more like a small number of source-side publication or availability gaps than a genuinely broken hourly dataset. Here, documenting those gaps clearly is more defensible than interpolating the target or the main drivers.

Relevant module:
- `src/qa.py`

### 3. Feature engineering

The final modelling feature set is deliberately compact:

- `load_forecast`
- `wind_generation`
- `solar_generation`
- `hour`
- `day_of_week`
- `is_weekend`
- `month`
- `price_lag_24h`
- `price_lag_168h`

This is enough to support a useful prototype without turning the model layer into a feature dump.

Relevant module:
- `src/features.py`

### 4. Forecasting and validation

The forecasting workflow uses a chronological train/test split and compares three levels of model complexity:

- **Baseline:** same hour previous day
- **Simple comparator:** Ridge regression
- **Main improved model:** `HistGradientBoostingRegressor`

This makes model selection more credible than comparing the baseline directly to a single non-linear model.

#### Main holdout results

Main holdout results for the final tuned model:

- **Baseline MAE:** 6.45
- **Baseline RMSE:** 10.68
- **Tuned HGBR MAE:** 4.39
- **Tuned HGBR RMSE:** 6.97

This is a clear improvement on the main holdout.

A simple Ridge comparator also improves materially on the baseline, which shows that the feature set contains usable signal even under a lighter specification. The tuned HGBR is kept as the main model because it gives the strongest holdout result while remaining compact and fast enough to validate properly.

#### Validation stance

I deliberately avoid overclaiming robustness.

The chronological cross-validation evidence is mixed. The model is not uniformly stronger than the naive baseline across all folds, and the baseline remains competitive on average CV MAE. I treat this as a sign of regime sensitivity rather than pretending the improved model is dominant in all periods.

That is still useful in a trading context. It shows:
- the naive baseline is meaningful
- the feature set carries usable signal
- the improved model adds value in the final target window
- temporal instability is explicit rather than hidden

#### Additional diagnostics

Validation goes beyond MAE and RMSE. I also check:

- **mean error / bias**  
  to see whether the model systematically over- or under-predicts

- **empirical 80% prediction interval coverage**  
  to see whether uncertainty is too narrow or too wide

- **hourly change-direction hit rate**  
  as a practical reactivity check to see whether the model reacts better than the baseline to short-term moves

This is not a full trading backtest, but it gives a more useful read on behaviour than point metrics alone.

Relevant module:
- `src/modeling.py`

### 5. Trading translation

The hourly forecast is translated into a daily trader-facing view.

The daily aggregation includes:
- baseload
- peak
- off-peak
- peak/off-peak spread

Peak is defined as **08:00–19:00**, and off-peak as the remaining hours.

I then compare the forecast to a **market-aware proxy reference** rather than using the technical baseline itself as the trading benchmark.

That distinction matters:

- the **technical benchmark** is the same-hour-previous-day baseline
- the **trader-facing reference** is a simplified market-aware proxy used to frame the daily view

#### Market-aware proxy reference

The reference is built from:
- recent baseload anchors
- a conditional historical level component
- a historical shape anchor for peak/off-peak spread

In the final version, the conditional baseload and shape anchors are built using **prior-history averages only**, rather than full-sample averages. That makes the translation layer more realistic as a live-facing proxy and avoids a full-sample shortcut.

#### Trading output

The final daily table includes:

- `forecast_vs_market_baseload`
- `forecast_vs_market_spread`
- `direction_view_market`
- `shape_view_market`
- `signal_to_uncertainty`
- `conviction_market`

Operationally, the daily view is used as a relative DA-to-curve overlay: a bearish baseload view versus the market-aware reference with a peak-led shape implies weaker day-ahead fair value overall but tighter intraday structure. The view is invalidated by material revisions to demand, wind or solar, outages or deratings, or interconnector flows.

Relevant module:
- `src/trading_view.py`

### 6. LLM integration

The AI component is deliberately narrow.

I do not use the LLM to forecast prices or decide the trading signal. The forecast, interval, and trader-facing state are produced in Python first, and the LLM is used only to turn those structured outputs into a short analyst-style note.

The workflow includes:
- a structured payload
- a controlled prompt
- a dry-run mode
- explicit prompt/output logging

This keeps the AI step useful without letting it become opaque.

Relevant module:
- `src/llm_tools.py`

## Notebooks

### `01_data_selection_and_qa.ipynb`
Final narrative notebook for:
- source choice
- market screening
- case-eligible shortlist
- canonical dataset build
- QA results
- missingness and gap interpretation

### `02_modeling.ipynb`
Final narrative notebook for:
- modelling dataset build
- baseline
- Ridge comparator
- initial and tuned HGBR
- chronological CV
- uncertainty
- behavioural diagnostics

### `03_trading_translation_and_llm.ipynb`
Final narrative notebook for:
- daily trader-facing translation
- market-aware reference
- final trading view
- structured LLM payload
- dry run and optional real LLM call

## Main outputs

Reviewed final outputs:
- `data/processed/gb_day_ahead_canonical_dataset.csv`
- `data/processed/gb_day_ahead_model_dataset.csv`
- `data/processed/model_test_predictions_tuned.csv`
- `data/processed/trading_view_market_tuned.csv`
- `logs/llm_prompt_log.json`
- `logs/llm_output_log.json`
- `report/gb_day_ahead_fair_value_report.pdf`

The script-based pipeline also writes additional summary artefacts under `data/processed/`, including tuning, cross-validation, daily summary, reference, and pipeline summary files.

## Data access

The raw OPSD hourly file is not versioned in this repository because it exceeds GitHub's file-size limit.

To rerun the full pipeline, download the public OPSD file `time_series_60min_singleindex.csv` and place it under `data/raw/`.

A short note is also included in `data/raw/README.md`.

## How to review

The easiest way to review the project is to run the final notebooks in order:

1. `01_data_selection_and_qa.ipynb`
2. `02_modeling.ipynb`
3. `03_trading_translation_and_llm.ipynb`

Stable logic lives in `src/`, while the notebooks provide the final narrative and outputs.

## How to run

Install dependencies from `requirements.txt`.

### Minimal run commands

Create an environment and install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Launch Jupyter:

```bash
jupyter lab
```

You can also run the full pipeline from the repository root:

```bash
python -m src.run_pipeline
```

If you want to run the real LLM call, export the API key first:

```bash
export OPENAI_API_KEY="your_key_here"
```

Do not place API keys in notebooks or source files.

## Caveats

This is a prototype, not a production trading stack.

Important caveats:

- the improved model performs well on the main holdout, but the gain is not stable across all chronological CV folds
- the naive baseline remains meaningful and competitive
- the market-aware reference is a simplified proxy for trader-facing interpretation, not a live curve reconstruction
- clustered source-side gaps are documented rather than imputed away
- the LLM is used only as an automation layer for interpretation, not as part of forecast generation

## What I would extend next

If I took this beyond project scope, the next steps would be:

- add richer fundamentals and cross-market context
- introduce a stricter walk-forward validation design
- test explicit event and regime features
- evaluate the daily fair-value view against realised directional outcomes more formally
- connect the fair-value layer to a broader prompt-curve framework rather than a daily proxy only

## License

This project is released under the MIT License.
