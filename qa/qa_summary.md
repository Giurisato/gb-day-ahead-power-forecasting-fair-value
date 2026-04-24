## Market selection
I compared data availability across eligible public markets in the OPSD dataset and selected GB_GBN because it offered a strong combination of:
- allowed market under the case study scope
- day-ahead price availability
- load forecast availability
- wind generation availability
- solar generation availability
- substantially longer jointly usable history than DE_LU

## Canonical dataset
- Source: OPSD time_series_60min_singleindex.csv
- Market: GB_GBN
- Canonical columns:
  - timestamp
  - day_ahead_price
  - load_forecast
  - wind_generation
  - solar_generation
  - market
  - data_source

## Selected modeling window
- Last 24 months available in the jointly usable history
- Start: 2018-09-30 23:00:00+00:00
- End: 2020-09-30 23:00:00+00:00

## Missingness in selected 24-month window
- day_ahead_price: 0.165%
- load_forecast: 0.684%
- wind_generation: 0.000%
- solar_generation: 0.034%

## Modeling dataset decision
- Rows with missing target or selected drivers were removed only in the final modeling dataset.
- The canonical standardized dataset was preserved separately to keep the ingestion layer reusable with future data sources.