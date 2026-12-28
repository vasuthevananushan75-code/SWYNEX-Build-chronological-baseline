# Task 2 - Assumptions and Decisions

## Project
SWYNEX Machine Learning Internship
Build Chronological Baseline
Simulated Demand Forecasting

## Dataset
- Original observations: 160
- SKUs: 3
- Date range: 2026-01-01 to 2026-02-23
- Frequency: Daily
- Demand field: units
- Promotion field: promotion

## Forecasting Methods

### 1. Last-Value Baseline
The last observed demand value from the training period
is used as the prediction throughout the test period.

### 2. Moving Average Baseline
The average of the last seven observed training demand
values is used as the prediction throughout the test period.

## Chronological Split
- Training: First 80% of unique dates (43 days)
- Testing: Final 20% of unique dates (11 days)
- Random shuffling was not used.
- Test actual values were not used to generate predictions.

## Missing Data
Two missing observations were identified:
- SKU-02: 2026-02-23
- SKU-03: 2026-02-23

Missing demand values were not replaced with zero.
Only observed actual values were used for evaluation.

## Evaluation Metrics
- MAE: Mean Absolute Error
- RMSE: Root Mean Squared Error

Lower values indicate smaller forecast errors.

## Validation
- T01 Normal input: PASS
- T02 Empty input: PASS
- T03 Constraint violation: PASS

## Results
Moving Average achieved lower MAE for SKU-01 and SKU-02.
Last Value achieved lower MAE for SKU-03.

## Limitations
- Dataset contains synthetic practice values.
- Only three SKUs are available.
- Historical period is relatively short.
- Two test-period observations are missing.
- Forecasts are fixed throughout the test horizon.
- Results do not establish real-world forecast accuracy.

## Reproducibility
Original input files are stored in data/raw.
Prepared predictions and metrics are stored in data/processed.
Python scripts are stored in src.
Notebook is stored in notebooks.
Charts are stored in outputs/charts.
