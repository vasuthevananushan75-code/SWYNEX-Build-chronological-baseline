# SWYNEX - Build Chronological Baseline

## Project
Machine Learning Internship - Task 2
Demand Forecasting (Simulated)

## Objective
Compare Last-Value and 7-Day Moving-Average
forecasting baselines using a chronological holdout.

## Dataset
- 160 original observations
- 3 SKUs
- 54 calendar dates
- Daily demand data
- Synthetic practice dataset

## Methods
1. Last-Value Baseline
2. Moving-Average Baseline (7 observations)

## Chronological Evaluation
- Training: First 80% of dates
- Testing: Final 20% of dates
- No random shuffling
- No future actual values used for predictions

## Evaluation
- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)

## Validation
Three validation cases:
- Normal input
- Empty input
- Negative demand constraint violation

All three validation cases passed.

## Results
Moving Average achieved lower MAE for SKU-01
and SKU-02. Last Value performed slightly better
for SKU-03.

## Project Structure
- data/raw: Supplied and previous task inputs
- data/processed: Predictions, metrics and validation
- notebooks: Baseline analysis notebook
- src: Python scripts
- outputs/charts: Forecast comparison charts
- assumptions.md: Decisions and limitations

## Installation
pip install -r requirements.txt

## Run
python src/inspect_data.py
python src/baseline.py
python src/visualize_baseline.py
python src/validation.py

## Notebook
notebooks/baseline_analysis.ipynb

## Author
Vasuthevan Anushan

## Disclaimer
This is a simulated educational project.
It does not use real commercial customer data.
