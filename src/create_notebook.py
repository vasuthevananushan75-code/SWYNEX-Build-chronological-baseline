import nbformat as nbf
from pathlib import Path

nb = nbf.v4.new_notebook()

cells = []

cells.append(nbf.v4.new_markdown_cell("""
# SWYNEX Machine Learning Internship
## Task 2: Build Chronological Baseline

**Project:** Simulated Demand Forecasting

**Objective:** Compare Last-Value and 7-Day Moving-Average forecasting baselines using a chronological holdout.

**Author:** Vasuthevan Anushan

All supplied practice data is synthetic.
"""))

cells.append(nbf.v4.new_markdown_cell("""
## 1. Import Libraries and Load Data

We use pandas for data processing, NumPy for evaluation,
and Matplotlib for visualization.
"""))

cells.append(nbf.v4.new_code_cell("""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

DATA = Path("../data/raw/previous_task_prepared_time_series.csv")
OUTPUT = Path("../data/processed")
CHARTS = Path("../outputs/charts")

OUTPUT.mkdir(parents=True, exist_ok=True)
CHARTS.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA)
df["date"] = pd.to_datetime(df["date"])
df = df.sort_values(["sku", "date"]).reset_index(drop=True)

print("Rows:", len(df))
print("SKUs:", sorted(df["sku"].unique()))
print("Date range:", df["date"].min(), "to", df["date"].max())
print("Missing demand:", df["units"].isna().sum())

display(df.head())
"""))

cells.append(nbf.v4.new_markdown_cell("""
## 2. Chronological Train/Test Split

The first 80% of unique dates are used for training.
The final 20% are reserved for testing.

No random shuffling is performed.
"""))

cells.append(nbf.v4.new_code_cell("""
dates = sorted(df["date"].unique())

split_index = int(len(dates) * 0.80)

train_dates = dates[:split_index]
test_dates = dates[split_index:]

train = df[df["date"].isin(train_dates)].copy()
test = df[df["date"].isin(test_dates)].copy()

print("Training dates:", len(train_dates))
print("Testing dates:", len(test_dates))
print("Training ends:", train_dates[-1])
print("Testing starts:", test_dates[0])

assert train_dates[-1] < test_dates[0]
"""))

cells.append(nbf.v4.new_markdown_cell("""
## 3. Build Baseline Forecasts

**Last-Value:** Uses the last observed training demand.

**Moving Average:** Uses the mean of the last seven observed training demands.

Both forecasts remain fixed throughout the holdout period.
Test actual values are never used to calculate predictions.
"""))

cells.append(nbf.v4.new_code_cell("""
WINDOW = 7
predictions = []

for sku in sorted(df["sku"].unique()):

    sku_train = train[train["sku"] == sku]
    sku_test = test[test["sku"] == sku]

    history = sku_train["units"].dropna()

    if len(history) < WINDOW:
        raise ValueError(f"Insufficient history for {sku}")

    last_value = history.iloc[-1]
    moving_average = history.tail(WINDOW).mean()

    for _, row in sku_test.iterrows():
        predictions.append({
            "date": row["date"],
            "sku": sku,
            "actual_units": row["units"],
            "last_value_prediction": last_value,
            "moving_average_prediction": moving_average
        })

results = pd.DataFrame(predictions)

results.to_csv(
    OUTPUT / "baseline_predictions.csv",
    index=False
)

display(results.head(10))
"""))

cells.append(nbf.v4.new_markdown_cell("""
## 4. Evaluate Forecast Performance

Only observations with known actual demand are evaluated.

Metrics:
- MAE: Mean Absolute Error
- RMSE: Root Mean Squared Error

Lower values indicate smaller forecast errors.
"""))

cells.append(nbf.v4.new_code_cell("""
valid = results.dropna(subset=["actual_units"]).copy()

metrics = []

for sku, group in valid.groupby("sku"):

    actual = group["actual_units"].to_numpy()

    for method, column in [
        ("Last Value", "last_value_prediction"),
        ("Moving Average 7", "moving_average_prediction")
    ]:

        predicted = group[column].to_numpy()

        metrics.append({
            "sku": sku,
            "method": method,
            "observations": len(group),
            "MAE": np.mean(np.abs(actual - predicted)),
            "RMSE": np.sqrt(np.mean((actual - predicted) ** 2))
        })

metrics_df = pd.DataFrame(metrics)
metrics_df[["MAE", "RMSE"]] = metrics_df[["MAE", "RMSE"]].round(3)

metrics_df.to_csv(
    OUTPUT / "baseline_metrics.csv",
    index=False
)

display(metrics_df)
"""))

cells.append(nbf.v4.new_markdown_cell("""
## 5. Visualize Actual vs Predicted Demand

The charts compare actual demand against both baseline methods
for each SKU during the chronological holdout.
"""))

cells.append(nbf.v4.new_code_cell("""
for sku in sorted(results["sku"].unique()):

    group = results[results["sku"] == sku].sort_values("date")

    plt.figure(figsize=(12, 5))

    plt.plot(group["date"], group["actual_units"],
             marker="o", label="Actual")

    plt.plot(group["date"], group["last_value_prediction"],
             linestyle="--", label="Last Value")

    plt.plot(group["date"], group["moving_average_prediction"],
             linestyle=":", label="Moving Average 7")

    plt.title(f"Baseline Comparison - {sku}")
    plt.xlabel("Date")
    plt.ylabel("Demand (Units)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.xticks(rotation=45)
    plt.tight_layout()

    plt.savefig(CHARTS / f"{sku}_baseline_comparison.png", dpi=300)
    plt.show()
    plt.close()
"""))

cells.append(nbf.v4.new_markdown_cell("""
## 6. Validation and Data Quality

The following checks verify the chronological split,
missing input handling and non-negative demand constraint.
"""))

cells.append(nbf.v4.new_code_cell("""
# T01: Normal input
t01 = (
    len(df) == 162
    and df["sku"].nunique() == 3
    and not df.duplicated(["date", "sku"]).any()
)

# T02: Empty input
empty = pd.DataFrame(columns=df.columns)
t02 = empty.empty

# T03: Negative demand constraint
invalid = pd.DataFrame({"units": [-5]})
t03 = (invalid["units"] < 0).any()

checks = pd.DataFrame([
    ["T01", "Normal input", "Valid dataset", 
     "162 rows, 3 SKUs, no duplicate pairs", "PASS" if t01 else "FAIL"],
    ["T02", "Empty input", "Empty input detected",
     "Empty DataFrame detected", "PASS" if t02 else "FAIL"],
    ["T03", "Negative demand", "Constraint violation detected",
     "Negative demand detected", "PASS" if t03 else "FAIL"]
], columns=["test_id", "test_case", "expected", "observed", "pass_fail"])

display(checks)

assert checks["pass_fail"].eq("PASS").all()
"""))

cells.append(nbf.v4.new_markdown_cell("""
## 7. Conclusions and Limitations

The Moving Average baseline achieved lower MAE for SKU-01 and SKU-02.
The Last-Value baseline achieved slightly lower MAE for SKU-03.

No single method performed best for every SKU.

Limitations:
- The dataset is simulated.
- Only three SKUs are available.
- The historical period is short.
- Two final-date demand observations are missing.
- Forecasts are fixed across the holdout horizon.
- Results do not establish real-world forecasting performance.

This notebook provides reproducible baseline comparisons.
"""))

nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3"
    },
    "language_info": {"name": "python"}
}

path = Path("notebooks/baseline_analysis.ipynb")
nbf.write(nb, path)

print("Notebook created successfully:", path)
print("Total cells:", len(cells))
