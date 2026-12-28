import pandas as pd
import numpy as np
from pathlib import Path

INPUT = Path("data/raw/previous_task_prepared_time_series.csv")
OUTPUT = Path("data/processed")
OUTPUT.mkdir(parents=True, exist_ok=True)

WINDOW = 7
TRAIN_RATIO = 0.80

# Load data
df = pd.read_csv(INPUT)
df["date"] = pd.to_datetime(df["date"])
df = df.sort_values(["sku", "date"])

all_dates = sorted(df["date"].unique())
split_index = int(len(all_dates) * TRAIN_RATIO)

train_dates = all_dates[:split_index]
test_dates = all_dates[split_index:]

print("Training dates:", len(train_dates))
print("Testing dates:", len(test_dates))
print("Training ends:", train_dates[-1])
print("Testing starts:", test_dates[0])

predictions = []

for sku in sorted(df["sku"].unique()):

    sku_data = df[df["sku"] == sku].copy()

    train = sku_data[sku_data["date"].isin(train_dates)]
    test = sku_data[sku_data["date"].isin(test_dates)]

    # Only observed training demand is used
    history = train["units"].dropna()

    if len(history) < WINDOW:
        raise ValueError(f"Insufficient training history for {sku}")

    # Last-value baseline
    last_value = history.iloc[-1]

    # Moving-average baseline
    moving_average = history.tail(WINDOW).mean()

    for _, row in test.iterrows():

        predictions.append({
            "date": row["date"],
            "sku": sku,
            "actual_units": row["units"],
            "last_value_prediction": last_value,
            "moving_average_prediction": moving_average
        })

results = pd.DataFrame(predictions)

# Save predictions
results.to_csv(
    OUTPUT / "baseline_predictions.csv",
    index=False
)

# Evaluate only dates with known actual demand
valid = results.dropna(subset=["actual_units"]).copy()

metrics = []

for sku, group in valid.groupby("sku"):

    actual = group["actual_units"].to_numpy()

    for method, column in [
        ("Last Value", "last_value_prediction"),
        ("Moving Average 7", "moving_average_prediction")
    ]:

        predicted = group[column].to_numpy()

        mae = np.mean(np.abs(actual - predicted))
        rmse = np.sqrt(np.mean((actual - predicted) ** 2))

        metrics.append({
            "sku": sku,
            "method": method,
            "observations": len(group),
            "MAE": round(mae, 3),
            "RMSE": round(rmse, 3)
        })

metrics_df = pd.DataFrame(metrics)

metrics_df.to_csv(
    OUTPUT / "baseline_metrics.csv",
    index=False
)

print("\n========== BASELINE METRICS ==========")
print(metrics_df.to_string(index=False))

print("\n========== EVALUATION SUMMARY ==========")
print("Total test dates:", len(test_dates))
print("Scored observations:", len(valid))
print("Missing actual observations:", results["actual_units"].isna().sum())

print("\nSaved:")
print(OUTPUT / "baseline_predictions.csv")
print(OUTPUT / "baseline_metrics.csv")

print("\nBASELINE FORECASTING COMPLETED!")
