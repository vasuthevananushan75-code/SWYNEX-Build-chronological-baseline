import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

df = pd.read_csv("data/processed/baseline_predictions.csv")
df["date"] = pd.to_datetime(df["date"])

out = Path("outputs/charts")
out.mkdir(parents=True, exist_ok=True)

for sku in sorted(df["sku"].unique()):
    d = df[df["sku"] == sku].sort_values("date")
    plt.figure(figsize=(12, 5))

    plt.plot(d["date"], d["actual_units"],
             marker="o", label="Actual")

    plt.plot(d["date"], d["last_value_prediction"],
             linestyle="--", label="Last Value")

    plt.plot(d["date"], d["moving_average_prediction"],
             linestyle=":", label="Moving Average 7")

    plt.title(f"Baseline Forecast Comparison - {sku}")
    plt.xlabel("Date")
    plt.ylabel("Demand (Units)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.xticks(rotation=45)
    plt.tight_layout()

    plt.savefig(out / f"{sku}_baseline_comparison.png", dpi=300)
    plt.close()

print("All SKU comparison charts created!")
