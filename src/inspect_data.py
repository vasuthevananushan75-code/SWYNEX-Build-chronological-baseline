import pandas as pd

file = "data/raw/previous_task_prepared_time_series.csv"
df = pd.read_csv(file)

df["date"] = pd.to_datetime(df["date"])

print("\n========== DATASET OVERVIEW ==========")
print("Rows:", len(df))
print("SKUs:", df["sku"].nunique())
print("Date range:", df["date"].min(), "to", df["date"].max())

print("\n========== SKU DATE COVERAGE ==========")
for sku, group in df.groupby("sku"):
    group = group.sort_values("date")
    print(
        sku,
        "| Rows:", len(group),
        "| Start:", group["date"].min(),
        "| End:", group["date"].max(),
        "| Observed:", group["units"].notna().sum(),
        "| Missing:", group["units"].isna().sum()
    )

print("\n========== DEMAND STATISTICS ==========")
print(df.groupby("sku")["units"].describe())

print("\n========== MISSING OBSERVATIONS ==========")
print(df[df["units"].isna()].to_string(index=False))

print("\n========== DUPLICATE CHECK ==========")
print("Duplicates:", df.duplicated(["date", "sku"]).sum())

print("\nINSPECTION COMPLETED!")
