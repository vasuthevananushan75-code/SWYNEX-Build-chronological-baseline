import pandas as pd
from pathlib import Path

INPUT = Path("data/raw/practice-data.csv")
TEMPLATE = Path("data/raw/validation-template.csv")
OUTPUT = Path("data/processed/validation_results.csv")

def validate_data(df):

    required = ["date", "sku", "units", "promotion"]

    if df.empty:
        return False, "Empty dataset"

    if not all(c in df.columns for c in required):
        return False, "Missing required columns"

    if df[required].isnull().any().any():
        return False, "Missing values"

    if pd.to_datetime(df["date"], errors="coerce").isna().any():
        return False, "Invalid dates"

    if df.duplicated(["date", "sku"]).any():
        return False, "Duplicate records"

    if (df["units"] < 0).any():
        return False, "Negative demand"

    return True, "Validation passed"


normal = pd.read_csv(INPUT)

test_cases = [
    ("T01", "Normal input", normal, True),
    ("T02", "Empty input", normal.iloc[0:0], False),
]

invalid = normal.head(1).copy()
invalid.loc[invalid.index[0], "units"] = -5

test_cases.append(
    ("T03", "Constraint violation", invalid, False)
)

results = pd.read_csv(TEMPLATE, dtype=str).fillna("")

for test_id, name, data, expected in test_cases:

    observed, evidence = validate_data(data)

    expected_text = "Accepted" if expected else "Rejected"
    observed_text = "Accepted" if observed else "Rejected"

    passed = observed == expected

    mask = results["test_id"] == test_id

    results.loc[mask, "expected"] = expected_text
    results.loc[mask, "observed"] = observed_text
    results.loc[mask, "pass_fail"] = "PASS" if passed else "FAIL"
    results.loc[mask, "evidence"] = evidence

results.to_csv(OUTPUT, index=False)

print("\n========== VALIDATION RESULTS ==========")
print(results.to_string(index=False))

print("\nPassed:", (results["pass_fail"] == "PASS").sum())
print("Failed:", (results["pass_fail"] == "FAIL").sum())

if not results["pass_fail"].eq("PASS").all():
    raise SystemExit("Validation failed!")

print("\nVALIDATION COMPLETED SUCCESSFULLY!")
