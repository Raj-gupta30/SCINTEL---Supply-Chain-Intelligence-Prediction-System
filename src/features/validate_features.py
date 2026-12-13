from pathlib import Path
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

FILE_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "demand_stockout_features.csv"
)

df = pd.read_csv(FILE_PATH)

df["snapshot_date"] = pd.to_datetime(df["snapshot_date"])

keys = ["sku_id", "warehouse_id"]

# duplicate validation
duplicates = df.duplicated(
    keys + ["snapshot_date"]
).sum()

print("Duplicate records:", duplicates)

# date continuity validation
date_gap = (df.sort_values(keys + ["snapshot_date"]).groupby(keys)["snapshot_date"].diff())

gaps = (date_gap > pd.Timedelta(days= 1)).sum()

print("Date gaps:", gaps)

# verify 7 day demand target
grouped = df.groupby(keys)["demand_qty"]

expected_7d = pd.concat([grouped.shift(-i) for i in range(1, 8)], axis = 1).sum(axis= 1, min_count= 7)

valid = df["target_demand_next_7d"].notna()

check_7d = np.allclose(df.loc[valid, "target_demand_next_7d"], expected_7d.loc[valid])

print("7-day target correct:", check_7d)


# verify 28 day demand target
grouped = df.groupby(keys)["demand_qty"]

expected_28d = pd.concat([grouped.shift(-i) for i in range(1, 29)], axis = 1).sum(axis= 1, min_count= 28)

valid = df["target_demand_next_28d"].notna()

check_28d = np.allclose(df.loc[valid, "target_demand_next_28d"], expected_28d.loc[valid])

print("28-day target correct:", check_28d)

# verify stockout target

stockout = df.groupby(keys)["stockout_flag"]

expected_stockout = pd.concat([stockout.shift(-i) for i in range(1, 8)],axis=1).max(axis=1)

valid = df["target_stockout_next_7d"].notna()

check_stockout = np.array_equal(df.loc[valid, "target_stockout_next_7d"].values,expected_stockout.loc[valid].values)

print("Stockout target correct:", check_stockout)


if (
    duplicates == 0
    and gaps == 0
    and check_7d
    and check_28d
    and check_stockout
):
    print("\nALL FEATURE VALIDATION CHECKS PASSED!")

else:
    print("\nFEATURE VALIDATION NEEDS ATTENTION!")