from pathlib import Path
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_PATH = PROJECT_ROOT / "data" / "synthetic" / "inventory_daily.csv"

FEATURE_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "demand_stockout_features.csv"
)


keys = ["sku_id", "warehouse_id"]
date_key = keys + ["snapshot_date"]

raw = pd.read_csv(RAW_PATH)
df = pd.read_csv(FEATURE_PATH)

raw["snapshot_date"] = pd.to_datetime(raw["snapshot_date"])
df["snapshot_date"] = pd.to_datetime(df["snapshot_date"])

raw = raw.sort_values(date_key).reset_index(drop=True)
df = df.sort_values(date_key).reset_index(drop=True)

# duplicate validation
duplicates = df.duplicated(
    keys + ["snapshot_date"]
).sum()

print("Duplicate records:", duplicates)

# date continuity validation
date_gap = (df.sort_values(keys + ["snapshot_date"]).groupby(keys)["snapshot_date"].diff())

gaps = (date_gap > pd.Timedelta(days= 1)).sum()

print("Date gaps:", gaps)

# independent target calculation
def future_sum(series, window):

    return pd.concat(
        [series.shift(-i) for i in range(1, window + 1)],
        axis=1
    ).sum(axis=1, min_count=window)


def future_max(series, window):

    return pd.concat(
        [series.shift(-i) for i in range(1, window + 1)],
        axis=1
    ).max(axis=1, skipna= False)


# Calculate targets using FULL original data

raw["expected_7d"] = (
    raw.groupby(keys)["demand_qty"]
    .transform(lambda s: future_sum(s, 7))
)

raw["expected_28d"] = (
    raw.groupby(keys)["demand_qty"]
    .transform(lambda s: future_sum(s, 28))
)

raw["expected_stockout_7d"] = (
    raw.groupby(keys)["stockout_flag"]
    .transform(lambda s: future_max(s, 7))
)

comparison = df.merge(
    raw[
        date_key + [
            "expected_7d",
            "expected_28d",
            "expected_stockout_7d"
        ]
    ],
    on=date_key,
    how="left",
    validate="one_to_one"
)


# verify 7 day demand target
check_7d = (
    comparison["expected_7d"].notna().all()
    and np.allclose(
        comparison["target_demand_next_7d"],
        comparison["expected_7d"],
        rtol=1e-9,
        atol=1e-9
    )
)

print("7-day target correct:", check_7d)


# verify 28 day demand target
check_28d = (
    comparison["expected_28d"].notna().all()
    and np.allclose(
        comparison["target_demand_next_28d"],
        comparison["expected_28d"],
        rtol=1e-9,
        atol=1e-9
    )
)

print("28-day target correct:", check_28d)

# verify stockout target
check_stockout = (
    comparison["expected_stockout_7d"].notna().all()
    and np.array_equal(
        comparison["target_stockout_next_7d"].to_numpy(),
        comparison["expected_stockout_7d"].to_numpy()
    )
)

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