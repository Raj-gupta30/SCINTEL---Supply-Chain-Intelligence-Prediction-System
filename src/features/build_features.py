from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = PROJECT_ROOT / "data" / "synthetic"
OUTPUT_PATH = PROJECT_ROOT / "data" / "processed"

OUTPUT_PATH.mkdir(parents= True, exist_ok= True)

inventory = pd.read_csv(DATA_PATH / "inventory_daily.csv")
products = pd.read_csv(DATA_PATH / "products.csv")
warehouses = pd.read_csv(DATA_PATH / "warehouses.csv")

inventory["snapshot_date"] = pd.to_datetime(
    inventory["snapshot_date"]
)

keys = ["sku_id", "warehouse_id"]

inventory = inventory.sort_values(
    keys + ["snapshot_date"]
).reset_index(drop=True)

assert not inventory.duplicated(
    keys + ["snapshot_date"]
).any(), "Duplicate inventory records found"

df = inventory.merge(
    products,
    on="sku_id",
    how="left",
    validate="many_to_one"
)

df = df.merge(
    warehouses,
    on="warehouse_id",
    how="left",
    validate="many_to_one",
    suffixes=("", "_warehouse")
)

assert df["category"].notna().all()
assert df["capacity"].notna().all()

# Demand Lag Features
grouped = df.groupby(keys, sort= False)

for lag in [1, 7, 14, 30]:
    df[f"demand_lag_{lag}"] = (grouped["demand_qty"].shift(lag))

# Demand Rolling Features
for window in [7, 14, 30]:
    df[f"demand_rolling_mean_{window}"] = (df.groupby(keys)["demand_qty"].shift(1).rolling(window, min_periods= window).mean())

    if window == 7:
        df[f"demand_rolling_std_{window}"] = (df.groupby(keys)["demand_qty"].shift(1).rolling(window, min_periods= window).std())

# Inventory Features
df["inventory_position"] = df["on_hand_qty"] + df["on_order_qty"]

df["inventory_to_reorder_ratio"] = (
    df["inventory_position"]
    / df["reorder_point"].replace(0, pd.NA)
)

df["stockout_rolling_7"] = (df.groupby(keys)["stockout_flag"].transform(lambda s: s.shift(1).rolling(7,min_periods=7).sum()))

df["stockout_rolling_30"] = (df.groupby(keys)["stockout_flag"].transform(lambda s: s.shift(1).rolling(30,min_periods=30).sum()))

# Date features
df["day_of_week"] = df["snapshot_date"].dt.day_of_week

df["month"] = df["snapshot_date"].dt.month

df["day_of_month"] = df["snapshot_date"].dt.day

# Future demand Target

def future_rolling_sum(series, window):
    return (series.shift(-1).rolling(window, min_periods= window).sum().shift(-(window-1)))

def future_rolling_max(series, window):
    return (series.shift(-1).rolling(window, min_periods= window).max().shift(-(window-1)))

df["target_demand_next_7d"] = (df.groupby(keys)["demand_qty"].transform(lambda s: future_rolling_sum(s, 7)))

df["target_demand_next_28d"] = (df.groupby(keys)["demand_qty"].transform(lambda s: future_rolling_sum(s, 28)))

df["target_stockout_next_7d"] = (df.groupby(keys)["stockout_flag"].transform(lambda s: future_rolling_max(s, 7)))

# remove incomplete traing rows
required_columns = [
    "demand_lag_30",
    "demand_rolling_mean_30",
    "target_demand_next_7d",
    "target_demand_next_28d",
    "target_stockout_next_7d"
]

df = df.dropna(subset=required_columns).reset_index(drop=True)

OUTPUT_FILE = (OUTPUT_PATH / "demand_stockout_features.csv")

df.to_csv(OUTPUT_FILE, index=False)

print("\nFEATURE ENGINEERING COMPLETED!")

print("\nDataset shape:", df.shape)

print("\nDate range:")
print(df["snapshot_date"].min(), "to", df["snapshot_date"].max())

print("\nMissing values:")
print(df.isnull().sum()[df.isnull().sum() > 0])

print("\nGenerated targets:")
print(df[
    [
        "target_demand_next_7d",
        "target_demand_next_28d",
        "target_stockout_next_7d"
    ]].describe()
)

print("\nSaved to:", OUTPUT_FILE)



