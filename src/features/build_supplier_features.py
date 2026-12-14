from pathlib import Path
import pandas as pd
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = PROJECT_ROOT / "data" / "synthetic"
OUTPUT_PATH = PROJECT_ROOT / "data" / "processed"

OUTPUT_PATH.mkdir(parents=True, exist_ok=True)

po = pd.read_csv(DATA_PATH / "purchase_orders.csv")
suppliers = pd.read_csv(DATA_PATH / "suppliers.csv")
products = pd.read_csv(DATA_PATH / "products.csv")
warehouses = pd.read_csv(DATA_PATH / "warehouses.csv")
product_suppliers = pd.read_csv(DATA_PATH / "product_suppliers.csv")
shipments = pd.read_csv(DATA_PATH / "shipments.csv")

# Date Preprocessing

po["order_date"] = pd.to_datetime(po["order_date"])
po["promised_date"] = pd.to_datetime(po["promised_date"])
po["actual_receipt_date"] = pd.to_datetime(po["actual_receipt_date"])

po = po.sort_values(["supplier_id", "order_date", "po_id"]).reset_index(drop = True)

# create actual delivery target

po["target_actual_late"] = (po["actual_receipt_date"] > po["promised_date"]).astype(int)

# Historical supplier performance

daily = (
    po.groupby(["supplier_id", "order_date"]).agg(
        daily_po_count = ("po_id", "count"),
        daily_late_count = ("target_actual_late", "sum"),
        daily_lead_time_sum = ("actual_lead_time_days", "sum"),
        daily_lead_time_count=("actual_lead_time_days", "count")
    ).reset_index().sort_values(["supplier_id", "order_date"])
)

supplier_groups = daily.groupby("supplier_id")

daily["historical_po_count"] = (
    supplier_groups["daily_po_count"].cumsum() - daily["daily_po_count"]
)

daily["historical_late_count"] = (
    supplier_groups["daily_late_count"].cumsum() - daily["daily_late_count"]
)

daily["historical_lead_time_sum"] = (
    supplier_groups["daily_lead_time_sum"].cumsum() - daily["daily_lead_time_sum"]
)

daily["historical_lead_time_count"] = (
    supplier_groups["daily_lead_time_count"].cumsum() - daily["daily_lead_time_count"]
)


daily["historical_late_rate"] = (
    daily["historical_late_count"] / daily["historical_po_count"].replace(0, np.nan)
)

daily["historical_avg_lead_time"] = (
    daily["historical_lead_time_sum"] / daily["historical_lead_time_count"].replace(0, np.nan)
)

daily["has_supplier_history"] = (daily["historical_po_count"] > 0).astype(int)

# merge historical features
history_columns = [
    "supplier_id",
    "order_date",
    "historical_po_count",
    "historical_late_count",
    "historical_late_rate",
    "historical_avg_lead_time",
    "has_supplier_history"
]

df = po.merge(
    daily[history_columns],
    on= ["supplier_id", "order_date"],
    how= "left",
    validate="many_to_one"
)

# merge supplier information
df = df.merge(
    suppliers,
    on="supplier_id",
    how="left",
    validate="many_to_one"
)

# merge product information
df = df.merge(
    products,
    on="sku_id",
    how="left",
    validate="many_to_one"
)

# merge warehouse information
df = df.merge(
    warehouses,
    on="warehouse_id",
    how="left",
    validate="many_to_one",
    suffixes=("", "_warehouse")
)

# merge approved supplier product relationship
df = df.merge(
    product_suppliers,
    on=["sku_id", "supplier_id"],
    how="left",
    validate="many_to_one"
)

# order date features
df["order_day_of_week"] = df["order_date"].dt.day_of_week

df["order_month"] = df["order_date"].dt.month

# select model features
feature_columns = [
    "po_id", "sku_id", "supplier_id", "warehouse_id", "order_date",

    # Supplier characteristics
    "reliability_score", "base_lead_time_days", "lead_time_std_days", "defect_rate",

    # Historical performance
    "historical_po_count", "historical_late_count", "historical_late_rate", "historical_avg_lead_time", "has_supplier_history",

    # Order characteristics
    "ordered_qty", "min_order_qty",

    # Product characteristics
    "unit_cost", "category", "criticality",

    # Warehouse characteristics
    "capacity", "region",

    # Date characteristics
    "order_day_of_week", "order_month",

    # Prediction target
    "target_actual_late"
]

df = df[feature_columns].copy()

# data quality checks
assert df["po_id"].is_unique, "Duplicate PO records!"
assert df["target_actual_late"].notna().all()
assert df["target_actual_late"].isin([0, 1]).all()
assert df["reliability_score"].notna().all()
assert df["historical_po_count"].notna().all()

# validate target against shipment
shipment_check = shipments[["po_id", "is_late"]].copy()


comparison = df[["po_id", "target_actual_late"]].merge(
    shipment_check,
    on="po_id",
    how="left",
    validate="one_to_one"
)


comparison["is_late"] = comparison["is_late"].astype(int)

mismatches = (comparison["target_actual_late"] != comparison["is_late"]).sum()

print("PO-shipment lateness mismatches:", mismatches)

assert mismatches == 0, "Delivery targets do not match shipments!"


OUTPUT_FILE = (OUTPUT_PATH / "supplier_risk_features.csv")
df.to_csv(OUTPUT_FILE, index=False)


print("\nSUPPLIER FEATURE ENGINEERING COMPLETED!")

print("\nDataset shape:", df.shape)

print("\nMissing values:")
print(df.isnull().sum()[df.isnull().sum() > 0])

print("\nTarget distribution:")
print(df["target_actual_late"].value_counts(normalize=True))

print("\nSupplier history availability:")
print(df["has_supplier_history"].value_counts())

print("\nSaved to:", OUTPUT_FILE)






