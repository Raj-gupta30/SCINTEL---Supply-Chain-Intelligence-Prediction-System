from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = PROJECT_ROOT / "data" / "synthetic"
PROCESSED_PATH = PROJECT_ROOT / "data" / "processed"


PO_PATH = DATA_PATH / "purchase_orders.csv"
FEATURE_PATH = PROCESSED_PATH / "supplier_risk_features.csv"
SHIPMENT_PATH = DATA_PATH / "shipments.csv"


po = pd.read_csv(PO_PATH)
df = pd.read_csv(FEATURE_PATH)
shipments = pd.read_csv(SHIPMENT_PATH)

po["order_date"] = pd.to_datetime(po["order_date"])
po["actual_receipt_date"] = pd.to_datetime(po["actual_receipt_date"])
po["promised_date"] = pd.to_datetime(po["promised_date"])

df["order_date"] = pd.to_datetime(df["order_date"])

# Primary key validation
duplicate_po = df["po_id"].duplicated().sum()

print("Duplicate purchase orders:", duplicate_po)

assert duplicate_po == 0

# Target validation
comparison = df[["po_id", "target_actual_late"]].merge(
    po[["po_id", "actual_receipt_date", "promised_date"]],
    on="po_id",
    how="left",
    validate="one_to_one"
)

expected_target = (
    comparison["actual_receipt_date"]
    > comparison["promised_date"]
).astype(int)

target_correct = np.array_equal(
    comparison["target_actual_late"].to_numpy(),
    expected_target.to_numpy()
)


print("Actual lateness target correct:", target_correct)

assert target_correct

# Rebuild historical supplier features
daily = (
    po.groupby(["supplier_id", "order_date"])
    .agg(
        daily_po_count=("po_id", "count"),
        daily_late_count=("actual_receipt_date", lambda s: (s > po.loc[s.index, "promised_date"]).sum()),
        daily_lead_time_sum=("actual_lead_time_days", "sum"),
        daily_lead_time_count=("actual_lead_time_days", "count")
    ).reset_index().sort_values(["supplier_id", "order_date"])
)

groups = daily.groupby("supplier_id", sort=False)

daily["expected_history_count"] = (
    groups["daily_po_count"].cumsum() - daily["daily_po_count"]
)

daily["expected_history_late"] = (
    groups["daily_late_count"].cumsum() - daily["daily_late_count"]
)

daily["expected_history_lead_sum"] = (
    groups["daily_lead_time_sum"].cumsum() - daily["daily_lead_time_sum"]
)

daily["expected_history_lead_count"] = (
    groups["daily_lead_time_count"].cumsum() - daily["daily_lead_time_count"]
)

daily["expected_historical_late_rate"] = (
    daily["expected_history_late"] / daily["expected_history_count"].replace(0, np.nan)
)

daily["expected_historical_avg_lead_time"] = (
    daily["expected_history_lead_sum"] / daily["expected_history_lead_count"].replace(0, np.nan)
)

daily["expected_has_history"] = (daily["expected_history_count"] > 0).astype(int)

# match expected history with features
expected_columns = [
    "supplier_id",
    "order_date",
    "expected_history_count",
    "expected_history_late",
    "expected_historical_late_rate",
    "expected_historical_avg_lead_time",
    "expected_has_history"
]


check = df.merge(
    daily[expected_columns],
    on=["supplier_id", "order_date"],
    how="left",
    validate="many_to_one"
)

# validate historical counts
count_check = np.array_equal(
    check["historical_po_count"].to_numpy(),
    check["expected_history_count"].to_numpy()
)

late_count_check = np.array_equal(
    check["historical_late_count"].to_numpy(),
    check["expected_history_late"].to_numpy()
)

print("Historical PO count correct:", count_check)
print("Historical late count correct:", late_count_check)

assert count_check
assert late_count_check

# validate historical rates
late_rate_check = np.allclose(
    check["historical_late_rate"],
    check["expected_historical_late_rate"],
    equal_nan=True
)

avg_lead_check = np.allclose(
    check["historical_avg_lead_time"],
    check["expected_historical_avg_lead_time"],
    equal_nan=True
)

print("Historical late rate correct:", late_rate_check)
print("Historical average lead time correct:", avg_lead_check)

assert late_rate_check
assert avg_lead_check

# Validate history availability
history_check = np.array_equal(
    check["has_supplier_history"].to_numpy(),
    check["expected_has_history"].to_numpy()
)

print("Supplier history flag correct:", history_check)

assert history_check

# Same day order exclusion
same_day_consistent = (
    df.groupby(["supplier_id", "order_date"])[
        [
            "historical_po_count",
            "historical_late_count",
            "historical_late_rate",
            "historical_avg_lead_time"
        ]
    ]
    .nunique(dropna=False)
    .le(1)
    .all()
    .all()
)

print("Same-day orders excluded:", same_day_consistent)

assert same_day_consistent

# shipment validation
shipment_check = df[
    ["po_id", "target_actual_late"]
].merge(
    shipments[["po_id", "is_late"]],
    on="po_id",
    how="left",
    validate="one_to_one"
)

shipment_mismatches = (shipment_check["target_actual_late"] != shipment_check["is_late"]).sum()

print("PO-shipment mismatches:", shipment_mismatches)

assert shipment_mismatches == 0

# Missing value audit
print("\nMISSING VALUE AUDIT")

print(df.isnull().sum()[df.isnull().sum() > 0])

expected_missing = (df["historical_po_count"] == 0)

missing_rate = df["historical_late_rate"].isna()
missing_lead = df["historical_avg_lead_time"].isna()

missing_check = ((missing_rate == expected_missing).all()and (missing_lead == expected_missing).all())

print("Historical missing values correct:", missing_check)

assert missing_check

if all([
    duplicate_po == 0,
    target_correct,
    count_check,
    late_count_check,
    late_rate_check,
    avg_lead_check,
    history_check,
    same_day_consistent,
    shipment_mismatches == 0,
    missing_check
]):
    print("ALL SUPPLIER FEATURE VALIDATION CHECKS PASSED!")

else:
    print("SUPPLIER FEATURE VALIDATION FAILED!")
