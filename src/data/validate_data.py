from pathlib import Path
import pandas as pd

DATA_PATH = Path("data/synthetic")

tables = {
    name: pd.read_csv(DATA_PATH / f"{name}.csv")
    for name in [
        "suppliers",
        "products",
        "warehouses",
        "product_suppliers",
        "purchase_orders",
        "shipments",
        "sales_daily",
        "inventory_daily"
    ]
}


suppliers = tables["suppliers"]
products = tables["products"]
warehouses = tables["warehouses"]
product_suppliers = tables["product_suppliers"]
purchase_orders = tables["purchase_orders"]
shipments = tables["shipments"]
inventory = tables["inventory_daily"]
sales_daily = tables["sales_daily"]

# Unique Key Validation

primary_keys = {
    "suppliers": ("supplier_id", suppliers),
    "products": ("sku_id", products),
    "warehouses": ("warehouse_id", warehouses),
    "purchase_orders": ("po_id", purchase_orders),
    "shipments": ("shipment_id", shipments)
}

for name , (key, df) in primary_keys.items():
    duplicates = df[key].duplicated().sum()
    print(f"{name} duplicate IDs : {duplicates}")
    assert duplicates == 0, f"Duplicate key in {name}"

print("\n")

assert not product_suppliers.duplicated(["sku_id", "supplier_id"]).any(), "Duplicate product-supplier mapping"

assert not inventory.duplicated(["sku_id", "warehouse_id", "snapshot_date"]).any(), "Duplicate inventory snapshot"

assert not sales_daily.duplicated(["sku_id", "warehouse_id", "snapshot_date"]).any(), "Duplicate sales snapshot"

print("\nPRIMARY KEY VALIDATION PASSED!")

# Foreign Key

def check_fk(child, child_col, parent, parent_col):
    invalid = ~child[child_col].isin(parent[parent_col])
    count = invalid.sum()

    print(f"{child_col} invalid reference : {count}")

    assert count == 0, f"Invalid FK: {child_col}"

# Purchase orders
check_fk(purchase_orders, "sku_id", products, "sku_id")
check_fk(purchase_orders, "supplier_id", suppliers, "supplier_id")
check_fk(purchase_orders, "warehouse_id", warehouses, "warehouse_id")

# Shipments
check_fk(shipments, "po_id", purchase_orders, "po_id")
check_fk(shipments, "sku_id", products, "sku_id")
check_fk(shipments, "supplier_id", suppliers, "supplier_id")
check_fk(shipments, "warehouse_id", warehouses, "warehouse_id")

# Inventory
check_fk(inventory, "sku_id", products, "sku_id")
check_fk(inventory, "warehouse_id", warehouses, "warehouse_id")

# Product-supplier mapping
check_fk(product_suppliers, "sku_id", products, "sku_id")
check_fk(product_suppliers, "supplier_id", suppliers, "supplier_id")

# # Sales
check_fk(sales_daily, "sku_id", products, "sku_id")
check_fk(sales_daily, "warehouse_id", warehouses, "warehouse_id")


print("\nFOREIGN KEY VALIDATION PASSED!")

# Date Validation

date_columns = {
    "purchase_orders": [
        "order_date",
        "promised_date",
        "actual_receipt_date"
    ],
    "shipments": [
        "dispatch_date",
        "delivery_date"
    ],
    "inventory_daily": [
        "snapshot_date"
    ],
    "sales_daily": [
        "snapshot_date"
    ]
}

for table_name, columns in date_columns.items():
    for column in columns:
        tables[table_name][column] = pd.to_datetime(
            tables[table_name][column], errors= "raise"
        )

# Purchase order date sequence
assert (
    purchase_orders["promised_date"]
    >= purchase_orders["order_date"]
).all(), "Promised date before order date"

assert (
    purchase_orders["actual_receipt_date"]
    >= purchase_orders["order_date"]
).all(), "Receipt date before order date"

# Shipment date sequence
assert (
    shipments["dispatch_date"]
    <= shipments["delivery_date"]
).all(), "Dispatch after delivery"

print("\nDATE VALIDATION PASSED!")

# Quantity Validation

assert (
    purchase_orders["ordered_qty"] > 0
).all(), "Invalid ordered quantity"

assert (
    purchase_orders["received_qty"] >= 0
).all(), "Negative received quantity"

assert (
    purchase_orders["received_qty"]
    <= purchase_orders["ordered_qty"]
).all(), "Received quantity exceeds ordered quantity"

assert (
    inventory["opening_qty"] >= 0
).all(), "Negative opening inventory"

assert (
    inventory["inbound_qty"] >= 0
).all(), "Negative inbound inventory"

assert (
    inventory["fulfilled_qty"] >= 0
).all(), "Negative fulfilled quantity"

assert (
    inventory["lost_sales_qty"] >= 0
).all(), "Negative lost sales"

assert (
    inventory["on_hand_qty"] >= 0
).all(), "Negative closing inventory"

assert (
    inventory["on_order_qty"] >= 0
).all(), "Negative outstanding order quantity"

assert (
    inventory["reorder_point"] >= 0
).all(), "Negative reorder point"

print("\nQUANTITY VALIDATION PASSED!")

# Risk Flag Validation
assert purchase_orders["supplier_late_flag"].isin(
    [0, 1]
).all(), "Invalid supplier late flag"

assert shipments["is_late"].isin(
    [0, 1]
).all(), "Invalid shipment late flag"

assert inventory["stockout_flag"].isin(
    [0, 1]
).all(), "Invalid stockout flag"


# Supplier late flag is a reliability-based disruption indicator.
# Actual delivery lateness is independently calculated from dates.

expected_shipment_late = (
    shipments["delivery_date"]
    > shipments.merge(
        purchase_orders[["po_id", "promised_date"]],
        on="po_id",
        how="left"
    )["promised_date"]
).astype(int)

assert (
    shipments["is_late"].reset_index(drop=True)
    == expected_shipment_late.reset_index(drop=True)
).all(), "Shipment lateness flag mismatch"

print("\nRISK FLAG VALIDATION PASSED!")

print("\nMISSING VALUE AUDIT")

for name, df in tables.items():
    missing = df.isnull().sum().sum()
    print(f"{name}: {missing} missing values")

# 8. PRODUCT-SUPPLIER RELATIONSHIP
# -----------------------------------

po_mapping = purchase_orders[
    ["sku_id", "supplier_id"]
].drop_duplicates()

approved_mapping = product_suppliers[
    ["sku_id", "supplier_id"]
].drop_duplicates()

check = po_mapping.merge(
    approved_mapping,
    on=["sku_id", "supplier_id"],
    how="left",
    indicator=True
)

invalid_pairs = (
    check["_merge"] == "left_only"
).sum()

print("\nUnapproved product-supplier pairs:", invalid_pairs)

assert invalid_pairs == 0, "Unapproved supplier-product combination"


# -----------------------------------
# 9. PURCHASE ORDER - SHIPMENT CONSISTENCY
# -----------------------------------

assert len(purchase_orders) > 0, \
    "No replenishment purchase orders generated"

assert len(shipments) == len(purchase_orders), \
    "Shipment and PO counts do not match"

assert purchase_orders["po_id"].is_unique, \
    "Duplicate purchase order IDs"

assert shipments["shipment_id"].is_unique, \
    "Duplicate shipment IDs"

assert shipments["po_id"].is_unique, \
    "Multiple shipments found for a single PO"



po_shipment_check = shipments.merge(
    purchase_orders[
        [
            "po_id",
            "sku_id",
            "supplier_id",
            "warehouse_id",
            "order_date",              # Added
            "promised_date",
            "actual_receipt_date"
        ]
    ],
    on="po_id",
    how="left",
    suffixes=("_shipment", "_po"),
    validate="one_to_one"
)

assert (
    po_shipment_check["sku_id_shipment"]
    == po_shipment_check["sku_id_po"]
).all(), "Shipment SKU does not match PO"

assert (
    po_shipment_check["supplier_id_shipment"]
    == po_shipment_check["supplier_id_po"]
).all(), "Shipment supplier does not match PO"

assert (
    po_shipment_check["warehouse_id_shipment"]
    == po_shipment_check["warehouse_id_po"]
).all(), "Shipment warehouse does not match PO"

assert (
    po_shipment_check["delivery_date"]
    == po_shipment_check["actual_receipt_date"]
).all(), "Shipment delivery date does not match PO receipt date"

assert (
    po_shipment_check["dispatch_date"]
    >= po_shipment_check["order_date"]
).all(), "Shipment dispatched before PO order date"

print("\nPURCHASE ORDER - SHIPMENT VALIDATION PASSED!")

# -----------------------------------
# 10. INVENTORY FLOW VALIDATION
# -----------------------------------

# Inventory balance equation
expected_closing = (
    inventory["opening_qty"]
    + inventory["inbound_qty"]
    - inventory["fulfilled_qty"]
)

assert (
    inventory["on_hand_qty"] == expected_closing
).all(), "Inventory flow mismatch"


# Demand fulfillment equation
expected_demand = (
    inventory["fulfilled_qty"]
    + inventory["lost_sales_qty"]
)

assert (
    inventory["demand_qty"] == expected_demand
).all(), "Demand fulfillment mismatch"


# Stockout must mean unmet demand
expected_stockout = (
    inventory["lost_sales_qty"] > 0
).astype(int)

assert (
    inventory["stockout_flag"] == expected_stockout
).all(), "Stockout flag mismatch"


# Inventory opening balance continuity
inventory_sorted = inventory.sort_values(
    ["sku_id", "warehouse_id", "snapshot_date"]
).copy()

previous_closing = (
    inventory_sorted
    .groupby(["sku_id", "warehouse_id"])["on_hand_qty"]
    .shift(1)
)

has_previous = previous_closing.notna()

assert (
    inventory_sorted.loc[has_previous, "opening_qty"].reset_index(drop=True)
    == previous_closing.loc[has_previous].reset_index(drop=True)
).all(), "Opening inventory does not match previous day's closing inventory"


# -----------------------------------
# 11. INBOUND RECEIPT RECONCILIATION
# -----------------------------------

expected_receipts = (
    purchase_orders.groupby(
        ["sku_id", "warehouse_id", "actual_receipt_date"],
        as_index=False
    )["received_qty"]
    .sum()
    .rename(columns={
        "actual_receipt_date": "snapshot_date",
        "received_qty": "expected_inbound_qty"
    })
)

receipt_check = inventory[
    ["sku_id", "warehouse_id", "snapshot_date", "inbound_qty"]
].merge(
    expected_receipts,
    on=["sku_id", "warehouse_id", "snapshot_date"],
    how="left"
)

receipt_check["expected_inbound_qty"] = (
    receipt_check["expected_inbound_qty"].fillna(0)
)

assert (
    receipt_check["inbound_qty"]
    == receipt_check["expected_inbound_qty"]
).all(), "Inbound quantity does not match PO receipts within simulation period"


# -----------------------------------
# 12. SALES AND INVENTORY CONSISTENCY
# -----------------------------------

sales_check = sales_daily.merge(
    inventory[
        [
            "sku_id",
            "warehouse_id",
            "snapshot_date",
            "demand_qty",
            "fulfilled_qty",
            "lost_sales_qty"
        ]
    ],
    on=["sku_id", "warehouse_id", "snapshot_date"],
    how="outer",
    suffixes=("_sales", "_inventory"),
    indicator=True,
    validate="one_to_one"
)

assert (
    sales_check["_merge"] == "both"
).all(), "Sales and inventory records do not match"

for column in [
    "demand_qty",
    "fulfilled_qty",
    "lost_sales_qty"
]:

    assert (
        sales_check[f"{column}_sales"]
        == sales_check[f"{column}_inventory"]
    ).all(), f"Sales and inventory mismatch: {column}"


print("\nINVENTORY FLOW VALIDATION PASSED!")


# -----------------------------------
# 13. FINAL DATASET SUMMARY
# -----------------------------------

total_demand = inventory["demand_qty"].sum()
total_fulfilled = inventory["fulfilled_qty"].sum()
total_lost_sales = inventory["lost_sales_qty"].sum()

print("\nSUPPLIER LATE DISTRIBUTION")

print(
    purchase_orders["supplier_late_flag"]
    .value_counts(normalize=True)
    .round(3)
)

print("\nACTUAL SHIPMENT LATE DISTRIBUTION")

print(
    shipments["is_late"]
    .value_counts(normalize=True)
    .round(3)
)

print("\nSTOCKOUT DISTRIBUTION")

print(
    inventory["stockout_flag"]
    .value_counts(normalize=True)
    .round(3)
)

print("\nV4 REPLENISHMENT SUMMARY")

print("Generated purchase orders:", len(purchase_orders))
print("Generated shipments:", len(shipments))

print("Total demand:", total_demand)
print("Total fulfilled:", total_fulfilled)
print("Total lost sales:", total_lost_sales)

print(
    "Fulfillment rate:",
    round(total_fulfilled / max(total_demand, 1) * 100, 2),
    "%"
)

print(
    "Lost sales rate:",
    round(total_lost_sales / max(total_demand, 1) * 100, 2),
    "%"
)

print(
    "Stockout event rate:",
    round(inventory["stockout_flag"].mean() * 100, 2),
    "%"
)

print(
    "Actual shipment late rate:",
    round(shipments["is_late"].mean() * 100, 2),
    "%"
)

print(
    "Average outstanding inventory orders:",
    round(inventory["on_order_qty"].mean(), 2)
)


# -----------------------------------
# 14. FINAL VALIDATION
# -----------------------------------

print("\nV4 REPLENISHMENT VALIDATION PASSED!")

print("\nALL DATA VALIDATION CHECKS PASSED!")