from pathlib import Path
import pandas as pd
import numpy as np

RANDOM_STATE = 42
rng = np.random.default_rng(RANDOM_STATE)

OUTPUT = Path("data/synthetic")
OUTPUT.mkdir(parents= True, exist_ok= True)

START_DATE = pd.Timestamp("2025-01-01")
END_DATE = pd.Timestamp("2025-06-30")


# Supplier -------

n_suppliers = 20

suppliers = pd.DataFrame({
    "supplier_id" : [f"SUP_{i:03d}" for i in range(n_suppliers)],
    "reliability_score" : rng.uniform(0.65, 0.99, n_suppliers).round(3),
    "base_lead_time_days" : rng.integers(2, 15, n_suppliers),
    "lead_time_std_days" : rng.uniform(1, 4, n_suppliers).round(2),
    "defect_rate" : rng.uniform(0.001, 0.08, n_suppliers).round(3),
    "region" : rng.choice(["North", "South", "East", "West"], n_suppliers)
})

# Products ---------

n_products = 200

products = pd.DataFrame({
    "sku_id" : [f"SKU_{i:04d}" for i in range(n_products)],
    "category" : rng.choice(["Electronics", "Fashion", "Home", "Beauty", "Grocery"], n_products),
    "unit_cost" : rng.uniform(50, 5000, n_products).round(2),
    "criticality" : rng.choice(["Low", "Medium", "High"], n_products, p= [0.3, 0.45, 0.25])
})

# Warehouses -----------

warehouses = pd.DataFrame({
    "warehouse_id": [f"WH_{i:02d}" for i in range(1, 6)],
    "region": ["North", "South", "East", "West", "Central"],
    "capacity": [50000, 40000, 35000, 45000, 30000]
})

# Product Suppliers ---------
mapping_records = []

for sku in products["sku_id"]:
    selected = rng.choice(
        suppliers["supplier_id"],
        size = int(rng.integers(1, 4)),
        replace = False
    )

    for supplier_id in selected:
        mapping_records.append({
            "sku_id" : sku,
            "supplier_id" : supplier_id,
            "min_order_qty" : int(rng.choice([10, 20, 50, 100]))
        })

product_suppliers = pd.DataFrame(mapping_records)

print("Product-supplier relationships:",
      len(product_suppliers))

print("Products without suppliers:",
      products["sku_id"].isin(
          product_suppliers["sku_id"]
      ).eq(False).sum())


# INTELLIGENT REPLENISHMENT

dates = pd.date_range(START_DATE, END_DATE, freq="D")

# One record per SKU, warehouse and date
daily = pd.MultiIndex.from_product(
    [
        products["sku_id"],
        warehouses["warehouse_id"],
        dates
    ],
    names=["sku_id", "warehouse_id", "snapshot_date"]
).to_frame(index=False)

# GENERATE REALISTIC DEMAND

category_demand = {
    "Electronics": 1.5,
    "Fashion": 3.0,
    "Home": 2.5,
    "Beauty": 4.0,
    "Grocery": 8.0
}

sku_demand = products.set_index("sku_id")["category"].map(
    category_demand
)

# SKU-specific demand variation
sku_multiplier = pd.Series(
    rng.uniform(0.75, 1.25, len(products)),
    index=products["sku_id"]
)

daily["base_demand"] = (
    daily["sku_id"].map(sku_demand)
    * daily["sku_id"].map(sku_multiplier)
)

# Weekly seasonality
day_of_week = daily["snapshot_date"].dt.day_of_week

weekly_multiplier = np.where(
    day_of_week >= 5,
    1.25,
    1.0
)

daily["demand_qty"] = rng.poisson(
    lam=daily["base_demand"].to_numpy()
    * weekly_multiplier
)

# Supplier Candidate Preparation

supplier_candidates = product_suppliers.merge(
    suppliers,
    on="supplier_id",
    how="left"
)

supplier_candidates["selection_score"] = (
    0.55 * supplier_candidates["reliability_score"]
    - 0.025 * supplier_candidates["base_lead_time_days"]
    - 0.20 * supplier_candidates["defect_rate"]
)

supplier_candidates = supplier_candidates.sort_values(
    ["sku_id", "selection_score"],
    ascending= [True, False]
)

supplier_lookup = {
    sku: group.to_dict("records")
    for sku, group in supplier_candidates.groupby("sku_id")
}

# Inventory policy parameter
SERVICE_FACTOR = 1.65
REVIEW_PERIOD_DAYS = 1

inventory_records = []
po_records = []
shipment_records = []

po_counter = 0
shipment_counter = 0


# SIMULATE INVENTORY MOVEMENTS

for (sku_id, warehouse_id), group in daily.groupby(
    ["sku_id", "warehouse_id"],
    sort=False
):
    group = group.sort_values("snapshot_date")

    demand_mean = float(group["demand_qty"].mean())
    demand_std = float(group["demand_qty"].std(ddof=0))

    candidates = supplier_lookup[sku_id]

    preferred_supplier = candidates[0]

    mean_lead = float(
        preferred_supplier["base_lead_time_days"]
    )

    lead_std = float(
        preferred_supplier["lead_time_std_days"]
    )

    safety_stock = SERVICE_FACTOR * np.sqrt(
        mean_lead * demand_std ** 2
        + demand_mean ** 2 * lead_std ** 2
    )

    reorder_point = int(np.ceil(
        demand_mean * mean_lead + safety_stock
    ))


    order_up_to_level = int(np.ceil(
        demand_mean * (mean_lead + REVIEW_PERIOD_DAYS)
        + safety_stock
    ))

    # Initial inventory
    opening_stock = int(rng.integers(80, 181))

    # Scheduled arrivals:
    # date -> [(ordered_qty, received_qty)]
    arrival_schedule = {}

    # Outstanding purchase order quantity
    on_order_qty = 0

    for row in group.itertuples(index=False):

        current_date = row.snapshot_date
        opening_qty = opening_stock
        demand_qty = int(row.demand_qty)

        # Recieve arriving purchase order

        arrivals = arrival_schedule.pop(current_date, [])

        inbound_qty = sum(
            received_qty for ordered_qty, received_qty in arrivals
        )

        arrived_order_qty = sum(
            ordered_qty for ordered_qty, received_qty in arrivals
        )


        on_order_qty -= arrived_order_qty

        available_qty = opening_qty + inbound_qty

        fulfilled_qty = min(
            demand_qty,
            available_qty
        )

        lost_sales_qty = max(
            0,
            demand_qty - available_qty
        )

        closing_qty = (
            available_qty - fulfilled_qty
        )

        stockout_flag = int(lost_sales_qty > 0)

        inventory_records.append({
            "sku_id": sku_id,
            "warehouse_id": warehouse_id,
            "snapshot_date": row.snapshot_date,
            "opening_qty": opening_qty,
            "inbound_qty": inbound_qty,
            "demand_qty": demand_qty,
            "fulfilled_qty": fulfilled_qty,
            "lost_sales_qty": lost_sales_qty,
            "on_hand_qty": closing_qty,
            "on_order_qty" : on_order_qty,
            "reorder_point": reorder_point,
            "stockout_flag": stockout_flag
        })

        # Replenisment decision

        inventory_position = closing_qty + on_order_qty

        if inventory_position <= reorder_point:
            order_qty = max(0, order_up_to_level - inventory_position)

            # Supplier selection: best ranked eligible supplier
            selected_supplier = candidates[0]

            min_order_qty = int(selected_supplier["min_order_qty"])

            order_qty = max(order_qty, min_order_qty)

            if order_qty <= 0:
                opening_stock = closing_qty
                continue

            # Simulate supplier lead time

            base_lead = int(selected_supplier["base_lead_time_days"])


            lead_std_days = float(
                selected_supplier["lead_time_std_days"]
            )

            sampled_lead = int(round(
                rng.normal(base_lead, lead_std_days)
            ))

            sampled_lead = max(1, sampled_lead)

            reliability = float(
                selected_supplier["reliability_score"]
            )

            supplier_late_flag = int(
                rng.random() > reliability
            )

            delay_days = (
                int(rng.integers(1, 6))
                if supplier_late_flag
                else 0
            )

            actual_lead = sampled_lead + delay_days

            promised_date = (
                current_date
                + pd.Timedelta(days=base_lead)
            )

            actual_receipt_date = (
                current_date
                + pd.Timedelta(days=actual_lead)
            )

            # Simulate defective quantity

            defect_rate = float(selected_supplier["defect_rate"])

            received_qty = int(rng.binomial(order_qty, max(0.0, min(1.0, 1.0 - defect_rate))))

            # Generate Purchase Order

            po_id = f"PO_{po_counter:06d}"
            po_counter += 1

            supplier_id = selected_supplier["supplier_id"]

            po_records.append({
                "po_id": po_id,
                "sku_id": sku_id,
                "supplier_id": supplier_id,
                "warehouse_id": warehouse_id,
                "order_date": current_date,
                "promised_date": promised_date,
                "actual_receipt_date": actual_receipt_date,
                "ordered_qty": order_qty,
                "received_qty": received_qty,
                "supplier_late_flag": supplier_late_flag,
                "actual_lead_time_days": actual_lead
            })

            # Generate Shipment records

            shipment_id = f"SHIP_{shipment_counter:06d}"
            shipment_counter += 1

            dispatch_date = (
                current_date + pd.Timedelta(days=1)
            )

            shipment_records.append({
                "shipment_id": shipment_id,
                "po_id": po_id,
                "sku_id": sku_id,
                "supplier_id": supplier_id,
                "warehouse_id": warehouse_id,
                "dispatch_date": dispatch_date,
                "delivery_date": actual_receipt_date,
                "is_late": int(
                    actual_receipt_date > promised_date
                )
            })

            # Schedule Future receipt

            arrival_schedule.setdefault(
                actual_receipt_date, []
            ).append((order_qty, received_qty))

            on_order_qty += order_qty

        opening_stock = closing_qty

# Final Dataframes      

inventory = pd.DataFrame(inventory_records)

sales_daily = inventory[[
    "sku_id",
    "warehouse_id",
    "snapshot_date",
    "demand_qty",
    "fulfilled_qty",
    "lost_sales_qty"
]].copy()


purchase_orders = pd.DataFrame(po_records)

shipments = pd.DataFrame(shipment_records)



total_demand = int(sales_daily["demand_qty"].sum())
total_fulfilled = int(sales_daily["fulfilled_qty"].sum())
total_lost = int(sales_daily["lost_sales_qty"].sum())

print("\nV4 INTELLIGENT REPLENISHMENT COMPLETED")


print("Generated purchase orders:", len(purchase_orders))
print("Generated shipments:", len(shipments))

print("Total demand:", total_demand)
print("Total fulfilled:", total_fulfilled)
print("Total lost sales:", total_lost)

print(
    "Fulfillment rate:",
    round(total_fulfilled / max(total_demand, 1) * 100, 2),
    "%"
)

print(
    "Stockout event rate:",
    round(inventory["stockout_flag"].mean() * 100, 2),
    "%"
)

print(
    "Supplier late rate:",
    round(purchase_orders["supplier_late_flag"].mean() * 100, 2),
    "%"
)

tables = {
    "suppliers": suppliers,
    "products": products,
    "warehouses": warehouses,
    "product_suppliers": product_suppliers,
    "purchase_orders": purchase_orders,
    "shipments": shipments,
    "sales_daily": sales_daily,
    "inventory_daily": inventory
}

for name, df in tables.items():
    df.to_csv(OUTPUT / f"{name}.csv", index=False)
    print(f"{name}: {df.shape}")

print("\nSynthetic data generation completed!")