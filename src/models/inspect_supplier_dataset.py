from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = ROOT / "data" / "processed" / "supplier_risk_features.csv"

df = pd.read_csv(DATA_PATH)

df["order_date"] = pd.to_datetime(df["order_date"])

print("Shape:", df.shape)
print("\nColumns:")
print(df.columns.tolist())

print("\nDate range:")
print("Start:", df["order_date"].min())
print("End:", df["order_date"].max())

print("\nOrders per month:")
print(
    df.groupby(df["order_date"].dt.to_period("M"))
      .size()
)

print("\nTarget distribution:")
print(df["target_actual_late"].value_counts())
print("\nTarget percentage:")
print(
    df["target_actual_late"]
      .value_counts(normalize=True)
      .mul(100)
      .round(2)
)

print("\nMissing values:")
print(df.isnull().sum()[df.isnull().sum() > 0])

print("\nNumeric columns:")
print(df.select_dtypes(include="number").columns.tolist())

print("\nCategorical columns:")
print(df.select_dtypes(include="object").columns.tolist())