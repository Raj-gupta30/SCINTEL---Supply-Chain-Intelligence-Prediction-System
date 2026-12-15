
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = ROOT / "data" / "processed" / "supplier_risk_features.csv"


MODEL_DIR = ROOT / "models" / "artifacts"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = MODEL_DIR / "supplier_lateness_logistic_regression.joblib"


# Load Data
import pandas as pd

df = pd.read_csv(DATA_PATH)

df["order_date"] = pd.to_datetime(df["order_date"])

TARGET = "target_actual_late"

# Select features
numeric_features = [
    "reliability_score",
    "base_lead_time_days",
    "lead_time_std_days",
    "defect_rate",
    "historical_po_count",
    "historical_late_count",
    "historical_late_rate",
    "historical_avg_lead_time",
    "has_supplier_history",
    "ordered_qty",
    "min_order_qty",
    "unit_cost",
    "capacity",
]

categorical_features = [
    "category",
    "criticality",
    "region",
    "order_day_of_week",
]

df["order_day_of_week"] = df["order_day_of_week"].astype(str)


FEATURES = numeric_features + categorical_features

X = df[FEATURES]
y = df[TARGET]

# chronological train test split
split_date = pd.Timestamp("2025-06-01")

train_mask = df["order_date"] < split_date
test_mask = df["order_date"] >= split_date

X_train = X.loc[train_mask]
X_test = X.loc[test_mask]

y_train = y.loc[train_mask]
y_test = y.loc[test_mask]

print("Training period:",
      df.loc[train_mask, "order_date"].min(),
      "to",
      df.loc[train_mask, "order_date"].max())

print("Testing period:",
      df.loc[test_mask, "order_date"].min(),
      "to",
      df.loc[test_mask, "order_date"].max())


print("Training records:", len(X_train))
print("Testing records:", len(X_test))

assert len(X_train) > 0
assert len(X_test) > 0
assert df.loc[train_mask, "order_date"].max() < df.loc[test_mask, "order_date"].min()

# preprocessing pipeline
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer

numeric_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy= "median")),
        ("scaler", StandardScaler())
    ]
)

categorical_transformer = Pipeline(
    steps= [
        ("imputer", SimpleImputer(strategy= "most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown= "ignore"))
    ]
)

preprocessor = ColumnTransformer(
    transformers=[
        ("numeric", numeric_transformer, numeric_features),
        ("categorical", categorical_transformer, categorical_features)
    ]
)

# build logistic regression pipeline
from sklearn.linear_model import LogisticRegression

model = Pipeline(
    steps= [
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(max_iter= 2000, random_state= 42))
    ]
)

# Train model
model.fit(X_train, y_train)


y_pred = model.predict(X_test)
y_probability = model.predict_proba(X_test)[:, 1]


print("\nMODEL EVALUATION")

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)

print("Accuracy:",
      round(accuracy_score(y_test, y_pred), 4))

print("Precision:",
      round(precision_score(y_test, y_pred, zero_division=0), 4))

print("Recall:",
      round(recall_score(y_test, y_pred, zero_division=0), 4))

print("F1 Score:",
      round(f1_score(y_test, y_pred, zero_division=0), 4))

print("ROC-AUC:",
      round(roc_auc_score(y_test, y_probability), 4))

print("\nCLASSIFICATION REPORT")
print(
    classification_report(
        y_test,
        y_pred,
        target_names=["On-time", "Late"],
        zero_division=0,
    )
)


print("\nCONFUSION MATRIX")

print(confusion_matrix(y_test, y_pred, labels=[0, 1]))

# Baseline comparison
from sklearn.dummy import DummyClassifier

dummy = DummyClassifier(strategy="most_frequent")

dummy.fit(X_train, y_train)

dummy_pred = dummy.predict(X_test)

dummy_accuracy = accuracy_score(y_test, dummy_pred)

print("\nDUMMY BASELINE")
print("Majority-class accuracy:", round(dummy_accuracy, 4))

print("Logistic Regression accuracy:",round(accuracy_score(y_test, y_pred), 4))


import joblib

joblib.dump(model, MODEL_PATH)

print("\nMODEL SAVED SUCCESSFULLY!")
print("Path:", MODEL_PATH)