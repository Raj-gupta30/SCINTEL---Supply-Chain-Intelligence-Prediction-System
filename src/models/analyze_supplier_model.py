from pathlib import Path

import joblib
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
)

ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = ROOT / "data" / "processed" / "supplier_risk_features.csv"

MODEL_PATH = ROOT / "models" / "artifacts" / "supplier_lateness_logistic_regression.joblib"

df = pd.read_csv(DATA_PATH)

df["order_date"] = pd.to_datetime(df["order_date"])
df["order_day_of_week"] = df["order_day_of_week"].astype(str)

model = joblib.load(MODEL_PATH)

# recreate test set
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

features = numeric_features + categorical_features

split_date = pd.Timestamp("2025-06-01")

test_mask = df["order_date"] >= split_date

X_test = df.loc[test_mask, features]
y_test = df.loc[test_mask, "target_actual_late"]

# predict probability
probabilities = model.predict_proba(X_test)[:, 1]

print("\nMODEL DISCRIMINATION")

print("Average predicted late probability for actual on-time:", round(probabilities[y_test == 0].mean(), 4))

print("Average predicted late probability for actual late:", round(probabilities[y_test == 1].mean(), 4))

print("ROC-AUC:", round(roc_auc_score(y_test, probabilities), 4))

print("Average precision:", round(average_precision_score(y_test, probabilities), 4))

# threshold analysis
thresholds = [0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60]

for threshold in thresholds:
    predictions = (probabilities >= threshold).astype(int)

    accuracy = accuracy_score(y_test, predictions)

    precision = precision_score(y_test, predictions, zero_division=0)

    recall = recall_score(y_test, predictions, zero_division=0)

    f1 = f1_score(y_test, predictions, zero_division=0)

    tn, fp, fn, tp = confusion_matrix(y_test, predictions, labels=[0, 1]).ravel()

    print(f"\nThreshold: {threshold}")

    print("Accuracy :", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall   :", round(recall, 4))
    print("F1       :", round(f1, 4))

    print("TN:", tn, "| FP:", fp, "| FN:", fn, "| TP:", tp)

# Feature coefficient analysis
preprocessor = model.named_steps["preprocessor"]
classifier = model.named_steps["classifier"]

feature_names = preprocessor.get_feature_names_out()

coefficients = pd.DataFrame({
    "feature": feature_names,
    "coefficient": classifier.coef_[0],
})

coefficients["absolute_coefficient"] = (
    coefficients["coefficient"].abs()
)

print("\nFeatures associated with higher late probability:")

print(
    coefficients.sort_values(
        "coefficient", ascending=False
    ).head(15).to_string(index=False)
)

print("\nFeatures associated with lower late probability:")

print(
    coefficients.sort_values(
        "coefficient", ascending=True
    ).head(15).to_string(index=False)
)

print("\nANALYSIS COMPLETED!")

