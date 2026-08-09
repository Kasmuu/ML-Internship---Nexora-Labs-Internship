"""
Capstone: Deployed Model
Train + evaluate a breast cancer diagnosis classifier (malignant vs benign)
using the Wisconsin Diagnostic Breast Cancer dataset (built into scikit-learn).

Outputs:
  - model.joblib          (trained pipeline: scaler + classifier)
  - metrics.json          (evaluation metrics on held-out test set)
  - feature_schema.json   (feature names/order expected by the API)
"""
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report
)

RANDOM_STATE = 42

# ---------------------------------------------------------------------------
# 1. Load data
# ---------------------------------------------------------------------------
data = load_breast_cancer()
X = pd.DataFrame(data.data, columns=data.feature_names)
y = pd.Series(data.target, name="target")  # 0 = malignant, 1 = benign

feature_names = list(X.columns)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
)

# ---------------------------------------------------------------------------
# 2. Try a couple of candidate models with cross-validation, pick the best
# ---------------------------------------------------------------------------
candidates = {
    "logistic_regression": Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=5000, random_state=RANDOM_STATE)),
    ]),
    "random_forest": Pipeline([
        ("scaler", StandardScaler()),  # harmless for RF, keeps pipeline uniform
        ("clf", RandomForestClassifier(
            n_estimators=300, max_depth=None, random_state=RANDOM_STATE
        )),
    ]),
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
cv_results = {}
for name, pipe in candidates.items():
    scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc")
    cv_results[name] = {"mean_auc": float(scores.mean()), "std_auc": float(scores.std())}
    print(f"{name}: CV ROC-AUC = {scores.mean():.4f} +/- {scores.std():.4f}")

best_name = max(cv_results, key=lambda k: cv_results[k]["mean_auc"])
best_pipe = candidates[best_name]
print(f"\nSelected model: {best_name}")

# ---------------------------------------------------------------------------
# 3. Fit best model on full training set, evaluate on held-out test set
# ---------------------------------------------------------------------------
best_pipe.fit(X_train, y_train)

y_pred = best_pipe.predict(X_test)
y_proba = best_pipe.predict_proba(X_test)[:, 1]

metrics = {
    "selected_model": best_name,
    "cv_results": cv_results,
    "test_set_size": int(len(X_test)),
    "test_accuracy": float(accuracy_score(y_test, y_pred)),
    "test_precision": float(precision_score(y_test, y_pred)),
    "test_recall": float(recall_score(y_test, y_pred)),
    "test_f1": float(f1_score(y_test, y_pred)),
    "test_roc_auc": float(roc_auc_score(y_test, y_proba)),
    "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
    "classification_report": classification_report(
        y_test, y_pred, target_names=["malignant", "benign"], output_dict=True
    ),
}

print("\n=== Test set metrics ===")
print(json.dumps({k: v for k, v in metrics.items() if k in
                   ["test_accuracy", "test_precision", "test_recall", "test_f1", "test_roc_auc"]},
                  indent=2))
print("Confusion matrix [[TN? see labels], ...]:", metrics["confusion_matrix"])

# ---------------------------------------------------------------------------
# 4. Refit on ALL data (train+test) for the deployed artifact, save everything
# ---------------------------------------------------------------------------
final_pipe = candidates[best_name]
final_pipe.fit(X, y)

joblib.dump(final_pipe, "model.joblib")

with open("metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)

with open("feature_schema.json", "w") as f:
    json.dump({
        "feature_order": feature_names,
        "target_names": {"0": "malignant", "1": "benign"},
    }, f, indent=2)

print("\nSaved model.joblib, metrics.json, feature_schema.json")
