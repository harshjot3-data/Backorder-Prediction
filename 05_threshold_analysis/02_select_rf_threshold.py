# -*- coding: utf-8 -*-
"""
Created on Fri Jul 24 13:35:50 2026

@author: surin
"""

"""Select a decision threshold for the tuned unweighted Random Forest.

This script generates out-of-fold probabilities from Training_BOP.csv only.
It selects the threshold that maximises F1 and saves a PR curve for the
dissertation. Testing_BOP.csv remains untouched.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
)
from sklearn.model_selection import cross_val_predict
from sklearn.pipeline import Pipeline


import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "01_EDA"))
from Preprocessing import X_train, cv, preprocessor_tree, y_train


# =============================================================================
# 1. REBUILD THE TUNED MODEL USING THE BEST PARAMETERS FOUND
# =============================================================================
# These are the settings selected by tune_unweighted_random_forest.py.
model = Pipeline(steps=[
    ("preprocessor", preprocessor_tree),
    ("classifier", RandomForestClassifier(
        n_estimators=150,
        max_depth=30,
        min_samples_split=10,
        min_samples_leaf=3,
        max_features="sqrt",
        class_weight=None,
        n_jobs=-1,
        random_state=42,
    )),
])


# =============================================================================
# 2. CREATE OUT-OF-FOLD PROBABILITIES FROM TRAINING DATA ONLY
# =============================================================================
# Each record is scored by a model that did not train on that record. These
# probabilities provide an honest basis for choosing a threshold without using
# Testing_BOP.csv.
probabilities = cross_val_predict(
    estimator=model,
    X=X_train,
    y=y_train,
    cv=cv,
    method="predict_proba",
    n_jobs=1,
)[:, 1]

print(f"Out-of-fold PR-AUC: {average_precision_score(y_train, probabilities):.4f}")


# =============================================================================
# 3. SELECT THE THRESHOLD THAT MAXIMISES F1
# =============================================================================
# precision_recall_curve returns one more precision/recall value than threshold,
# so exclude its final value before calculating F1 by threshold.
precision, recall, thresholds = precision_recall_curve(y_train, probabilities)
f1_values = 2 * precision[:-1] * recall[:-1] / (precision[:-1] + recall[:-1] + 1e-12)
best_index = np.argmax(f1_values)
best_threshold = thresholds[best_index]


# =============================================================================
# 4. REPORT THE SELECTED THRESHOLD AND PRACTICAL ALTERNATIVES
# =============================================================================
def evaluate_threshold(threshold: float) -> dict:
    """Calculate threshold-dependent metrics from out-of-fold probabilities."""
    predictions = (probabilities >= threshold).astype(int)
    return {
        "threshold": threshold,
        "alerts": int(predictions.sum()),
        "alert_rate": predictions.mean(),
        "precision": precision_score(y_train, predictions, zero_division=0),
        "recall": recall_score(y_train, predictions, zero_division=0),
        "f1": f1_score(y_train, predictions, zero_division=0),
        "balanced_accuracy": balanced_accuracy_score(y_train, predictions),
    }

# Include 0.50 for comparison and common lower operating thresholds alongside
# the F1-optimal one. Select the final deployment threshold from this table.
thresholds_to_compare = sorted(set([0.01, 0.02, 0.05, 0.10, 0.20, 0.50, best_threshold]))
threshold_table = pd.DataFrame([evaluate_threshold(value) for value in thresholds_to_compare])

print(f"\nF1-optimal threshold: {best_threshold:.4f}")
print("\nThreshold comparison (out-of-fold training predictions):")
print(threshold_table.round(4).to_string(index=False))
threshold_table.to_csv("rf_threshold_comparison.csv", index=False)


# =============================================================================
# 5. SAVE A PRECISION-RECALL CURVE FOR THE DISSERTATION
# =============================================================================
plt.figure(figsize=(7, 5))
plt.plot(recall, precision, color="#2E86AB", label="Tuned Random Forest")
plt.scatter(
    recall[best_index], precision[best_index], color="#E63946", zorder=3,
    label=f"F1-optimal threshold = {best_threshold:.3f}",
)
plt.axhline(y=y_train.mean(), color="gray", linestyle="--", label="Positive-class prevalence")
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision-Recall Curve: Tuned Random Forest")
plt.legend()
plt.tight_layout()
plt.savefig("rf_precision_recall_curve.png", dpi=300, bbox_inches="tight")
plt.close()

# Do not evaluate X_test/y_test yet. After selecting one threshold from the
# printed table, fit this same model on all Training_BOP data and evaluate once
# on Testing_BOP using that fixed threshold.
