# -*- coding: utf-8 -*-
"""
Created on Mon Aug 17 22:57:58 2026

@author: surin
"""

"""
final_rf_external_test.py — final external test evaluation using
isotonic-calibrated probabilities and the cost-sensitive Bayes-optimal
threshold, with a dissertation-quality two-panel reliability figure.
"""

import pickle
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    ConfusionMatrixDisplay, average_precision_score, balanced_accuracy_score,
    brier_score_loss, confusion_matrix, f1_score, precision_score,
    recall_score, roc_auc_score,
)
from sklearn.model_selection import cross_val_predict
from sklearn.pipeline import Pipeline

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "01_EDA"))
from Preprocessing import X_train, y_train, X_test, y_test, preprocessor_tree, cv

# Cost ratio consistent with the threshold-optimization chapter.
C_FP, C_FN = 1.0, 5.0
T_STAR = C_FP / (C_FP + C_FN)  # 0.1667

model = Pipeline(steps=[
    ("preprocessor", preprocessor_tree),
    ("classifier", RandomForestClassifier(
        n_estimators=150, max_depth=30, min_samples_split=10,
        min_samples_leaf=3, max_features="sqrt", class_weight=None,
        n_jobs=-1, random_state=42,
    )),
])

# =============================================================================
# 1. FIT THE ISOTONIC CALIBRATOR ON TRAINING OUT-OF-FOLD PROBABILITIES
# =============================================================================
oof_proba = cross_val_predict(
    estimator=model, X=X_train, y=y_train, cv=cv, method="predict_proba", n_jobs=1,
)[:, 1]

isotonic_calibrator = IsotonicRegression(out_of_bounds="clip")
isotonic_calibrator.fit(oof_proba, y_train)

# =============================================================================
# 2. FIT THE FINAL MODEL ON THE FULL TRAINING SET, PREDICT ON TEST
# =============================================================================
model.fit(X_train, y_train)
test_proba_raw = model.predict_proba(X_test)[:, 1]
test_proba_calibrated = isotonic_calibrator.predict(test_proba_raw)

# =============================================================================
# 3. APPLY THE COST-SENSITIVE THRESHOLD TO CALIBRATED PROBABILITIES
# =============================================================================
test_predictions = (test_proba_calibrated >= T_STAR).astype(int)

results = pd.DataFrame([{
    "threshold": T_STAR,
    "test_observations": len(y_test),
    "test_positive_prevalence": y_test.mean(),
    "pr_auc": average_precision_score(y_test, test_proba_calibrated),
    "roc_auc": roc_auc_score(y_test, test_proba_calibrated),
    "brier_score": brier_score_loss(y_test, test_proba_calibrated),
    "precision": precision_score(y_test, test_predictions, zero_division=0),
    "recall": recall_score(y_test, test_predictions, zero_division=0),
    "f1": f1_score(y_test, test_predictions, zero_division=0),
    "balanced_accuracy": balanced_accuracy_score(y_test, test_predictions),
    "alerts": int(test_predictions.sum()),
    "alert_rate": test_predictions.mean(),
}])
print("\nFinal external test results (calibrated, cost-sensitive threshold)")
print(results.round(4).to_string(index=False))
results.to_csv("results python/rf_final_external_test_results.csv", index=False)

matrix = confusion_matrix(y_test, test_predictions)
ConfusionMatrixDisplay(matrix, display_labels=["No backorder", "Backorder"]).plot(
    cmap="Blues", values_format=","
)
plt.title(f"Final External Test Confusion Matrix (threshold = {T_STAR:.4f})")
plt.tight_layout()
plt.savefig("results python/rf_final_external_test_confusion_matrix.png", dpi=300)
plt.close()

with open("results python/final_isotonic_calibrator.pkl", "wb") as f:
    pickle.dump(isotonic_calibrator, f)

# =============================================================================
# 4. TWO-PANEL RELIABILITY FIGURE: ZOOMED CALIBRATION CURVE + PREDICTED
#    PROBABILITY DISTRIBUTION
# =============================================================================
# The zoom range is chosen from the data itself (99.5th percentile of
# predicted probabilities, rounded up), not picked arbitrarily, and is
# stated explicitly in the figure and dissertation caption for transparency.
prob_true, prob_pred = calibration_curve(
    y_test, test_proba_calibrated, n_bins=10, strategy="quantile"
)

zoom_limit = np.ceil(np.percentile(test_proba_calibrated, 99.5) * 100) / 100
zoom_limit = max(zoom_limit, prob_pred.max() * 1.15)  # ensure all curve points are visible
print(f"\nData-driven zoom range for reliability diagram: 0 to {zoom_limit:.3f}")

fig, axes = plt.subplots(1, 2, figsize=(13, 6))

# --- Left panel: zoomed reliability (calibration) curve ---
ax = axes[0]
ax.plot([0, zoom_limit], [0, zoom_limit], linestyle="--", color="grey", label="Perfect calibration")
ax.plot(prob_pred, prob_true, marker="o", linewidth=2, markersize=7,
        color="#2E86AB", label="RF (isotonic-calibrated)")
ax.set_xlim(0, zoom_limit)
ax.set_ylim(0, zoom_limit)
ax.set_xlabel("Mean predicted probability")
ax.set_ylabel("Fraction of positives")
ax.set_title(f"Calibration Curve (zoomed to 0\u2013{zoom_limit:.2f})")
ax.grid(alpha=0.2)
ax.legend(fontsize=9)

# --- Right panel: distribution of predicted probabilities ---
ax2 = axes[1]
ax2.hist(test_proba_calibrated, bins=50, color="#4C78A8", edgecolor="white")
ax2.axvline(T_STAR, color="red", linestyle=":", linewidth=1.5, label=f"Chosen threshold (t*={T_STAR:.4f})")
ax2.set_xlabel("Predicted probability (calibrated)")
ax2.set_ylabel("Count")
ax2.set_title("Distribution of Predicted Probabilities\n(External Test Set)")
ax2.set_yscale("log")  # severe imbalance means a linear scale would hide the tail
ax2.legend(fontsize=9)

fig.suptitle("External Test Set Calibration — Tuned Random Forest", fontsize=13)
fig.tight_layout()
fig.savefig("results python/test_set_reliability_diagram_final.png", dpi=300, bbox_inches="tight")
plt.close(fig)

brier_test = brier_score_loss(y_test, test_proba_calibrated)
print(f"Test-set Brier score (calibrated): {brier_test:.5f}")
print("\nSaved: results python/rf_final_external_test_results.csv")
print("Saved: results python/rf_final_external_test_confusion_matrix.png")
print("Saved: results python/test_set_reliability_diagram_final.png")