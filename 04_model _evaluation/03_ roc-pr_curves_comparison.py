# -*- coding: utf-8 -*-
"""
Created on Fri Aug 14 11:35:43 2026

@author: surin
"""

# raw oof pr auc and roc auc curve 


import pickle
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, precision_recall_curve, roc_auc_score, average_precision_score


import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "01_EDA"))

from Preprocessing import y_train

with open("results python/calibrated_probabilities.pkl", "rb") as f:
    calibrated_results = pickle.load(f)

prevalence = y_train.mean()

# =============================================================================
# ROC CURVES (raw, uncalibrated out-of-fold probabilities)
# =============================================================================
fig, ax = plt.subplots(figsize=(7, 6))
ax.plot([0, 1], [0, 1], linestyle="--", color="grey", label="Chance")

for name, data in calibrated_results.items():
    y_proba = data["raw"]
    fpr, tpr, _ = roc_curve(y_train, y_proba)
    auc = roc_auc_score(y_train, y_proba)
    ax.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")

ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate")
ax.set_title("ROC Curves — Model Comparison (raw, out-of-fold probabilities)")
ax.legend(fontsize=9)
fig.tight_layout()
fig.savefig("results python/roc_curves_raw_model_comparison.png", dpi=300, bbox_inches="tight")
plt.close(fig)

# =============================================================================
# PR CURVES (raw, uncalibrated out-of-fold probabilities, with prevalence baseline)
# =============================================================================
fig, ax = plt.subplots(figsize=(7, 6))
ax.axhline(prevalence, linestyle="--", color="grey", label=f"Random baseline ({prevalence:.4f})")

for name, data in calibrated_results.items():
    y_proba = data["raw"]
    precision, recall, _ = precision_recall_curve(y_train, y_proba)
    ap = average_precision_score(y_train, y_proba)
    ax.plot(recall, precision, label=f"{name} (PR-AUC={ap:.3f})")

ax.set_xlabel("Recall")
ax.set_ylabel("Precision")
ax.set_title("Precision-Recall Curves — Model Comparison (raw, out-of-fold probabilities)")
ax.legend(fontsize=9)
fig.tight_layout()
fig.savefig("results python/pr_curves_raw_model_comparison.png", dpi=300, bbox_inches="tight")
plt.close(fig)

print("Saved: results python/roc_curves_raw_model_comparison.png")
print("Saved: results python/pr_curves_raw_model_comparison.png")