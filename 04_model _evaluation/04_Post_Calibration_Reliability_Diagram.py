# -*- coding: utf-8 -*-
"""
Created on Thu Aug  6 13:37:13 2026

@author: surin
"""

# =============================================================================
#  POST-CALIBRATION RELIABILITY DIAGRAM
# =============================================================================

"""
Reliability diagram comparing raw vs. isotonic-corrected out-of-fold
probabilities for the shortlisted models.
"""

import pickle
import matplotlib.pyplot as plt
from sklearn.calibration import calibration_curve
from Preprocessing import y_train

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "01_EDA"))
 
with open("results python/calibrated_probabilities.pkl", "rb") as f:
    calibrated_results = pickle.load(f)
 
fig, axes = plt.subplots(1, 2, figsize=(14, 7), sharey=True)
 
# --- Left panel: raw (uncalibrated) probabilities ---
axes[0].plot([0, 1], [0, 1], linestyle="--", color="grey", label="Perfectly calibrated")
for name, data in calibrated_results.items():
    prob_true, prob_pred = calibration_curve(
        y_train, data["raw"], n_bins=15, strategy="quantile"
    )
    axes[0].plot(prob_pred, prob_true, marker="o", label=name)
axes[0].set_title("Before Calibration (raw probabilities)")
axes[0].set_xlabel("Mean predicted probability")
axes[0].set_ylabel("Fraction of positives")
axes[0].legend(fontsize=8)
 
# --- Right panel: isotonic-corrected probabilities ---
axes[1].plot([0, 1], [0, 1], linestyle="--", color="grey", label="Perfectly calibrated")
for name, data in calibrated_results.items():
    prob_true, prob_pred = calibration_curve(
        y_train, data["isotonic"], n_bins=15, strategy="quantile"
    )
    axes[1].plot(prob_pred, prob_true, marker="o", label=name)
axes[1].set_title("After Isotonic Calibration")
axes[1].set_xlabel("Mean predicted probability")
axes[1].legend(fontsize=8)
 
fig.suptitle("Reliability Diagrams: Before vs. After Calibration (out-of-fold)")
fig.tight_layout()
fig.savefig("results python/reliability_diagrams_before_after.png", dpi=150)
print("Saved results python/reliability_diagrams_before_after.png")




