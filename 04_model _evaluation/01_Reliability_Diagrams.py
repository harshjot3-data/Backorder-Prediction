# -*- coding: utf-8 -*-
"""
Created on Mon Aug 17 10:46:33 2026

@author: surin
"""

"""
Reliability diagrams and Brier scores for the shortlisted models
(out-of-fold, training data).

IMPORTANT: RF (no imbalance) here uses the TUNED hyperparameters
(n_estimators=150, max_depth=30, min_samples_split=10, min_samples_leaf=3,
max_features="sqrt"), consistent with the final model used for SHAP
interpretation and the final external test evaluation. This ensures the
calibration, threshold optimisation, and statistical testing chapters all
describe the same final Random Forest specification, rather than the
untuned baseline used only in the initial model comparison.

Before running this script:
  1. Run the hyperparameter tuning script (unchanged) to confirm the best
     parameters.
  2. Run the "tuned RF 5-fold CV + save fitted estimators" script to
     produce random_forest_tuned_fitted_estimators.pkl.
Only then run this script.
"""

import pickle
import numpy as np
import matplotlib.pyplot as plt
from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "01_EDA"))

from Preprocessing import X_train, y_train, cv

# =============================================================================
# 1. FITTED ESTIMATOR FILES FOR EACH SHORTLISTED MODEL
# =============================================================================
# RF (no imbalance) now points to the TUNED model's fitted estimators.
model_files = {
    "RF (tuned, no imbalance)": "random_forest_tuned_fitted_estimators.pkl",
    "RF (balanced_subsample)": "random_forest_class_weight_fitted_estimators.pkl",
    "XGBoost (scale_pos_weight)": "xgboost_scale_pos_weight_fitted_estimators.pkl",
    "Balanced RF": "balanced_random_forest_fitted_estimators.pkl",
}

# =============================================================================
# 2. GENERATE OUT-OF-FOLD PROBABILITIES AND RELIABILITY CURVES
# =============================================================================
fig, ax = plt.subplots(figsize=(7, 7))
ax.plot([0, 1], [0, 1], linestyle="--", color="grey", label="Perfectly calibrated")

results = {}

for name, filepath in model_files.items():
    with open(filepath, "rb") as f:
        fitted_pipes = pickle.load(f)

    y_proba_oof = np.zeros(len(y_train))
    for (_, val_idx), pipe in zip(cv.split(X_train, y_train), fitted_pipes):
        y_proba_oof[val_idx] = pipe.predict_proba(X_train.iloc[val_idx])[:, 1]

    prob_true, prob_pred = calibration_curve(
        y_train, y_proba_oof, n_bins=15, strategy="quantile"
    )
    ax.plot(prob_pred, prob_true, marker="o", label=name)

    brier = brier_score_loss(y_train, y_proba_oof)
    results[name] = {"brier_score": brier, "oof_proba": y_proba_oof}
    print(f"{name}: Brier score = {brier:.5f}")

# =============================================================================
# 3. FINALISE AND SAVE THE PLOT
# =============================================================================
ax.set_xlabel("Mean predicted probability")
ax.set_ylabel("Fraction of positives")
ax.set_title("Reliability Diagrams — Shortlisted Models (out-of-fold)")
ax.legend()
fig.tight_layout()
fig.savefig("results python/reliability_diagrams.png", dpi=150)
plt.close(fig)

# =============================================================================
# 4. SAVE OOF PROBABILITIES FOR REUSE
# =============================================================================
# Reused downstream by: calibration fitting (Platt/isotonic), threshold
# optimisation, decision curve analysis, and statistical hypothesis testing.
with open("results python/oof_probabilities_shortlist.pkl", "wb") as f:
    pickle.dump(results, f)

print("\nSaved: results python/reliability_diagrams.png")
print("Saved: results python/oof_probabilities_shortlist.pkl")