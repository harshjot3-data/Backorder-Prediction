# -*- coding: utf-8 -*-
"""
Created on Mon Aug 17 12:12:27 2026

@author: surin
"""
"""
Platt scaling and isotonic regression calibration for the shortlisted
models, using nested cross-validation on the training out-of-fold
probabilities.

IMPORTANT: the inner CV used to fit/evaluate the calibrators uses
StratifiedKFold rather than plain KFold, since plain KFold can produce
folds with meaningfully different class ratios by chance under this
dataset's severe class imbalance (0.669% positive prevalence), which can
destabilise isotonic regression's fit in particular.

This script automatically uses whichever models are present in
oof_probabilities_shortlist.pkl -- run the (updated) reliability diagram
script first, which now uses the TUNED Random Forest's fitted estimators,
so "RF (tuned, no imbalance)" is included here rather than the untuned
baseline.
"""

import pickle
import numpy as np
import matplotlib.pyplot as plt
from sklearn.calibration import calibration_curve
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss
from sklearn.model_selection import StratifiedKFold

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "01_EDA"))

from Preprocessing import y_train

with open("results python/oof_probabilities_shortlist.pkl", "rb") as f:
    shortlist = pickle.load(f)

fig, ax = plt.subplots(figsize=(7, 7))
ax.plot([0, 1], [0, 1], linestyle="--", color="grey", label="Perfectly calibrated")

calibrated_results = {}

for name, data in shortlist.items():
    y_proba_raw = data["oof_proba"]

    y_proba_platt = np.zeros(len(y_train))
    y_proba_isotonic = np.zeros(len(y_train))

    # StratifiedKFold requires the class labels for its split, unlike KFold.
    inner_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    for train_idx, val_idx in inner_cv.split(y_proba_raw, y_train):
        # Platt scaling: fit a 1D logistic regression on the raw probabilities
        platt = LogisticRegression()
        platt.fit(y_proba_raw[train_idx].reshape(-1, 1), y_train.iloc[train_idx])
        y_proba_platt[val_idx] = platt.predict_proba(
            y_proba_raw[val_idx].reshape(-1, 1)
        )[:, 1]

        # Isotonic regression: fit a monotonic step function
        iso = IsotonicRegression(out_of_bounds="clip")
        iso.fit(y_proba_raw[train_idx], y_train.iloc[train_idx])
        y_proba_isotonic[val_idx] = iso.predict(y_proba_raw[val_idx])

    brier_raw = brier_score_loss(y_train, y_proba_raw)
    brier_platt = brier_score_loss(y_train, y_proba_platt)
    brier_iso = brier_score_loss(y_train, y_proba_isotonic)

    print(f"\n{name}")
    print(f"  Raw Brier:      {brier_raw:.5f}")
    print(f"  Platt Brier:    {brier_platt:.5f}")
    print(f"  Isotonic Brier: {brier_iso:.5f}")

    calibrated_results[name] = {
        "raw": y_proba_raw,
        "platt": y_proba_platt,
        "isotonic": y_proba_isotonic,
        "brier_raw": brier_raw,
        "brier_platt": brier_platt,
        "brier_iso": brier_iso,
    }

with open("results python/calibrated_probabilities.pkl", "wb") as f:
    pickle.dump(calibrated_results, f)

print("\nSaved calibrated probabilities to results python/calibrated_probabilities.pkl")