# -*- coding: utf-8 -*-
"""
Created on Fri Jul 24 11:18:40 2026

@author: surin
"""

"""
Cross-validated LightGBM with random undersampling
for backorder prediction.
"""

import pandas as pd

from sklearn.metrics import (
    f1_score,
    make_scorer,
    precision_score,
    recall_score,
)

from sklearn.model_selection import cross_validate
from lightgbm import LGBMClassifier
from imblearn.pipeline import Pipeline
from imblearn.under_sampling import RandomUnderSampler
import pickle


import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "01_EDA"))

from Preprocessing import X_train, y_train, cv, preprocessor_tree


# =============================================================================
# 1. BUILD LIGHTGBM MODEL
# =============================================================================

lightgbm_model = LGBMClassifier(
    objective="binary",
    n_estimators=250,
    learning_rate=0.05,
    max_depth=6,
    num_leaves=31,
    subsample=0.80,
    colsample_bytree=0.80,
    reg_lambda=1.0,
    random_state=42,
    n_jobs=-1,
    verbosity=-1,
)


# =============================================================================
# 2. RANDOM UNDERSAMPLER
# =============================================================================

undersampler = RandomUnderSampler(
    sampling_strategy=0.10,     #  minority / majority ratio after undersampling
    random_state=42,
)


# =============================================================================
# 3.  BUILD THE PIPELINE
# =============================================================================

model = Pipeline([
    ("preprocessor", preprocessor_tree),
    ("undersampler", undersampler),
    ("classifier", lightgbm_model),
])


# =============================================================================
# 4. USE IDENTICAL METRICS
# =============================================================================

scoring = {
    "pr_auc": "average_precision",
    "roc_auc": "roc_auc",
    "balanced_accuracy": "balanced_accuracy",
    "precision": make_scorer(precision_score, zero_division=0),
    "recall": make_scorer(recall_score, zero_division=0),
    "f1": make_scorer(f1_score, zero_division=0),
}


# =============================================================================
# 5.  RUN FIVE-FOLD CROSS-VALIDATION ON TRAINING DATA ONLY
# =============================================================================

cv_results = cross_validate(
    estimator=model,
    X=X_train,
    y=y_train,
    cv=cv,
    scoring=scoring,
    n_jobs=1,
    return_train_score=False,
    return_estimator=True,
)


# =============================================================================
# 6. REPORT AND SAVE RESULTS
# =============================================================================
results_table = pd.DataFrame({
    metric: cv_results[f"test_{metric}"]
    for metric in scoring
})

# Add summary rows
results_table.loc["Mean"] = results_table.mean()
results_table.loc["SD"] = results_table.iloc[:-1].std()

print("\nLightGBM (Random UnderSampling) — 5-fold CV results")
print(results_table.round(4))

# Save fold-wise results together with the summary statistics
results_table.to_csv(
    "lightgbm_random_undersampling_cv_results.csv",
    index=True,
)


# =============================================================================
# 7. SAVE THE FIVE FITTED PIPELINES
# =============================================================================
with open("lightgbm_random_undersampling_fitted_estimators.pkl", "wb") as f:
    pickle.dump(cv_results["estimator"], f)

print("\nSaved fitted estimators to lightgbm_random_undersampling_fitted_estimators.pkl")


