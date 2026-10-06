# -*- coding: utf-8 -*-
"""
Created on Fri Jul 24 11:17:02 2026

@author: surin
"""

"""
Cross-validated LightGBM without class-imbalance handling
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
from sklearn.pipeline import Pipeline
from lightgbm import LGBMClassifier
import pickle

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "01_EDA"))

from Preprocessing import X_train, cv, preprocessor_tree, y_train


# =============================================================================
# 1. BUILD THE LIGHTGBM MODEL
# =============================================================================
# Baseline LightGBM model using conservative default settings.
# No imbalance handling is applied (is_unbalance=False, scale_pos_weight=1).

# Baseline LightGBM model without any class-imbalance handling.
# scale_pos_weight=1 gives equal weight to both classes.

lightgbm_model = LGBMClassifier(
    objective="binary",
    n_estimators=250,
    learning_rate=0.05,
    max_depth=6,
    num_leaves=31,
    subsample=0.80,
    colsample_bytree=0.80,
    reg_lambda=1.0,
    scale_pos_weight=1,
    random_state=42,
    n_jobs=-1,
)


# =============================================================================
# 2. BUILD THE PIPELINE
# =============================================================================

model = Pipeline(steps=[
    ("preprocessor", preprocessor_tree),
    ("classifier", lightgbm_model),
])


# =============================================================================
# 3. USE IDENTICAL METRICS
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
# 4. RUN FIVE-FOLD CROSS-VALIDATION ON TRAINING DATA ONLY
# =============================================================================


cv_results = cross_validate(
    estimator=model,
    X=X_train,
    y=y_train,
    cv=cv,
    scoring=scoring,
    n_jobs=1,      # Leave at 1; LightGBM itself uses all cores
    return_train_score=False,
    return_estimator=True,
)


# =============================================================================
# 5. REPORT AND SAVE RESULTS
# =============================================================================
results_table = pd.DataFrame({
    metric: cv_results[f"test_{metric}"]
    for metric in scoring
})

# Add summary rows
results_table.loc["Mean"] = results_table.mean()
results_table.loc["SD"] = results_table.iloc[:-1].std()

print("\nLightGBM (no imbalance handling) — 5-fold CV results")
print(results_table.round(4))

# Save fold-wise results together with the summary statistics
results_table.to_csv(
    "lightgbm_no_imbalance_cv_results.csv",
    index=True,
)


# =============================================================================
# 6. SAVE THE FIVE FITTED PIPELINES
# =============================================================================
with open("lightgbm_no_imbalance_fitted_estimators.pkl", "wb") as f:
    pickle.dump(cv_results["estimator"], f)

print("\nSaved fitted estimators to lightgbm_no_imbalance_fitted_estimators.pkl")


# Compare these cross-validation results with Logistic Regression,
# Random Forest and XGBoost before deciding whether further
# LightGBM imbalance-handling experiments are justified.