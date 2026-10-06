# -*- coding: utf-8 -*-
"""
Created on Wed Jul 22 11:37:11 2026

@author: surin
"""

"""Balanced Random Forest experiment for backorder prediction.

Requires imbalanced-learn.
"""

import pandas as pd
from imblearn.ensemble import BalancedRandomForestClassifier
from sklearn.metrics import f1_score, make_scorer, precision_score, recall_score
from sklearn.model_selection import cross_validate
from sklearn.pipeline import Pipeline
import pickle

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "01_EDA"))

from Preprocessing import X_train, cv, preprocessor_tree, y_train


# =============================================================================
# 1. BUILD THE BALANCED RANDOM FOREST 
# =============================================================================
# Each tree receives a balanced bootstrap sample: all/bootstrapped minority
# examples and the same number of sampled majority examples. This differs from
# one-time random undersampling because a different majority sample is drawn for
# every tree, allowing the forest to use more majority-class information overall.
#
# Explicit parameter values make the experiment reproducible across imbalanced-
# learn versions. Do not add class_weight: that would combine two techniques.
model = Pipeline(steps=[
    ("preprocessor", preprocessor_tree),
    ("classifier", BalancedRandomForestClassifier(
        n_estimators=150,
        max_features="sqrt",
        min_samples_leaf=5,
        sampling_strategy="all",
        replacement=True,
        bootstrap=False,
        class_weight=None,
        n_jobs=-1,
        random_state=42,
    )),
])


# =============================================================================
# 2. USE IDENTICAL METRICS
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
# 3. RUN FIVE-FOLD CV ON TRAINING DATA ONLY
# =============================================================================
cv_results = cross_validate(
    estimator=model,
    X=X_train,
    y=y_train,
    cv=cv,
    scoring=scoring,
    n_jobs=1,  # The forest itself uses all available CPU cores.
    return_train_score=False,
    return_estimator=True,
)


# =============================================================================
# 4. REPORT AND SAVE RESULTS
# =============================================================================
results_table = pd.DataFrame({
    metric: cv_results[f"test_{metric}"]
    for metric in scoring
})

# Add summary rows
results_table.loc["Mean"] = results_table.mean()
results_table.loc["SD"] = results_table.iloc[:-1].std()

print("\nBalanced Random Forest — 5-fold CV results")
print(results_table.round(4))

# Save fold-wise results together with the summary statistics
results_table.to_csv(
    "balanced_random_forest_cv_results.csv",
    index=True,
)


# =============================================================================
# 5. SAVE THE FIVE FITTED PIPELINES
# =============================================================================
with open("balanced_random_forest_fitted_estimators.pkl", "wb") as f:
    pickle.dump(cv_results["estimator"], f)

print("\nSaved fitted estimators to balanced_random_forest_fitted_estimators.pkl")




