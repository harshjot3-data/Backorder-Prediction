# -*- coding: utf-8 -*-
"""
Created on Tue Jul 21 16:09:46 2026

@author: surin
"""

"""
Cross-validated XGBoost with random undersampling for backorder prediction.
"""

import pandas as pd
from imblearn.pipeline import Pipeline  # Supports fit_resample within CV folds.
from imblearn.under_sampling import RandomUnderSampler
from sklearn.metrics import f1_score, make_scorer, precision_score, recall_score
from sklearn.model_selection import cross_validate
from xgboost import XGBClassifier
import pickle


import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "01_EDA"))

from Preprocessing import X_train, cv, preprocessor_tree, y_train


# =============================================================================
# 1. BUILD A LEAKAGE-SAFE RANDOM-UNDERSAMPLING XGBOOST PIPELINE
# =============================================================================
# A 1:10 minority-to-majority ratio is created only inside the training portion
# of each CV fold. scale_pos_weight remains 1: this experiment isolates random
# undersampling, rather than combining two imbalance techniques.
model = Pipeline(steps=[
    ("preprocessor", preprocessor_tree),
    ("undersampler", RandomUnderSampler(sampling_strategy=0.10, random_state=42)),
    ("classifier", XGBClassifier(
        objective="binary:logistic",
        eval_metric="logloss",
        n_estimators=250,
        max_depth=6,
        learning_rate=0.05,
        min_child_weight=5,
        subsample=0.80,
        colsample_bytree=0.80,
        reg_lambda=1.0,
        scale_pos_weight=1,       # No class weighting in this RUS experiment.
        tree_method="hist",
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
    n_jobs=1,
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

print("\nXGBoost (random undersampling, 1:10) — 5-fold CV results")
print(results_table.round(4))

# Save fold-wise results together with the summary statistics
results_table.to_csv(
    "xgboost_random_undersampling_cv_results.csv",
    index=True,
)


# =============================================================================
# 5. SAVE THE FIVE FITTED PIPELINES
# =============================================================================
with open("xgboost_random_undersampling_fitted_estimators.pkl", "wb") as f:
    pickle.dump(cv_results["estimator"], f)

print("\nSaved fitted estimators to xgboost_random_undersampling_fitted_estimators.pkl")



