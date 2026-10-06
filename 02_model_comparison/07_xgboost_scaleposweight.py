# -*- coding: utf-8 -*-
"""
Created on Tue Jul 21 11:46:36 2026

@author: surin
"""

"""Cross-validated XGBoost with scale_pos_weight  for backorder prediction.

"""

import pandas as pd
from sklearn.metrics import f1_score, make_scorer, precision_score, recall_score
from sklearn.model_selection import cross_validate
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier
import pickle


import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "01_EDA"))

from Preprocessing import X_train, cv, preprocessor_tree, y_train


# =============================================================================
# 1. CALCULATE THE CLASS-IMBALANCE WEIGHT FROM TRAINING DATA ONLY
# =============================================================================
# XGBoost recommends the ratio of negative to positive examples as a sensible
# initial value for scale_pos_weight on an imbalanced binary classification task.
negative_count = (y_train == 0).sum()
positive_count = (y_train == 1).sum()
scale_pos_weight = negative_count / positive_count
print(f"XGBoost scale_pos_weight: {scale_pos_weight:.2f}")


# =============================================================================
# 2. BUILD THE XGBOOST MODEL
# =============================================================================
# tree_method='hist' is the fast histogram-based tree construction method.
# These are deliberately conservative baseline settings, not a final tuned model.
xgboost_model = XGBClassifier(
    objective="binary:logistic",
    eval_metric="logloss",
    n_estimators=250,
    max_depth=6,
    learning_rate=0.05,
    min_child_weight=5,
    subsample=0.80,
    colsample_bytree=0.80,
    reg_lambda=1.0,
    scale_pos_weight=scale_pos_weight,
    tree_method="hist",
    n_jobs=-1,
    random_state=42,
)

# The tree preprocessor imputes and one-hot encodes predictors. It is fitted
# independently within each CV training fold by the Pipeline, preventing leakage.
model = Pipeline(steps=[
    ("preprocessor", preprocessor_tree),
    ("classifier", xgboost_model),
])


# =============================================================================
# 3. USE THE IDENTICAL METRICS AS THE OTHER MODELS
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
# n_jobs=1 prevents five separate XGBoost fits competing for memory/CPU. XGBoost
# itself uses all available cores through n_jobs=-1.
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
# 5. REPORT AND SAVE RESULTS
# =============================================================================
results_table = pd.DataFrame({
    metric: cv_results[f"test_{metric}"]
    for metric in scoring
})

# Add summary rows
results_table.loc["Mean"] = results_table.mean()
results_table.loc["SD"] = results_table.iloc[:-1].std()

print("\nXGBoost (scale_pos_weight) — 5-fold CV results")
print(results_table.round(4))

# Save fold-wise results together with the summary statistics
results_table.to_csv(
    "xgboost_scale_pos_weight_cv_results.csv",
    index=True,
)



# =============================================================================
# 6. SAVE THE FIVE FITTED PIPELINES
# =============================================================================
with open("xgboost_scale_pos_weight_fitted_estimators.pkl", "wb") as f:
    pickle.dump(cv_results["estimator"], f)

print("\nSaved fitted estimators to xgboost_scale_pos_weight_fitted_estimators.pkl")




