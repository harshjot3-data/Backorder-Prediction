# -*- coding: utf-8 -*-
"""
Created on Mon Jul 20 15:31:57 2026

@author: surin
"""

"""Cross-validated Logistic Regression baseline for backorder prediction.

"""

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, make_scorer, precision_score, recall_score
from sklearn.model_selection import cross_validate
from sklearn.pipeline import Pipeline
import pickle


# Importing runs the documented data checks and exposes X_train, y_train,
# preprocessor_scaled, and cv. 

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "01_EDA"))

from Preprocessing import X_train, cv, preprocessor_scaled, y_train


# =============================================================================
# 1. BUILD THE BASELINE MODEL
# =============================================================================
# class_weight='balanced' gives the rare backorder class a larger training loss
# weight. Without it, a standard Logistic Regression may predict almost every
# item as "No" because 99.331% of the training data is non-backorder.
logistic_regression = LogisticRegression(
    class_weight="balanced",
    max_iter=1000,
    solver="lbfgs",
    random_state=42,
)

# Pipeline ensures that, in every CV fold, imputation/encoding/scaling are
# fitted on that fold's training data only, preventing validation-data leakage.
model = Pipeline(steps=[
    ("preprocessor", preprocessor_scaled),
    ("classifier", logistic_regression),
])


# =============================================================================
# 2. CHOOSE EVALUATION METRICS
# =============================================================================
# Average precision (PR-AUC) is especially informative for this 0.669% positive
# class. ROC-AUC measures ranking; precision/recall/F1 at 0.50 are included as
# a starting point, not necessarily the final decision threshold.
scoring = {
    "pr_auc": "average_precision",
    "roc_auc": "roc_auc",
    "balanced_accuracy": "balanced_accuracy",
    "precision": make_scorer(precision_score, zero_division=0),
    "recall": make_scorer(recall_score, zero_division=0),
    "f1": make_scorer(f1_score, zero_division=0),
}


# =============================================================================
# 3. RUN FIVE-FOLD CROSS-VALIDATION ON TRAINING DATA ONLY
# =============================================================================
# n_jobs=1 avoids holding multiple copies of the 1.69m-row training data in
# memory. Expect this to take several minutes on a typical personal computer.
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

print("\nLogistic Regression (class_weight='balanced') — 5-fold CV results")
print(results_table.round(4))


# Save this table for dissertation reporting and later model comparison
results_table.to_csv(
    "logistic_regression_class_weight_cv_results.csv",
    index=True,
)



# =============================================================================
# 5.  SAVE THE FIVE FITTED PIPELINES
# =============================================================================

with open("logistic_regression_fitted_estimators.pkl", "wb") as f:
   pickle.dump(cv_results["estimator"], f)       
print("\nSaved fitted estimators to logistic_regression_fitted_estimators.pkl")


# check whether to include oof(out of fold) probabilities or not 





