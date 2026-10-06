# -*- coding: utf-8 -*-
"""
Created on Thu Aug 20 12:23:22 2026

@author: surin
"""

"""
Cross-validated Logistic Regression, no class weighting (reference/baseline
comparison), for backorder prediction.

Included as a reference point demonstrating the behaviour of an unweighted
linear model under severe class imbalance, before class_weight='balanced' is
applied (see logistic_regression_class_weight_cv_results.csv for that
comparison).
"""
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, make_scorer, precision_score, recall_score
from sklearn.model_selection import cross_validate
from sklearn.pipeline import Pipeline
import pickle


import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "01_EDA"))

from Preprocessing import X_train, cv, preprocessor_scaled, y_train

# =============================================================================
# 1. BUILD THE REFERENCE MODEL — NO CLASS WEIGHTING
# =============================================================================
logistic_regression_none = LogisticRegression(
    class_weight=None,
    max_iter=1000,
    solver="lbfgs",
    random_state=42,
)

model = Pipeline(steps=[
    ("preprocessor", preprocessor_scaled),
    ("classifier", logistic_regression_none),
])

# =============================================================================
# 2. SAME METRICS AS THE CLASS-WEIGHTED RUN, FOR DIRECT COMPARABILITY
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
# 3. RUN FIVE-FOLD CROSS-VALIDATION ON TRAINING DATA ONLY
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
results_table.loc["Mean"] = results_table.mean()
results_table.loc["SD"] = results_table.iloc[:-1].std()

print("\nLogistic Regression (class_weight=None, reference) — 5-fold CV results")
print(results_table.round(4))

results_table.to_csv(
    "logistic_regression_none_cv_results.csv",
    index=True,
)

# =============================================================================
# 5. SAVE THE FIVE FITTED PIPELINES
# =============================================================================
with open("logistic_regression_none_fitted_estimators.pkl", "wb") as f:
    pickle.dump(cv_results["estimator"], f)

print("\nSaved fitted estimators to logistic_regression_none_fitted_estimators.pkl")