# -*- coding: utf-8 -*-
"""
Created on Tue Jul 21 15:23:52 2026

@author: surin
"""
"""
Cross-validated Random Forest for backorder prediction.

"""
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, make_scorer, precision_score, recall_score
from sklearn.model_selection import cross_validate
from sklearn.pipeline import Pipeline
import pickle


import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "01_EDA"))

from Preprocessing import X_train, cv, preprocessor_tree, y_train


# =============================================================================
# 1. BUILD THE RANDOM FOREST MODEL
# =============================================================================
# The settings control runtime and overfitting on this very large data set.
# balanced_subsample recalculates class weights for each bootstrap sample.
random_forest = RandomForestClassifier(
    n_estimators=150,
    max_features="sqrt",
    min_samples_leaf=5,
    class_weight=None,
    n_jobs=-1,
    random_state=42,
)

# The tree preprocessor imputes and one-hot encodes but does not scale numeric
# features, because Random Forests are invariant to feature scale.
model = Pipeline(steps=[
    ("preprocessor", preprocessor_tree),
    ("classifier", random_forest),
])


# =============================================================================
# 2. USE THE SAME METRICS AS LOGISTIC REGRESSION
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
# Random Forest is substantially slower than Logistic Regression here. n_jobs=1
# prevents cross_validate from launching several forests at once; the forest
# itself uses all available CPU cores through n_jobs=-1.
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
# 4. REPORT AND SAVE THE RESULTS
# =============================================================================
results_table = pd.DataFrame({
    metric: cv_results[f"test_{metric}"]
    for metric in scoring
})
# Add summary rows (consistent with the Logistic Regression results table)
results_table.loc["Mean"] = results_table.mean()
results_table.loc["SD"] = results_table.iloc[:-1].std()


print("\nRandom Forest (no imbalance handling) — 5-fold CV results")
print(results_table.round(4))
# Save this table for dissertation reporting and later model comparison
results_table.to_csv(
    "random_forest_no_imbalance_cv_results.csv",
    index=True,
)


# =============================================================================
# 5.  SAVE THE FIVE FITTED PIPELINES
# =============================================================================
with open("random_forest_no_imbalance_fitted_estimators.pkl", "wb") as f:
    pickle.dump(cv_results["estimator"], f)
print("\nSaved fitted estimators to random_forest_no_imbalance_fitted_estimators.pkl")
    


