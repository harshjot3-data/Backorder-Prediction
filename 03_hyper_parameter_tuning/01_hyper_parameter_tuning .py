# -*- coding: utf-8 -*-
"""
Created on Fri Jul 24 11:31:29 2026

@author: surin
"""

"""Hyperparameter tuning for the selected unweighted Random Forest.

This tunes the Random Forest with NO class weighting and NO resampling because
that approach achieved the highest PR-AUC in the model comparison. It uses only
Training_BOP.csv; Testing_BOP.csv remains untouched.
"""

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "01_EDA"))

from Preprocessing import X_train, preprocessor_tree, y_train


# =============================================================================
# 1. DEFINE THE LEAKAGE-SAFE PIPELINE
# =============================================================================
# Preprocessing remains inside the pipeline, so its imputers and encoders are
# fitted only on the training portion of each cross-validation fold.
model = Pipeline(steps=[
    ("preprocessor", preprocessor_tree),
    ("classifier", RandomForestClassifier(
        class_weight=None,  # Explicitly retain the selected no-handling strategy.
        n_jobs=-1,
        random_state=42,
    )),
])


# =============================================================================
# 2. DEFINE A SMALL, REPRODUCIBLE SEARCH SPACE
# =============================================================================
# Six configurations are sampled. This is computationally realistic for the
# 1.69m-row dataset while tuning tree number, complexity, and feature sampling.
parameter_space = {
    "classifier__n_estimators": [100, 150, 200],
    "classifier__max_depth": [None, 20, 30],
    "classifier__min_samples_split": [2, 10, 20],
    "classifier__min_samples_leaf": [1, 3, 5],
    "classifier__max_features": ["sqrt", 0.50, 0.70],
}

# Three folds are used for tuning to control runtime. All folds preserve the
# rare backorder prevalence through stratification.
tuning_cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)

search = RandomizedSearchCV(
    estimator=model,
    param_distributions=parameter_space,
    n_iter=6,
    scoring="average_precision",  # PR-AUC: primary metric for rare backorders.
    cv=tuning_cv,
    n_jobs=1,                      # The forest itself uses all CPU cores.
    refit=True,
    verbose=2,
    random_state=42,
    return_train_score=False,
)


# =============================================================================
# 3. RUN TUNING ON TRAINING DATA ONLY
# =============================================================================
search.fit(X_train, y_train)


# =============================================================================
# 4. REPORT AND SAVE RESULTS
# =============================================================================
print("\nBest unweighted Random Forest settings")
print(search.best_params_)
print(f"Best mean 3-fold PR-AUC: {search.best_score_:.4f}")

all_results = pd.DataFrame(search.cv_results_).sort_values("rank_test_score")
columns_to_save = [
    "rank_test_score", "mean_test_score", "std_test_score",
    "param_classifier__n_estimators", "param_classifier__max_depth",
    "param_classifier__min_samples_split", "param_classifier__min_samples_leaf",
    "param_classifier__max_features",
]
all_results[columns_to_save].to_csv("unweighted_rf_tuning_results.csv", index=False)

# Do not evaluate Testing_BOP.csv here. Next, use the chosen parameters to
# create training-only out-of-fold probabilities and select a decision threshold.
