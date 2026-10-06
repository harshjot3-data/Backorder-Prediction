# -*- coding: utf-8 -*-
"""
Created on Tue Jul 21 16:00:12 2026

@author: surin
"""
"""
Cross-validated Random Forest with random undersampling
for backorder prediction.

"""
import pandas as pd
from imblearn.pipeline import Pipeline  # Not sklearn.pipeline: supports samplers.
from imblearn.under_sampling import RandomUnderSampler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, make_scorer, precision_score, recall_score
from sklearn.model_selection import cross_validate
import pickle

# This matches the filename currently used in your Spyder project.
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "01_EDA"))

from Preprocessing import X_train, cv, preprocessor_tree, y_train


# =============================================================================
# 1. BUILD A LEAKAGE-SAFE SAMPLING PIPELINE
# =============================================================================
# sampling_strategy=0.10 retains a 1:10 minority-to-majority ratio after
# sampling: every backorder record is retained and random non-backorder records
# are reduced. No synthetic observations are created.
#
# Pipeline applies the sampler only during .fit() on each CV training fold; it
# never resamples that fold's validation data or the external test data.
model = Pipeline(steps=[
    ("preprocessor", preprocessor_tree),
    ("undersampler", RandomUnderSampler(sampling_strategy=0.10, random_state=42)),
    ("classifier", RandomForestClassifier(
        n_estimators=150,
        max_features="sqrt",
        min_samples_leaf=5,
        class_weight=None,       # Do not combine class weighting with RUS here.
        n_jobs=-1,
        random_state=42,
    )),
])


# =============================================================================
# 2. USE THE SAME METRICS AS ALL OTHER EXPERIMENTS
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
# 3. RUN FIVE-FOLD CROSS VALIDATION ON TRAINING DATA ONLY
# =============================================================================
cv_results = cross_validate(
    estimator=model,
    X=X_train,
    y=y_train,
    cv=cv,
    scoring=scoring,
    n_jobs=1,  # Random Forest itself uses all CPU cores.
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

print("\nRandom Forest (random undersampling, 1:10) — 5-fold CV results")
print(results_table.round(4))

# Save fold-wise results together with the summary statistics
results_table.to_csv(
    "random_forest_random_undersampling_cv_results.csv",
    index=True,
)



# =============================================================================
# 5.  SAVE THE FIVE FITTED PIPELINES
# =============================================================================
with open("random_forest_random_undersampling_fitted_estimators.pkl", "wb") as f:
    pickle.dump(cv_results["estimator"], f)
print("\nSaved fitted estimators to random_forest_random_undersampling_fitted_estimators.pkl")
