# -*- coding: utf-8 -*-
"""
Created on Mon Aug 17 10:52:18 2026

@author: surin
"""

import pickle
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_validate
from sklearn.pipeline import Pipeline

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "01_EDA"))

from Preprocessing import X_train, y_train, cv, preprocessor_tree



tuned_rf = RandomForestClassifier(
    n_estimators=150,
    max_depth=30,
    min_samples_split=10,
    min_samples_leaf=3,
    max_features="sqrt",
    class_weight=None,
    n_jobs=-1,
    random_state=42,
)

model = Pipeline(steps=[
    ("preprocessor", preprocessor_tree),
    ("classifier", tuned_rf),
])

cv_results = cross_validate(
    estimator=model, X=X_train, y=y_train, cv=cv,
    scoring={"pr_auc": "average_precision", "f1": "f1"},
    n_jobs=1, return_train_score=False, return_estimator=True,
)

with open("random_forest_tuned_fitted_estimators.pkl", "wb") as f:
    pickle.dump(cv_results["estimator"], f)

# Also save the per-fold CV scores now, needed later for the corrected resampled t-test
import pandas as pd
results_table = pd.DataFrame({m: cv_results[f"test_{m}"] for m in ["pr_auc", "f1"]})
results_table.loc["Mean"] = results_table.mean()
results_table.loc["SD"] = results_table.iloc[:-1].std()
results_table.to_csv("random_forest_tuned_cv_results.csv", index=True)

print("Saved tuned RF fitted estimators and CV results.")