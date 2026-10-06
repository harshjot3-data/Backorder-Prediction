# -*- coding: utf-8 -*-
"""
Created on Mon Jul 20 09:44:29 2026

@author: surin
"""

"""Leakage-safe preprocessing setup for backorder prediction.

This script creates a clean labelled data set, makes
a stratified development/holdout split, and defines preprocessing objects.

"""


from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# =============================================================================
# 1. CONFIGURATION
# =============================================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = PROJECT_ROOT / "data" / "Training_BOP.csv"
TEST_DATA_PATH = PROJECT_ROOT / "data" / "Testing_BOP.csv"


TARGET = "went_on_backorder"
ID_COLUMN = "sku"
PERFORMANCE_COLUMNS = ["perf_6_month_avg", "perf_12_month_avg"]
RANDOM_STATE = 42


def clean_labelled_data(path: Path) -> tuple[pd.DataFrame, pd.Series]:
    """Apply identical documented data-quality corrections to one labelled file."""
    # Read SKU as text because it is an identifier, not an ordinal measurement.
    frame = pd.read_csv(path, dtype={ID_COLUMN: "string"}, low_memory=False)

    # Remove fully blank rows and rows with no outcome label. The latter cannot
    # support supervised learning because no correct class is available.
    frame = frame.dropna(how="all").dropna(subset=[TARGET]).copy()

    # Remove accidental whitespace from category labels, e.g. " Yes ".
    for column in frame.select_dtypes(include=["object", "string"]).columns:
        frame[column] = frame[column].astype("string").str.strip()

    # -99 means supplier performance is unavailable, not a genuine score.
    frame[PERFORMANCE_COLUMNS] = frame[PERFORMANCE_COLUMNS].replace(-99, np.nan)

    expected_labels = {"No", "Yes"}
    observed_labels = set(frame[TARGET].dropna().unique())
    if not observed_labels.issubset(expected_labels):
        raise ValueError(f"Unexpected target labels in {path.name}: {observed_labels - expected_labels}")

    target = frame[TARGET].eq("Yes").astype("int8")  # Yes=1, No=0.
    features = frame.drop(columns=[ID_COLUMN, TARGET])
    return features, target


# =============================================================================
# 2. LOAD AND APPLY ONLY DOCUMENTED DATA-QUALITY CORRECTIONS
# =============================================================================
# Apply the same cleaning to both files. The test file is never used for model
# selection, cross-validation, imputing medians, scaling, or resampling.
X_train, y_train = clean_labelled_data(DATA_PATH)
X_test, y_test = clean_labelled_data(TEST_DATA_PATH)

# SKU is excluded inside clean_labelled_data: it is a unique ID and could cause
# memorisation rather than learning generalisable operational patterns.
if X_train.columns.tolist() != X_test.columns.tolist():
    raise ValueError("Training and test feature columns do not match.")

# Identify columns from their data types after the documented corrections.
numeric_features = X_train.select_dtypes(include=np.number).columns.tolist()
categorical_features = X_train.select_dtypes(include=["object", "string", "category", "bool"]).columns.tolist()

print(f"Training observations: {len(X_train):,}; positive prevalence = {y_train.mean():.3%}")
print(f"External test observations: {len(X_test):,}; positive prevalence = {y_test.mean():.3%}")
print(f"Features: {X_train.shape[1]} ({len(numeric_features)} numeric, {len(categorical_features)} categorical)")
print("\nNumeric features:\n", numeric_features)
print("\nCategorical features:\n", categorical_features)


# =============================================================================
# 3. DEFINE STRATIFIED CROSS-VALIDATION ON TRAINING DATA ONLY
# =============================================================================
# Use these folds for tuning and comparing models. Stratification ensures every
# fold contains rare backorder cases. The external test set remains untouched.
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
print("\nModel selection will use 5-fold stratified cross-validation on Training_BOP.csv.")


# =============================================================================
# 4. DEFINE REUSABLE PREPROCESSING PIPELINES
# =============================================================================
# Numeric values: median imputation is robust to the strong skew/outliers in
# inventory and sales fields. add_indicator=True tells a model that a value was
# missing, which can itself be predictive.
numeric_unscaled = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
])

# Scaling is needed for distance/gradient-based models such as Logistic
# Regression, SVM, and k-NN. It is unnecessary for tree-based models.
numeric_scaled = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
    ("scaler", StandardScaler()),
])

# One-hot encoding turns operational Yes/No flags into model-ready numeric
# columns. handle_unknown='ignore' prevents failure if a new category appears
# in the untouched holdout or future deployment data.
categorical_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore")),
])

# Use this preprocessor with tree-based models, e.g. Decision Tree, Random
# Forest, XGBoost, and LightGBM. It leaves numeric magnitudes unscaled.
preprocessor_tree = ColumnTransformer(
    transformers=[
        ("numeric", numeric_unscaled, numeric_features),
        ("categorical", categorical_pipeline, categorical_features),
    ],
    remainder="drop",
)

# Use this preprocessor with Logistic Regression, SVM, or k-NN.
preprocessor_scaled = ColumnTransformer(
    transformers=[
        ("numeric", numeric_scaled, numeric_features),
        ("categorical", categorical_pipeline, categorical_features),
    ],
    remainder="drop",
)


# =============================================================================
# 5. NEXT STEP (DO NOT RUN OUTSIDE A MODEL PIPELINE)
# =============================================================================
# Fit one of the preprocessors ONLY inside cross-validation, for example:
#
# from sklearn.linear_model import LogisticRegression
# model = Pipeline(steps=[
#     ("preprocessor", preprocessor_scaled),
#     ("classifier", LogisticRegression(class_weight="balanced", max_iter=1000,
#                                         random_state=RANDOM_STATE)),
# ])
#
# Fit/tune models using X_train/y_train and cv. Keep X_test/y_test untouched
# until you have selected the final model and decision threshold. If using
# SMOTE, use imblearn.pipeline.Pipeline so it is applied only within each fold.
