# -*- coding: utf-8 -*-
"""
Created on Fri Jul 24 14:24:30 2026

@author: surin
"""

"""
SHAP interpretation for the locked final Random Forest.

The final Random Forest is fitted on the full training data using the
hyperparameters selected during tuning.

Global SHAP interpretation is based on a reproducible sample of 2,000
training observations.

Local SHAP explanations are generated for representative:
    - True Positive (TP)
    - True Negative (TN)
    - False Positive (FP)
    - False Negative (FN)

The TP/TN/FP/FN classification is determined using the final decision rule:
    1. Random Forest raw probability
    2. Isotonic calibration
    3. Cost-sensitive threshold t* = 0.1667

SHAP values themselves explain the underlying Random Forest prediction,
not the subsequent calibration transformation.
"""

# =============================================================================
# IMPORTS
# =============================================================================

import pickle
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.isotonic import IsotonicRegression


import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "01_EDA"))
from Preprocessing import X_train, preprocessor_tree, y_train


# =============================================================================
# 1. REBUILD AND FIT THE LOCKED FINAL MODEL
# =============================================================================

model = Pipeline(steps=[
    ("preprocessor", preprocessor_tree),
    ("classifier", RandomForestClassifier(
        n_estimators=150,
        max_depth=30,
        min_samples_split=10,
        min_samples_leaf=3,
        max_features="sqrt",
        class_weight=None,
        n_jobs=-1,
        random_state=42,
    )),
])

model.fit(X_train, y_train)


# =============================================================================
# 2. TAKE A REPRODUCIBLE SAMPLE FOR SHAP EXPLANATION
# =============================================================================

# SHAP on all 1.69 million observations is unnecessary and computationally
# expensive. A reproducible sample of 2,000 training observations is used
# for global and local interpretation.

SHAP_SAMPLE_SIZE = 2000

X_explain_raw = X_train.sample(
    n=min(SHAP_SAMPLE_SIZE, len(X_train)),
    random_state=42
)


# =============================================================================
# 3. TRANSFORM THE EXPLANATION SAMPLE
# =============================================================================

preprocessor = model.named_steps["preprocessor"]
forest = model.named_steps["classifier"]

X_explain = preprocessor.transform(X_explain_raw)

# Convert sparse matrix to dense format if necessary for SHAP.
if hasattr(X_explain, "toarray"):
    X_explain = X_explain.toarray()

feature_names = preprocessor.get_feature_names_out()

feature_names_display = [
    name.replace("numeric__", "").replace("categorical__", "")
    for name in feature_names
]


# =============================================================================
# 4. CALCULATE SHAP VALUES FOR THE POSITIVE (BACKORDER) CLASS
# =============================================================================

explainer = shap.TreeExplainer(forest)

shap_values = explainer.shap_values(X_explain)

# SHAP versions differ:
# Older versions return [class_0, class_1].
# Newer versions may return (samples, features, classes).

if isinstance(shap_values, list):

    shap_positive = shap_values[1]

elif shap_values.ndim == 3:

    shap_positive = shap_values[:, :, 1]

else:

    shap_positive = shap_values




# =============================================================================
# 5. GLOBAL SHAP BAR PLOT
# =============================================================================

plt.figure(figsize=(14, 10))

shap.summary_plot(
    shap_positive,
    X_explain,
    feature_names=feature_names_display,
    plot_type="bar",
    max_display=20,
    show=False,
)

plt.title(
    "SHAP Global Feature Importance: Backorder Probability"
)

plt.tight_layout()

plt.savefig(
    "rf_shap_global_importance.png",
    dpi=300,
    bbox_inches="tight",
    pad_inches=0.8
)

plt.close()


# ================================================================
# 7. BEESWARM: DIRECTION AND MAGNITUDE OF FEATURE EFFECTS
# ================================================================

plt.close("all")
plt.figure(figsize=(10, 8))

shap.summary_plot(
    shap_positive,
    X_explain,
    feature_names=feature_names_display,
    max_display=20,
    show=False,
)

plt.title("SHAP Feature Effects on Backorder Probability")
plt.tight_layout()
plt.savefig(
    "rf_shap_beeswarm.png",
    dpi=300,
    bbox_inches="tight"
)
plt.close("all")

# =============================================================================
# 8. FIT FINAL ISOTONIC CALIBRATION FOR LOCAL CASE CLASSIFICATION
# =============================================================================

"""
The final decision rule uses isotonic-calibrated probabilities.

The raw out-of-fold probabilities for the tuned Random Forest are loaded
from the previously generated shortlist file. The isotonic calibration
mapping is then fitted using these training OOF predictions.

This calibration is used here only to determine the final TP/TN/FP/FN
classification of the SHAP explanation sample.
"""

with open(
    "results python/oof_probabilities_shortlist.pkl",
    "rb"
) as f:

    oof_results = pickle.load(f)


# Raw OOF probabilities for the tuned, unweighted Random Forest.
rf_oof_raw = oof_results[
    "RF (tuned, no imbalance)"
]["oof_proba"]


# Fit isotonic calibration using all available OOF training predictions.
final_isotonic = IsotonicRegression(
    out_of_bounds="clip"
)

final_isotonic.fit(
    rf_oof_raw,
    y_train
)


# =============================================================================
# 9. OBTAIN RAW AND CALIBRATED PROBABILITIES FOR SHAP SAMPLE
# =============================================================================

# Raw probability from the final tuned Random Forest.
raw_proba_explain = forest.predict_proba(
    X_explain
)[:, 1]


# Calibrated probability used for the final decision.
calibrated_proba_explain = final_isotonic.predict(
    raw_proba_explain
)


# =============================================================================
# 10. APPLY FINAL COST-SENSITIVE DECISION THRESHOLD
# =============================================================================

# Final threshold derived from C_FP:C_FN = 1:5.
T_STAR = 0.1667

y_pred_explain = (
    calibrated_proba_explain >= T_STAR
).astype(int)


# Actual observed outcomes.
y_actual_explain = y_train.loc[
    X_explain_raw.index
].to_numpy()


# =============================================================================
# 11. IDENTIFY TP, TN, FP AND FN CASES
# =============================================================================

tp_idx = np.where(
    (y_actual_explain == 1) &
    (y_pred_explain == 1)
)[0]

tn_idx = np.where(
    (y_actual_explain == 0) &
    (y_pred_explain == 0)
)[0]

fp_idx = np.where(
    (y_actual_explain == 0) &
    (y_pred_explain == 1)
)[0]

fn_idx = np.where(
    (y_actual_explain == 1) &
    (y_pred_explain == 0)
)[0]


print("\nFinal decision-rule classification:")
print(f"TP: {len(tp_idx)}")
print(f"TN: {len(tn_idx)}")
print(f"FP: {len(fp_idx)}")
print(f"FN: {len(fn_idx)}")


# =============================================================================
# 12. SELECT REPRESENTATIVE CASES
# =============================================================================

"""
Rather than arbitrarily taking the first observation in each category:

TP:
    Highest calibrated probability among correctly identified backorders.

TN:
    Lowest calibrated probability among correctly rejected non-backorders.

FP:
    False positive closest to the final threshold from above.

FN:
    False negative closest to the final threshold from below.

The FP and FN cases are therefore particularly informative because they
represent borderline decisions around the final operating threshold.
"""

cases = {
    "TP": tp_idx,
    "TN": tn_idx,
    "FP": fp_idx,
    "FN": fn_idx,
}

descriptions = {

    "TP":
        "True Positive: correctly predicted backorder",

    "TN":
        "True Negative: correctly predicted non-backorder",

    "FP":
        "False Positive: incorrectly predicted backorder",

    "FN":
        "False Negative: missed backorder",
}


selected_cases = {}


for case, idx_array in cases.items():

    if len(idx_array) == 0:

        print(
            f"No {case} examples found in the SHAP sample — skipping."
        )

        continue


    # -------------------------------------------------------------------------
    # TRUE POSITIVE
    # -------------------------------------------------------------------------

    if case == "TP":

        index = idx_array[
            np.argmax(
                calibrated_proba_explain[idx_array]
            )
        ]


    # -------------------------------------------------------------------------
    # TRUE NEGATIVE
    # -------------------------------------------------------------------------

    elif case == "TN":

        index = idx_array[
            np.argmin(
                calibrated_proba_explain[idx_array]
            )
        ]


    # -------------------------------------------------------------------------
    # FALSE POSITIVE
    # -------------------------------------------------------------------------

    elif case == "FP":

        index = idx_array[
            np.argmin(
                np.abs(
                    calibrated_proba_explain[idx_array]
                    - T_STAR
                )
            )
        ]


    # -------------------------------------------------------------------------
    # FALSE NEGATIVE
    # -------------------------------------------------------------------------

    else:

        index = idx_array[
            np.argmin(
                np.abs(
                    calibrated_proba_explain[idx_array]
                    - T_STAR
                )
            )
        ]


    selected_cases[case] = index


    print(
        f"\n{case}:"
        f"\n  Raw RF probability       = "
        f"{raw_proba_explain[index]:.4f}"
        f"\n  Calibrated probability   = "
        f"{calibrated_proba_explain[index]:.4f}"
        f"\n  Final threshold          = "
        f"{T_STAR:.4f}"
        f"\n  Actual outcome           = "
        f"{y_actual_explain[index]}"
        f"\n  Final predicted outcome  = "
        f"{y_pred_explain[index]}"
    )


# =============================================================================
# 13. CREATE SHAP WATERFALL PLOTS
# =============================================================================

expected_value = explainer.expected_value

if np.ndim(expected_value) > 0:

    base_value_positive = expected_value[1]

else:

    base_value_positive = expected_value


for case, index in selected_cases.items():

    explanation = shap.Explanation(

        values=shap_positive[index],

        base_values=base_value_positive,

        data=X_explain[index],

        feature_names=feature_names_display,
    )


    plt.figure(figsize=(10, 7))


    shap.plots.waterfall(
        explanation,
        max_display=15,
        show=False
    )


    plt.title(
        f"SHAP Waterfall: {case}\n"
        f"{descriptions[case]}"
    )


    plt.tight_layout()


    plt.savefig(
        f"rf_shap_waterfall_{case.lower()}.png",
        dpi=300,
        bbox_inches="tight"
    )


    plt.close()


    print(
        f"Saved: "
        f"rf_shap_waterfall_{case.lower()}.png"
    )


# =============================================================================
# 14. SAVE LOCAL CASE INFORMATION
# =============================================================================

local_case_results = []

for case, index in selected_cases.items():

    local_case_results.append({

        "case": case,

        "description": descriptions[case],

        "sample_index": X_explain_raw.index[index],

        "actual_outcome": y_actual_explain[index],

        "raw_rf_probability":
            raw_proba_explain[index],

        "calibrated_probability":
            calibrated_proba_explain[index],

        "decision_threshold":
            T_STAR,

        "predicted_outcome":
            y_pred_explain[index],

    })


local_case_results = pd.DataFrame(
    local_case_results
)


local_case_results.to_csv(
    "rf_shap_local_cases.csv",
    index=False
)


print(
    "\nSaved local SHAP case information:"
    "\n  rf_shap_local_cases.csv"
)


print("\nSHAP analysis completed successfully.")