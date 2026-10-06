# -*- coding: utf-8 -*-
"""
Created on Mon Aug 17 21:22:11 2026

@author: surin
"""

"""
Statistical model comparison for the shortlisted models.

Two complementary tests are used, each addressing a different weakness in
naive model comparison:

1. Corrected resampled t-test (Nadeau & Bengio, 2003) — applied to per-fold
   CV metrics (e.g. PR-AUC, F1). A standard paired t-test across CV folds
   is invalid here because the folds share overlapping training data, which
   violates the independence assumption and inflates the Type I error rate.
   The correction adjusts the variance estimate to account for this.

2. DeLong's test (DeLong, DeLong & Clarke-Pearson, 1988) — applied to the
   isotonic-calibrated out-of-fold probabilities, to compare ROC-AUC between
   two models on the *same* set of observations. This properly accounts for
   the correlation between the two models' predictions (since they are
   scored on identical data), which a naive independent-samples test ignores.

Both tests are applied pairwise across the four shortlisted models:
RF (tuned, no imbalance), RF (balanced_subsample), XGBoost (scale_pos_weight),
Balanced RF.

NOTE: RF (tuned, no imbalance) uses the TUNED hyperparameters
(n_estimators=150, max_depth=30, min_samples_split=10, min_samples_leaf=3,
max_features="sqrt"), consistent with the final model used for calibration,
threshold optimisation, SHAP interpretation, and the final external test
evaluation, so that every downstream chapter describes the same final
Random Forest specification.
"""

import pickle
from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "01_EDA"))

from Preprocessing import y_train

# =============================================================================
# 1. CORRECTED RESAMPLED T-TEST (Nadeau & Bengio, 2003)
# =============================================================================
# Standard formula: given per-fold score differences d_i = score_A_i - score_B_i
# across k folds, with n1 = training set size per fold, n2 = validation set
# size per fold, the corrected test statistic is
#
#   t = mean(d) / sqrt( (1/k + n2/n1) * var(d) )
#
# compared against a t-distribution with (k - 1) degrees of freedom. The
# (1/k + n2/n1) correction term inflates the variance estimate relative to a
# naive paired t-test (which effectively uses 1/k alone), correcting for the
# fact that CV folds share overlapping training data and are not independent.

def corrected_resampled_ttest(scores_a, scores_b, n_train, n_val):
    """
    scores_a, scores_b: array-like of per-fold scores (same length, same folds)
    n_train, n_val: approximate number of training / validation observations
                    per fold (assumed equal across folds for this dataset)
    Returns: (t_statistic, p_value)
    """
    d = np.array(scores_a) - np.array(scores_b)
    k = len(d)
    d_mean = d.mean()
    d_var = d.var(ddof=1)

    correction = (1 / k) + (n_val / n_train)
    denom = np.sqrt(correction * d_var)

    if denom == 0:
        return 0.0, 1.0

    t_stat = d_mean / denom
    p_value = 2 * (1 - stats.t.cdf(abs(t_stat), df=k - 1))
    return t_stat, p_value


# Load each shortlisted model's saved per-fold CV results table (already
# produced by the individual model scripts).
# RF (tuned, no imbalance) now points to the TUNED model's CV results file,
# produced by the "tuned RF 5-fold CV + save fitted estimators" script.
cv_result_files = {
    "RF (tuned, no imbalance)": "results python/random_forest_tuned_cv_results.csv",
    "RF (balanced_subsample)": "results python/3. random_forest_class_weight_cv_results.csv",
    "XGBoost (scale_pos_weight)": "results python/6. xgboost_scale_pos_weight_cv_results.csv",
    "Balanced RF": "results python/11. balanced_random_forest_cv_results.csv",
}

cv_fold_scores = {}
for name, path in cv_result_files.items():
    df = pd.read_csv(path, index_col=0)
    # Keep only the 5 numbered fold rows, drop "Mean"/"SD" summary rows
    fold_rows = df.loc[[str(i) for i in range(5)]] if all(str(i) in df.index.astype(str) for i in range(5)) else df.iloc[:5]
    cv_fold_scores[name] = fold_rows

# Approximate fold sizes for the correction term (5-fold CV on 1,687,860 rows)
N_TOTAL = 1_687_860
N_VAL = N_TOTAL // 5
N_TRAIN = N_TOTAL - N_VAL

print("=" * 70)
print("CORRECTED RESAMPLED T-TEST — pairwise comparisons")
print("=" * 70)

resampled_ttest_results = []
for metric in ["pr_auc", "f1"]:
    print(f"\n--- Metric: {metric} ---")
    for (name_a, df_a), (name_b, df_b) in combinations(cv_fold_scores.items(), 2):
        t_stat, p_val = corrected_resampled_ttest(
            df_a[metric].values, df_b[metric].values, N_TRAIN, N_VAL
        )
        sig = "significant (p<0.05)" if p_val < 0.05 else "not significant"
        print(f"  {name_a}  vs  {name_b}: t={t_stat:.3f}, p={p_val:.4f} [{sig}]")
        resampled_ttest_results.append({
            "metric": metric, "model_a": name_a, "model_b": name_b,
            "t_statistic": t_stat, "p_value": p_val, "significant_0.05": p_val < 0.05,
        })

resampled_ttest_table = pd.DataFrame(resampled_ttest_results)
resampled_ttest_table.to_csv("results python/corrected_resampled_ttest_results.csv", index=False)


# =============================================================================
# 2. DELONG'S TEST FOR COMPARING CORRELATED ROC-AUCs
# =============================================================================
# Implementation follows the fast DeLong method (Sun & Xu, 2014), which
# avoids the O(n^2) naive computation of DeLong's original formulation.

def _compute_midrank(x):
    J = np.argsort(x)
    Z = x[J]
    N = len(x)
    T = np.zeros(N, dtype=float)
    i = 0
    while i < N:
        j = i
        while j < N and Z[j] == Z[i]:
            j += 1
        T[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    T2 = np.empty(N, dtype=float)
    T2[J] = T
    return T2


def _fast_delong(preds_list, label_1_count):
    m = label_1_count
    n = preds_list.shape[1] - m
    k = preds_list.shape[0]

    tx = np.empty([k, m], dtype=float)
    ty = np.empty([k, n], dtype=float)
    tz = np.empty([k, m + n], dtype=float)
    for r in range(k):
        tx[r, :] = _compute_midrank(preds_list[r, :m])
        ty[r, :] = _compute_midrank(preds_list[r, m:])
        tz[r, :] = _compute_midrank(preds_list[r, :])

    aucs = tz[:, :m].sum(axis=1) / (m * n) - (m + 1.0) / (2.0 * n)

    v01 = (tz[:, :m] - tx[:, :]) / n
    v10 = 1.0 - (tz[:, m:] - ty[:, :]) / m

    sx = np.cov(v01)
    sy = np.cov(v10)
    delongcov = sx / m + sy / n
    return aucs, delongcov


def delong_roc_test(y_true, proba_a, proba_b):
    """Returns (auc_a, auc_b, z_statistic, p_value) for two correlated models
    evaluated on the same observations."""
    order = np.argsort(-y_true)  # positives first
    y_sorted = y_true[order]
    label_1_count = int(y_sorted.sum())

    preds_list = np.vstack([proba_a[order], proba_b[order]])
    aucs, delongcov = _fast_delong(preds_list, label_1_count)

    l = np.array([1, -1])
    z = (l @ aucs) / np.sqrt(l @ delongcov @ l.T)
    p_value = 2 * (1 - stats.norm.cdf(abs(z)))
    return aucs[0], aucs[1], z, p_value


# Load isotonic-calibrated OOF probabilities from the calibration step.
# This file already contains "RF (tuned, no imbalance)" as a key, since the
# calibration script inherits whatever model names were saved by the
# (updated) reliability diagram script.
with open("results python/calibrated_probabilities.pkl", "rb") as f:
    calibrated_results = pickle.load(f)

y_true_arr = y_train.values.astype(float)

print("\n" + "=" * 70)
print("DELONG'S TEST — pairwise ROC-AUC comparisons (isotonic-calibrated)")
print("=" * 70)

delong_results = []
model_names = list(calibrated_results.keys())
for name_a, name_b in combinations(model_names, 2):
    proba_a = calibrated_results[name_a]["isotonic"]
    proba_b = calibrated_results[name_b]["isotonic"]

    # NOTE: DeLong's test as implemented here scales with O(n^2) memory for
    # the covariance step at very large n. If this is too slow/memory-heavy
    # on the full 1.69M-row training set, subsample (e.g. random 100,000-row
    # subsample, stratified by class) and note this explicitly as a
    # computational compromise in the dissertation text.
    auc_a, auc_b, z_stat, p_val = delong_roc_test(y_true_arr, proba_a, proba_b)
    sig = "significant (p<0.05)" if p_val < 0.05 else "not significant"
    print(f"\n{name_a} (AUC={auc_a:.4f})  vs  {name_b} (AUC={auc_b:.4f})")
    print(f"  z={z_stat:.3f}, p={p_val:.4f} [{sig}]")

    delong_results.append({
        "model_a": name_a, "model_b": name_b,
        "auc_a": auc_a, "auc_b": auc_b,
        "z_statistic": z_stat, "p_value": p_val, "significant_0.05": p_val < 0.05,
    })

delong_table = pd.DataFrame(delong_results)
delong_table.to_csv("results python/delong_test_results.csv", index=False)
print("\nSaved results python/corrected_resampled_ttest_results.csv")
print("Saved results python/delong_test_results.csv")