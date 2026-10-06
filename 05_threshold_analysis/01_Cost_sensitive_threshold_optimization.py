# -*- coding: utf-8 -*-
"""
Created on Thu Aug  6 13:40:41 2026

@author: surin
"""

# =============================================================================
# SCRIPT B: COST-SENSITIVE THRESHOLD OPTIMIZATION
# =============================================================================
"""
Derives the Bayes-optimal decision threshold t* = C_FP / (C_FP + C_FN) for
each shortlisted model using isotonic-calibrated probabilities, and produces
a decision curve analysis (net benefit vs. threshold probability) to
validate the choice empirically.
 
NOTE ON COST RATIO: C_FP and C_FN are not derived from the data itself; they
must be stated as an explicit modelling assumption. A ratio of 1:5
(C_FN five times costlier than C_FP) is used below as an illustrative,
moderately conservative example — a missed backorder is assumed more costly
than an unnecessary review, but not to an extreme degree. This ratio should
be justified explicitly in the dissertation text (Section 3.9) as a
stated assumption, and results should be shown across a *range* of plausible
ratios (via the decision curve) rather than relying on a single fixed value,
since the "correct" ratio is context-dependent and not something this
dissertation claims to determine empirically.
"""

import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "01_EDA"))

from Preprocessing import y_train
 
with open("results python/calibrated_probabilities.pkl", "rb") as f:
    calibrated_results = pickle.load(f)
 
# =============================================================================
# 1. BAYES-OPTIMAL THRESHOLD FOR A STATED COST RATIO
# =============================================================================
C_FP = 1.0
C_FN = 5.0
t_star = C_FP / (C_FP + C_FN)
print(f"Stated cost ratio C_FP:C_FN = {C_FP}:{C_FN}")
print(f"Bayes-optimal threshold t* = {t_star:.4f}\n")
 
threshold_summary = []
for name, data in calibrated_results.items():
    y_proba = data["isotonic"]
    y_pred_default = (y_proba >= 0.5).astype(int)
    y_pred_optimal = (y_proba >= t_star).astype(int)
 
    tn_d, fp_d, fn_d, tp_d = confusion_matrix(y_train, y_pred_default).ravel()
    tn_o, fp_o, fn_o, tp_o = confusion_matrix(y_train, y_pred_optimal).ravel()
 
    cost_default = C_FP * fp_d + C_FN * fn_d
    cost_optimal = C_FP * fp_o + C_FN * fn_o
 
    threshold_summary.append({
        "model": name,
        "default_threshold_cost": cost_default,
        "optimal_threshold_cost": cost_optimal,
        "cost_reduction_pct": 100 * (cost_default - cost_optimal) / cost_default,
        "optimal_threshold_recall": tp_o / (tp_o + fn_o),
        "optimal_threshold_precision": tp_o / (tp_o + fp_o) if (tp_o + fp_o) > 0 else np.nan,
    })
 
threshold_table = pd.DataFrame(threshold_summary)
print(threshold_table.round(4).to_string(index=False))
threshold_table.to_csv("results python/threshold_optimization_summary.csv", index=False)
 
# =============================================================================
# DECISION CURVE ANALYSIS (net benefit across a range of threshold
# probabilities, standard approach — Vickers & Elkin, 2006)
# =============================================================================
# Threshold range extended to 0.25 (rather than stopping at 0.05) so that the
# plot comfortably includes the actual chosen Bayes-optimal threshold
# (t* = 0.1667, Section 3.9), rather than cropping it out of the figure.
thresholds = np.linspace(0.001, 0.25, 200)
n = len(y_train)
 
T_STAR = 0.1667  # Bayes-optimal threshold under the stated cost ratio C_FP:C_FN = 1:5
prevalence = y_train.mean()
 
fig, ax = plt.subplots(figsize=(8, 6))
 
for name, data in calibrated_results.items():
    y_proba = data["isotonic"]
    net_benefits = []
    for pt in thresholds:
        y_pred = (y_proba >= pt).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_train, y_pred).ravel()
        net_benefit = (tp / n) - (fp / n) * (pt / (1 - pt))
        net_benefits.append(net_benefit)
    ax.plot(thresholds, net_benefits, label=name)
 
# Reference strategies: treat-all and treat-none
treat_all = [(prevalence) - (1 - prevalence) * (pt / (1 - pt)) for pt in thresholds]
ax.plot(thresholds, treat_all, linestyle="--", color="black", label="Treat all")
ax.axhline(0, linestyle="--", color="grey", label="Treat none")
 
# Mark the actual chosen decision threshold
ax.axvline(
    T_STAR, linestyle=":", color="red", linewidth=1.5,
    label=f"Chosen threshold (t*={T_STAR:.4f})",
)
 
ax.set_xlabel("Threshold probability")
ax.set_ylabel("Net benefit")
ax.set_title("Decision Curve Analysis (isotonic-calibrated probabilities)")
ax.legend(fontsize=8)
ax.set_ylim(-0.001, 0.007)
fig.tight_layout()
fig.savefig("results python/decision_curve_analysis_final.png", dpi=300, bbox_inches="tight")
print("\nSaved results python/decision_curve_analysis_final.png")
 

