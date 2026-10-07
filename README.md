# Predicting Product Backorders Under Severe Class Imbalance

A backorder happens when a customer orders something that isn't in stock, so fulfilment gets delayed. It isn't automatically a lost sale — the customer can still wait. But research on online retailers has found that customers who experience backorder delays go on to order less afterwards. Backorders are rare but missing one can still be costly.

That gap — between how rare an event is and how much a miss can cost — is what makes this a hard classification problem, and not just a technical one. A model that ranks backorders well isn't automatically useful for deciding what to do about them. This project asks a more specific question:

**Can a rare-event classifier be made decision-ready — not just accurate — through calibration and cost-sensitive threshold selection?**

MSc dissertation project, Statistical Data Science @ University of Birmingham. 

## The data

[Kaggle Product Backorders dataset](https://www.kaggle.com/datasets/) — not included in this repo; download separately and place in `data/`.

- 1.69M training observations, held-out external test set of 242K observations, never touched until final evaluation
- 21 predictors: inventory and supply, demand signals, supplier performance, operational flags
- Backorder prevalence: **0.669%** in training — severe imbalance is the central challenge here

  <img width="1750" height="1148" alt="01_class_distribution" src="https://github.com/user-attachments/assets/cf91a97d-f27e-49c8-b8f9-4d7c20c3c334" />

## How the analysis is structured

The project follows a chain of questions, each one building on the last:

1. **Which modelling approach discriminates best under this level of imbalance?** -> model comparison
2. **Can the best configuration be improved further?** -> hyperparameter tuning
3. **Can its predicted probabilities actually be trusted?** -> calibration
4. **Given those probabilities and the real asymmetry in error costs, when should a prediction trigger an alert?** -> cost-sensitive thresholding
5. **Are the differences between models real, or just sampling noise?** -> statistical testing
6. **How does it hold up on data it's never seen?** -> external test evaluation
7. **What is it actually picking up on?** -> SHAP interpretability

Good discrimination alone doesn't answer any of questions 3 through 7. That's the gap this project tries to close.

## 1. Model comparison

Five model families — Logistic Regression, Random Forest, XGBoost, LightGBM, Balanced Random Forest — each evaluated with several imbalance-handling strategies (class weighting, balanced subsampling, random undersampling, scale_pos_weight).

| Model | PR-AUC | F1 |
|---|---|---|
| Logistic Regression (weighted) | 0.021 | 0.025 |
| **Random Forest (no imbalance handling)** | **0.439** | 0.062 |
| Random Forest (balanced subsample) | 0.348 | 0.423 |
| Random Forest (undersampling) | 0.269 | 0.299 |
| XGBoost (none) | 0.262 | 0.091 |
| XGBoost (scale_pos_weight) | 0.246 | 0.108 |
| LightGBM (none) | 0.244 | 0.081 |
| LightGBM (scale_pos_weight) | 0.209 | 0.094 |
| Balanced Random Forest | 0.248 | 0.106 |

The unweighted Random Forest had the best PR-AUC. The balanced-subsample Random Forest had the best F1. That split is the point — imbalance handling changed classification behaviour at a fixed threshold, but didn't improve the underlying ranking of positive cases. Four configurations were carried forward for probabilistic evaluation.

## 2. Calibration — can the probabilities be trusted?

A model can rank cases correctly and still be badly miscalibrated — confident when it shouldn't be. Brier score measures this directly (0 = perfect).

| Model | Raw Brier | Isotonic Brier |
|---|---|---|
| RF (no imbalance) | 0.0050 | 0.0048 |
| RF (balanced subsample) | 0.0109 | 0.0050 |
| XGBoost (scale_pos_weight) | 0.0713 | 0.0057 |
| Balanced RF | 0.0744 | 0.0057 |

The unweighted RF was already reasonably calibrated. XGBoost and Balanced RF were substantially overconfident before correction. After isotonic calibration, all four converged to around 0.005 — which matters, because the next step depends on these probabilities being reliable.

## 3. Cost-sensitive threshold

A false negative here means missing an item that goes on backorder. A false positive means flagging one that doesn't. These costs aren't symmetric — a missed backorder is assumed five times costlier than a false alarm (C_FP : C_FN = 1:5, an illustrative assumption, not verified operational data). That gives a Bayes-optimal threshold of **t\* = 0.1667**, well below the default 0.5.

| Model | Cost reduction | Recall | Precision |
|---|---|---|---|
| RF (no imbalance) | -20.6% | 0.557 | 0.373 |
| RF (balanced subsample) | -22.8% | 0.543 | 0.360 |
| XGBoost (scale_pos_weight) | -14.2% | 0.356 | 0.283 |
| Balanced RF | -14.7% | 0.357 | 0.289 |

At this threshold, every model reduced total cost — the tuned unweighted Random Forest had the lowest cost and the highest recall and precision. Decision curve analysis confirmed positive net benefit across the relevant threshold range, not just at this single point.

## 4. Are these differences real?

With a dataset this large, almost any difference becomes statistically significant — so the question isn't just "is there a difference," it's "is the difference meaningful."

- **Corrected resampled t-test** (PR-AUC, F1): the unweighted Random Forest significantly beat every other configuration (p < 0.001)
- **DeLong's test** (ROC-AUC): XGBoost and Balanced RF were statistically indistinguishable (p = 0.66 on PR-AUC, p = 0.18 on ROC-AUC)
- AUC differences across all models ranged 0.004-0.017

## 5. Final external test

The tuned, isotonic-calibrated Random Forest, evaluated once — and only once — on the untouched external test set:

| Metric | Value |
|---|---|
| PR-AUC | 0.233 |
| ROC-AUC | 0.921 |
| Recall | 0.244 (vs. 0.557 in cross-validation) |
| Precision | 0.365 |

Strong discrimination held up on unseen data (ROC-AUC 0.921). At the selected threshold, the model caught around a quarter of actual backorders, and roughly one in three alerts was correct. Recall dropped noticeably from cross-validation, alongside a shift in prevalence between the two partitions (0.669% in training vs. 1.110% in test). Both calibrators produced compressed probabilities on the test set — evidence of distributional shift that the available data didn't allow pinning down further.

## 6. What's driving the predictions

SHAP analysis on the final model: `national_inv` (national inventory level) is the dominant feature by a clear margin — lower inventory means higher predicted backorder risk. Forecast and sales variables follow, suggesting both current stock levels and demand signals contribute meaningfully.


## Conclusion

Good predictive performance alone isn't enough for a decision problem. This project isn't a new model — it's a more rigorous decision framework: calibration diagnosis, cost-sensitive thresholding, corrected significance testing, and interpretability via SHAP, applied end to end to a severely imbalanced rare-event problem.

## Repository structure

```
01_EDA/                      Exploratory data analysis and preprocessing pipeline
02_model_comparison/         12 model x imbalance-strategy configurations
03_tuning_and_calibration/   Hyperparameter tuning, Platt/isotonic calibration
04_threshold_and_testing/    Cost-sensitive thresholding, statistical tests
05_interpretability/         SHAP analysis
06_final_evaluation/         External test set evaluation
outputs/                     Figures and result tables, numbered in narrative order
data/                        Not included — download from Kaggle and place CSVs here
```

*(Adjust folder names above to match your actual repo layout.)*

## Reproducing this

1. Download `Training_BOP.csv` and `Testing_BOP.csv` from the Kaggle Product Backorders dataset into `data/`
2. `pip install -r requirements.txt`
3. Run scripts in numeric order within each folder — each stage depends on outputs saved by the one before it
