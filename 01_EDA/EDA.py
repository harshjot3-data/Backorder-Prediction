# -*- coding: utf-8 -*-
"""
Created on Sat Jul 18 11:26:08 2026

@author: surin
"""


# =============================================================================
# BACKORDER PREDICTION - EXPLORATORY DATA ANALYSIS (EDA)
#
#
# Purpose:
# Perform an initial exploration of the Backorder Prediction dataset to:
#   - Understand the dataset structure
#   - Quantify class imbalance
#   - Identify missing values and data quality issues
#   - Investigate placeholder values (-99)
#   - Summarise numerical and categorical variables
#   - Explore relationships between features
#   - Produce visualisations for the dissertation
# ============================================================================


from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = PROJECT_ROOT / "data" / "Training_BOP.csv"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "eda_figures"


RANDOM_STATE = 42

TARGET = "went_on_backorder"
ID_COLUMN = "sku"
PERFORMANCE_COLUMNS = ["perf_6_month_avg", "perf_12_month_avg"]
KEY_NUMERIC_COLUMNS = [
    "national_inv", "lead_time", "in_transit_qty", "forecast_3_month",
    "forecast_6_month", "sales_1_month", "sales_3_month", "min_bank",
    "pieces_past_due", "local_bo_qty",
]
FLAG_COLUMNS = [
    "potential_issue", "deck_risk", "oe_constraint", "ppap_risk",
    "stop_auto_buy", "rev_stop",
]


def save_figure(filename: str) -> None:
    """Save the current figure at dissertation-ready resolution."""
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / filename, dpi=300, bbox_inches="tight")
    plt.close()


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", palette="colorblind")

    # Keep SKU as a string: it is an identifier, not an ordinal numeric feature.
    data = pd.read_csv(DATA_PATH, dtype={ID_COLUMN: "string"}, low_memory=False)

    # The supplied CSV contains one fully empty row. Remove only rows that have
    # no information at all, rather than dropping records with a missing field.
    blank_rows = data.isna().all(axis=1).sum()
    data = data.dropna(how="all").copy()

    # -99 denotes unavailable supplier performance in this dataset. It must not
    # be interpreted as a genuine performance score in summaries or graphics.
    data[PERFORMANCE_COLUMNS] = data[PERFORMANCE_COLUMNS].replace(-99, np.nan)

    # A record with no outcome label cannot be used for supervised backorder
    # analysis or modelling. Report it and remove it explicitly. This also
    # handles rows that are not completely blank but still have no target value.
    unlabelled_rows = data[TARGET].isna().sum()
    if unlabelled_rows:
        print(f"Removing {unlabelled_rows} row(s) with a missing {TARGET} label.")
        data = data.dropna(subset=[TARGET]).copy()
    data["target_numeric"] = data[TARGET].eq("Yes").astype("int8")

    # -------------------------------------------------------------------------
    # Data-quality summary
    # -------------------------------------------------------------------------
    print(f"Shape after removal of {blank_rows} completely blank row(s): {data.shape}")
    print("\nData types:\n", data.dtypes)
    print("\nTarget counts:\n", data[TARGET].value_counts())
    print("\nTarget proportions:\n", data[TARGET].value_counts(normalize=True))
    print(f"\nDuplicate complete rows: {data.drop(columns='target_numeric').duplicated().sum()}")
    print(f"Duplicate SKUs: {data[ID_COLUMN].duplicated().sum()}")

    missing = data.drop(columns="target_numeric").isna().sum()
    missing_table = pd.DataFrame({
        "missing_count": missing,
        "missing_percent": missing.div(len(data)).mul(100),
    }).query("missing_count > 0").sort_values("missing_percent", ascending=False)
    print("\nMissing values:\n", missing_table)
    missing_table.to_csv(OUTPUT_DIR / "missingness_summary.csv")

    print("\nNumeric summary statistics:\n", data.select_dtypes(include=np.number).describe().T)
    print("\nCategorical summary statistics:\n", data[FLAG_COLUMNS + [TARGET]].describe().T)

    # -------------------------------------------------------------------------
    # Figure 1: class imbalance. Percent labels make the rare class visible.
    # -------------------------------------------------------------------------
    counts = data[TARGET].value_counts().reindex(["No", "Yes"])
    ax = counts.plot.bar(color=["#4C78A8", "#E45756"], figsize=(6, 4))
    ax.set(title="Backorder Class Distribution", xlabel="Went on backorder", ylabel="Count")
    for index, count in enumerate(counts):
        ax.text(index, count, f"{count / len(data):.3%}", ha="center", va="bottom")
    save_figure("01_class_distribution.png")

    # -------------------------------------------------------------------------
    # Figure 2: missingness after converting sentinel values to missing values.
    # -------------------------------------------------------------------------
    plot_missing = missing_table["missing_percent"].sort_values()
    ax = plot_missing.plot.barh(color="#F58518", figsize=(8, 4))
    ax.set(title="Missing Values by Column", xlabel="Missing values (%)", ylabel="")
    save_figure("02_missingness.png")

    # -------------------------------------------------------------------------
    # Figure 3: distributions. log1p exposes the typical range despite extreme
    # right-skew and preserves zero values. Negative inventory is excluded only
    # from this transform and is reported separately below.
    # -------------------------------------------------------------------------
    distribution_columns = ["national_inv", "lead_time", "sales_1_month", "forecast_3_month"]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for ax, column in zip(axes.flat, distribution_columns):
        values = data.loc[data[column].ge(0), column].dropna()
        ax.hist(np.log1p(values), bins=60, color="#4C78A8", edgecolor="white")
        ax.set(title=f"log(1 + {column})", xlabel="log(1 + value)", ylabel="Frequency")
    save_figure("03_log_feature_distributions.png")

    negative_counts = data[KEY_NUMERIC_COLUMNS].lt(0).sum().sort_values(ascending=False)
    negative_counts = negative_counts[negative_counts.gt(0)]
    print("\nNegative values by selected numeric feature:\n", negative_counts)
    negative_counts.to_csv(OUTPUT_DIR / "negative_value_counts.csv", header=["count"])

    # -------------------------------------------------------------------------
    # Figure 4: backorder rate by binary operational flags. This is more useful
    # than a frequency chart because it compares outcome risk across categories.
    # -------------------------------------------------------------------------
    # Avoid melting the complete 1.69m-row data set (which would create a large
    # temporary table of over 10m rows).
    flag_rate_frames = []
    for column in FLAG_COLUMNS:
        summary = (
            data.groupby(column, observed=True)["target_numeric"]
            .agg(backorder_rate="mean", observations="size")
            .reset_index(names="value")
        )
        summary.insert(0, "feature", column)
        flag_rate_frames.append(summary)
    flag_rates = pd.concat(flag_rate_frames, ignore_index=True)
    flag_rates.to_csv(OUTPUT_DIR / "flag_backorder_rates.csv", index=False)
    plt.figure(figsize=(10, 5))
    ax = sns.barplot(data=flag_rates, x="feature", y="backorder_rate", hue="value")
    ax.set(title="Backorder Rate by Operational Flag", xlabel="", ylabel="Backorder rate")
    ax.yaxis.set_major_formatter("{x:.1%}")
    plt.xticks(rotation=30, ha="right")
    save_figure("04_flag_backorder_rates.png")

    # -------------------------------------------------------------------------
    # Figure 5: selected numeric association matrix. Correlation is descriptive
    # only: small linear correlations do not imply a feature is unhelpful to a
    # nonlinear ML model.
    # -------------------------------------------------------------------------
    heatmap_columns = [
        "national_inv", "lead_time", "in_transit_qty", "forecast_3_month",
        "forecast_6_month", "sales_1_month", "sales_3_month", "min_bank",
        "pieces_past_due", "local_bo_qty", "target_numeric",
    ]
    correlation = data[heatmap_columns].corr(method="spearman")
    correlation["target_numeric"].sort_values(ascending=False).to_csv(
        OUTPUT_DIR / "spearman_correlation_with_target.csv", header=["spearman_correlation"]
    )
    plt.figure(figsize=(11, 9))
    sns.heatmap(correlation, cmap="RdBu_r", center=0, annot=True, fmt=".2f", square=True)
    plt.title("Spearman Correlation of Selected Numeric Features")
    save_figure("05_spearman_correlation_heatmap.png")

    # A random sample is only for console inspection and is reproducible.
    print("\nReproducible sample:\n", data.sample(10, random_state=RANDOM_STATE).T)

    # Do not use target_numeric as a feature in modelling. Keep it only in this
    # local EDA dataframe; construct X later by explicitly dropping TARGET,
    # target_numeric, and the SKU identifier.
    print(f"\nSaved EDA tables and figures to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()