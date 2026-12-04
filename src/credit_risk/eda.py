"""Exploratory data analysis for the credit portfolio.

Produces summary statistics and a small set of figures that go into the
final report. Run standalone or via run_all.py.
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.common.config_loader import load_config, resolve_paths


def run_eda(cfg=None) -> pd.DataFrame:
    cfg = cfg or load_config()
    paths = resolve_paths(cfg)
    paths["figures"].mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(paths["processed"] / "credit_clean.parquet")
    print(f"[eda] rows={len(df):,}  default_rate={df['default_flag'].mean():.3f}")

    # 1) Numeric summary
    num_cols = ["facility_amount", "monthly_income", "debt_to_income",
                "credit_score", "employment_length"]
    summary = df[num_cols + ["default_flag"]].describe().T
    summary["missing_pct"] = (df[num_cols + ["default_flag"]].isna().mean() * 100).round(2)
    print(summary)

    # 2) Default rate by credit-score decile
    if "credit_score" in df.columns:
        df["_score_bin"] = pd.qcut(df["credit_score"], 10, duplicates="drop")
        by_score = df.groupby("_score_bin", observed=True)["default_flag"].mean().reset_index()
        fig, ax = plt.subplots(figsize=(9, 4))
        sns.barplot(data=by_score, x="_score_bin", y="default_flag", ax=ax, color="#4C72B0")
        ax.set_title("Default rate by credit-score decile")
        ax.set_ylabel("Observed default rate")
        ax.tick_params(axis="x", rotation=45)
        plt.tight_layout()
        plt.savefig(paths["figures"] / "eda_default_by_score.png", dpi=120)
        plt.close()

    # 3) Default rate by loan purpose
    if "loan_purpose" in df.columns:
        by_purpose = (df.groupby("loan_purpose")["default_flag"]
                        .agg(["mean", "count"])
                        .rename(columns={"mean": "default_rate", "count": "n"})
                        .sort_values("default_rate", ascending=False))
        fig, ax = plt.subplots(figsize=(9, 4))
        sns.barplot(x=by_purpose.index, y=by_purpose["default_rate"], ax=ax, color="#DD8452")
        ax.set_title("Default rate by loan purpose")
        ax.set_ylabel("Observed default rate")
        ax.tick_params(axis="x", rotation=45)
        plt.tight_layout()
        plt.savefig(paths["figures"] / "eda_default_by_purpose.png", dpi=120)
        plt.close()
        print(by_purpose)

    # 4) Correlation heatmap
    corr = df[num_cols + ["default_flag"]].corr()
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0, ax=ax)
    ax.set_title("Correlation matrix")
    plt.tight_layout()
    plt.savefig(paths["figures"] / "eda_correlation.png", dpi=120)
    plt.close()

    print(f"[eda] figures saved to {paths['figures']}")
    return summary


if __name__ == "__main__":
    run_eda()