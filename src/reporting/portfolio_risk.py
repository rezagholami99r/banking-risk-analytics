"""Portfolio-level risk view: loan-level exposure, concentration, and
a simple expected loss decomposition.
"""
from __future__ import annotations

import pandas as pd

from src.common.config_loader import load_config, resolve_paths


def analyze_portfolio(cfg=None) -> dict:
    cfg = cfg or load_config()
    paths = resolve_paths(cfg)

    credit = pd.read_parquet(paths["processed"] / "credit_clean.parquet")
    preds = pd.read_parquet(paths["processed"] / "pd_test_predictions.parquet")
    metrics = pd.read_csv(paths["processed"] / "pd_metrics.csv")
    best = metrics.iloc[0]["model"]
    avg_pd = preds[f"proba_{best}"].mean()

    credit["EAD"] = credit["facility_amount"] * cfg["credit_risk"]["ead_factor"]
    credit["EL_contribution"] = avg_pd * cfg["credit_risk"]["lgd"] * credit["EAD"]

    # Concentration by loan purpose
    by_purpose = (credit.groupby("loan_purpose")
                    .agg(n=("EAD", "count"),
                         ead=("EAD", "sum"),
                         el=("EL_contribution", "sum"))
                    .assign(ead_share=lambda x: x["ead"] / x["ead"].sum(),
                            el_share=lambda x: x["el"] / x["el"].sum())
                    .sort_values("ead", ascending=False))
    by_purpose.to_csv(paths["processed"] / "portfolio_by_purpose.csv")

    # Top-10% concentration (by EAD)
    credit_sorted = credit.sort_values("EAD", ascending=False).reset_index(drop=True)
    top10_cut = int(len(credit_sorted) * 0.10)
    top10_ead = credit_sorted.iloc[:top10_cut]["EAD"].sum()
    top10_share = top10_ead / credit_sorted["EAD"].sum()

    # By credit-score bucket
    credit["score_bucket"] = pd.cut(
        credit["credit_score"],
        bins=[0, 620, 660, 700, 740, 1000],
        labels=["<620", "620-660", "660-700", "700-740", "740+"],
    )
    by_score = (credit.groupby("score_bucket", observed=True)
                  .agg(n=("EAD", "count"),
                       ead=("EAD", "sum"),
                       el=("EL_contribution", "sum"))
                  .assign(el_rate=lambda x: x["el"] / x["ead"]))
    by_score.to_csv(paths["processed"] / "portfolio_by_score.csv")

    summary = {
        "total_ead": float(credit["EAD"].sum()),
        "total_el": float(credit["EL_contribution"].sum()),
        "avg_pd": float(avg_pd),
        "top10_ead_share": float(top10_share),
        "n_loans": int(len(credit)),
    }

    print("\n=== Portfolio risk ===")
    print(f"  Loans:              {summary['n_loans']:,}")
    print(f"  Total EAD:          {summary['total_ead']:,.0f}")
    print(f"  Total EL:           {summary['total_el']:,.0f}")
    print(f"  Avg PD:             {summary['avg_pd']:.2%}")
    print(f"  Top-10% EAD share:  {summary['top10_ead_share']:.2%}")
    print("\nBy purpose:")
    print(by_purpose.to_string())
    print("\nBy credit-score bucket:")
    print(by_score.to_string())

    return summary


if __name__ == "__main__":
    analyze_portfolio()