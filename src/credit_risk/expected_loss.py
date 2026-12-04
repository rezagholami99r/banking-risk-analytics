"""Compute Expected Loss = PD × LGD × EAD across the portfolio."""
from __future__ import annotations

import pandas as pd

from src.common.config_loader import load_config, resolve_paths


def compute_expected_loss(cfg=None) -> pd.DataFrame:
    cfg = cfg or load_config()
    paths = resolve_paths(cfg)

    df = pd.read_parquet(paths["processed"] / "credit_clean.parquet")
    preds = pd.read_parquet(paths["processed"] / "pd_test_predictions.parquet")

    # Use the best model's average PD on the test set; portfolio level.
    proba_cols = [c for c in preds.columns if c.startswith("proba_")]
    metrics = pd.read_csv(paths["processed"] / "pd_metrics.csv")
    best_model = metrics.iloc[0]["model"]
    best_col = f"proba_{best_model}"
    print(f"[el] using best model: {best_model}")

    avg_pd = preds[best_col].mean()
    lgd = cfg["credit_risk"]["lgd"]
    ead_factor = cfg["credit_risk"]["ead_factor"]

    df["PD"] = avg_pd
    df["LGD"] = lgd
    df["EAD"] = df["facility_amount"] * ead_factor
    df["EL"] = df["PD"] * df["LGD"] * df["EAD"]

    by_type = (df.groupby("loan_purpose")
                 .agg(n_loans=("EAD", "count"),
                      total_ead=("EAD", "sum"),
                      total_el=("EL", "sum"))
                 .assign(el_rate=lambda x: x["total_el"] / x["total_ead"])
                 .sort_values("total_el", ascending=False))
    by_type.to_csv(paths["processed"] / "expected_loss_by_purpose.csv")

    print(f"[el] portfolio average PD  = {avg_pd:.4f}")
    print(f"[el] portfolio LGD         = {lgd:.2f}")
    print(f"[el] total EAD             = {df['EAD'].sum():,.0f}")
    print(f"[el] total EL              = {df['EL'].sum():,.0f}")
    print(f"[el] portfolio EL rate     = {df['EL'].sum() / df['EAD'].sum():.4f}")
    print("\nBy loan purpose:")
    print(by_type.to_string())
    return by_type


if __name__ == "__main__":
    compute_expected_loss()