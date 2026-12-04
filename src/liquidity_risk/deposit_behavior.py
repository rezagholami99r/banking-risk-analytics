"""Analyze deposit behavior: stability, run-off rates, balances by type.

The input deposit dataset is synthetic but calibrated to approximate
Iranian-bank deposit mixes (see config.yaml). This module documents the
behavioral assumptions used downstream by LCR/NSFR.
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.common.config_loader import load_config, resolve_paths


def analyze(cfg=None) -> pd.DataFrame:
    cfg = cfg or load_config()
    paths = resolve_paths(cfg)
    paths["figures"].mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(paths["processed"] / "deposits_clean.parquet")
    df["transaction_date"] = pd.to_datetime(df["transaction_date"])

    print(f"[deposit] rows={len(df):,}  period={df['transaction_date'].min().date()} → "
          f"{df['transaction_date'].max().date()}")

    # Stock by type
    by_type = (df.groupby("deposit_type")
                 .agg(n_tx=("deposit_id", "count"),
                      total_balance=("balance", "sum"),
                      avg_balance=("balance", "mean"))
                 .assign(share=lambda x: x["total_balance"] / x["total_balance"].sum()))
    by_type["total_balance"] = by_type["total_balance"].round(0)
    by_type["avg_balance"] = by_type["avg_balance"].round(0)
    print("\nBalance by deposit type:")
    print(by_type.round(4).to_string())

    # Withdrawal ratio per type (negative tx amount as proxy for run-off)
    df["is_withdrawal"] = df["transaction_amount"] < 0
    df["withdrawal_amount"] = df["transaction_amount"].clip(upper=0).abs()
    runoff = (df.groupby("deposit_type")
                .apply(lambda g: g["withdrawal_amount"].sum() / g["balance"].sum(),
                       include_groups=False)
                .rename("observed_runoff_proxy"))
    print("\nObserved withdrawal-to-balance ratio (proxy for run-off):")
    print(runoff.round(4).to_string())

    # Monthly balance trend
    df["month"] = df["transaction_date"].dt.to_period("M").dt.to_timestamp()
    monthly = df.groupby(["month", "deposit_type"])["balance"].sum().unstack(fill_value=0)
    fig, ax = plt.subplots(figsize=(10, 4))
    monthly.plot(ax=ax)
    ax.set_title("Monthly deposit balance by type")
    ax.set_ylabel("Balance (IRR)")
    ax.legend(title="deposit_type")
    plt.tight_layout()
    plt.savefig(paths["figures"] / "liquidity_balance_trend.png", dpi=120)
    plt.close()

    # Stability score per type
    stability = (df.groupby("deposit_type")
                   .apply(lambda g: g["transaction_amount"].std() / g["balance"].mean(),
                          include_groups=False)
                   .rename("volatility_score"))
    print("\nVolatility score (higher = less stable):")
    print(stability.round(4).to_string())

    by_type.to_csv(paths["processed"] / "deposit_by_type.csv")
    print(f"\n[deposit] figure saved to {paths['figures'] / 'liquidity_balance_trend.png'}")
    return by_type


if __name__ == "__main__":
    analyze()