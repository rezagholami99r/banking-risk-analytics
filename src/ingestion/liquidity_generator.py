"""Generate a synthetic, calibrated deposit dataset for liquidity analysis.

Not loan-level real data — no public dataset exists at this granularity —
but the deposit-type mix is calibrated to approximate Iranian banking ratios
documented in config.yaml.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.common.config_loader import load_config, resolve_paths


def generate(cfg=None) -> pd.DataFrame:
    cfg = cfg or load_config()
    paths = resolve_paths(cfg)
    rng = np.random.default_rng(cfg["project"]["seed"])

    n = cfg["data"]["liquidity"]["n_transactions"]
    mix = cfg["data"]["liquidity"]["deposit_mix"]

    types = list(mix.keys())
    probs = np.array([mix[t] for t in types])
    probs = probs / probs.sum()

    deposit_type = rng.choice(types, size=n, p=probs)

    scale = {
        "current":    np.exp(rng.normal(np.log(50_000_000), 0.8, n)),
        "savings":    np.exp(rng.normal(np.log(30_000_000), 0.9, n)),
        "short_term": np.exp(rng.normal(np.log(200_000_000), 0.8, n)),
        "long_term":  np.exp(rng.normal(np.log(800_000_000), 0.7, n)),
    }
    balance = np.array([scale[t][i] for i, t in enumerate(deposit_type)])
    balance = balance.clip(1_000_000, 100_000_000_000)

    start = pd.Timestamp("2022-01-01")
    dates = start + pd.to_timedelta(rng.integers(0, 730, n), unit="D")

    direction = rng.choice([-1, 1], size=n, p=[0.55, 0.45])
    tx_amount = (balance * rng.uniform(0.01, 0.15, n) * direction).round(0)

    df = pd.DataFrame({
        "deposit_id": [f"D{i:08d}" for i in range(n)],
        "deposit_type": deposit_type,
        "balance": balance.round(0),
        "transaction_date": dates,
        "transaction_amount": tx_amount,
    }).sort_values("transaction_date").reset_index(drop=True)

    paths["processed"].mkdir(parents=True, exist_ok=True)
    out = paths["processed"] / "deposits_clean.parquet"
    df.to_parquet(out, index=False)
    print(f"[liquidity] wrote {out}  ({len(df):,} rows)")
    return df


if __name__ == "__main__":
    generate()