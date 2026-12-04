"""Stress-test LCR and NSFR under deposit run-off scenarios.

Scenarios scale the base run-off factors by a multiplier (mild / moderate /
severe). This shows how far the bank's liquidity buffer must go to remain
above the 100% regulatory floor.
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd

from src.common.config_loader import load_config, resolve_paths
from src.liquidity_risk.lcr_nsfr import compute as compute_base


def analyze_stress(cfg=None) -> pd.DataFrame:
    cfg = cfg or load_config()
    paths = resolve_paths(cfg)
    paths["figures"].mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(paths["processed"] / "deposits_clean.parquet")
    by_type = (df.groupby("deposit_type")["balance"]
                 .agg(["sum"])
                 .rename(columns={"sum": "total_balance"}))
    base_run_off = cfg["liquidity_risk"]["run_off_factors"]
    scenarios = cfg["liquidity_risk"]["stress_scenarios"]

    base = compute_base(cfg)
    hqla = base["hqla_total"]

    rows = []
    for name, multiplier in scenarios.items():
        stressed_outflows = sum(
            by_type.loc[t, "total_balance"] * base_run_off.get(t, 0.10) * multiplier
            for t in by_type.index
        )
        lcr = hqla / stressed_outflows if stressed_outflows else float("inf")
        rows.append({"scenario": name, "multiplier": multiplier,
                     "outflows": stressed_outflows, "LCR": lcr})

    # Add base case
    rows.insert(0, {"scenario": "base", "multiplier": 1.0,
                    "outflows": base["total_outflows"], "LCR": base["LCR"]})
    out = pd.DataFrame(rows)
    print(out.to_string(index=False))

    # Plot
    fig, ax = plt.subplots(figsize=(8, 4))
    colors = ["#4C72B0" if s == "base" else
              ("#DD8452" if lcr >= 1.0 else "#C44E52")
              for s, lcr in zip(out["scenario"], out["LCR"])]
    ax.bar(out["scenario"], out["LCR"], color=colors)
    ax.axhline(1.0, color="black", linestyle="--", linewidth=0.9, label="100% floor")
    ax.set_ylabel("LCR")
    ax.set_title("LCR under deposit run-off stress")
    ax.legend()
    for i, v in enumerate(out["LCR"]):
        ax.text(i, v, f"{v:.1%}", ha="center", va="bottom", fontsize=9)
    plt.tight_layout()
    plt.savefig(paths["figures"] / "liquidity_lcr_stress.png", dpi=120)
    plt.close()

    out.to_csv(paths["processed"] / "liquidity_stress.csv", index=False)
    print(f"\n[stress] figure saved to {paths['figures'] / 'liquidity_lcr_stress.png'}")
    return out


if __name__ == "__main__":
    analyze_stress()