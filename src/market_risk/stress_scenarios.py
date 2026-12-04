"""Stress-test the market portfolio under hypothetical shocks.

Applies shocks from config to the latest prices and reports P&L impact.
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd

from src.common.config_loader import load_config, resolve_paths


def run_stress(cfg=None) -> pd.DataFrame:
    cfg = cfg or load_config()
    paths = resolve_paths(cfg)
    paths["figures"].mkdir(parents=True, exist_ok=True)

    # Load the returns window written by historical_var
    returns = pd.read_parquet(paths["processed"] / "market_returns_window.parquet")
    last_prices = (1 + returns).cumprod().iloc[-1]  # normalized index level

    scenarios = cfg["market_risk"]["stress_scenarios"]
    rows = []

    # Single-asset shocks
    for asset_col, shock_key in [("tedpix_return", "equity_shock"),
                                   ("usd_return", "fx_shock")]:
        shock = scenarios[shock_key]
        impact = last_prices[asset_col] * shock
        rows.append({
            "scenario": f"{asset_col.replace('_return','')} {shock:+.0%}",
            "shock": shock,
            "impact": impact,
            "impact_pct": impact / last_prices[asset_col],
        })

    # Combined shock (both move together)
    combined_shock = scenarios["equity_shock"] + scenarios["fx_shock"]
    combined_impact = (last_prices["tedpix_return"] * scenarios["equity_shock"] +
                       last_prices["usd_return"] * scenarios["fx_shock"])
    total_base = last_prices.sum()
    rows.append({
        "scenario": "combined equity+fx shock",
        "shock": combined_shock,
        "impact": combined_impact,
        "impact_pct": combined_impact / total_base,
    })

    # Rate shock (interpreted as a shift in the USD rate proxy)
    rate_shock = scenarios["rate_shock"]
    rate_impact = last_prices["usd_return"] * rate_shock * 10  # scaled multiplier
    rows.append({
        "scenario": f"rate {rate_shock:+.1%}",
        "shock": rate_shock,
        "impact": rate_impact,
        "impact_pct": rate_impact / last_prices["usd_return"],
    })

    out = pd.DataFrame(rows)
    print("\n=== Stress Scenarios ===")
    print(out.to_string(index=False))

    # Plot
    fig, ax = plt.subplots(figsize=(9, 4))
    colors = ["#C44E52" if v < 0 else "#55A868" for v in out["impact"]]
    ax.barh(out["scenario"], out["impact_pct"], color=colors)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Impact (% of base value)")
    ax.set_title("Market risk stress scenarios")
    for i, v in enumerate(out["impact_pct"]):
        ax.text(v, i, f"{v:+.1%}", va="center", ha="left" if v >= 0 else "right",
                fontsize=9)
    plt.tight_layout()
    plt.savefig(paths["figures"] / "market_stress_scenarios.png", dpi=120)
    plt.close()

    out.to_csv(paths["processed"] / "market_stress.csv", index=False)
    print(f"\n[market] stress table saved to market_stress.csv")
    return out


if __name__ == "__main__":
    run_stress()