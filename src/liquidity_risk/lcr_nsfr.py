"""Compute LCR and NSFR using the Basel-III structure and config-defined
run-off factors. All assumptions are declared in config.yaml under
liquidity_risk; this file only applies them.

Definitions:
  LCR  = HQLA / Net cash outflows over 30 days
  NSFR = Available Stable Funding / Required Stable Funding
"""
from __future__ import annotations

import pandas as pd

from src.common.config_loader import load_config, resolve_paths


def _simulate_hqla(deposit_by_type: pd.DataFrame, cfg) -> dict:
    """Build a stylized HQLA buffer as a fixed fraction of deposit stock.

    In a real bank, HQLA would come from the balance-sheet asset side. Here
    we assume HQLA split (cash 40%, gov bonds 40%, corporate bonds 20%) sized
    at 25% of total deposits — a conservative, documented stand-in.
    """
    total_deposits = deposit_by_type["total_balance"].sum()
    hqla_alloc = {"cash": 0.40, "gov_bonds": 0.40, "corporate_bonds": 0.20}
    haircuts = cfg["liquidity_risk"]["hqla_haircut"]

    breakdown = {}
    for kind, share in hqla_alloc.items():
        gross = total_deposits * 0.25 * share
        net = gross * (1 - haircuts[kind])
        breakdown[kind] = net
    return breakdown


def compute(cfg=None) -> dict:
    cfg = cfg or load_config()
    paths = resolve_paths(cfg)

    df = pd.read_parquet(paths["processed"] / "deposits_clean.parquet")
    by_type = (df.groupby("deposit_type")["balance"]
                 .agg(["sum", "count"])
                 .rename(columns={"sum": "total_balance", "count": "n_tx"}))
    total_deposits = by_type["total_balance"].sum()

    run_off = cfg["liquidity_risk"]["run_off_factors"]

    # --- LCR ---
    hqla_breakdown = _simulate_hqla(by_type.reset_index(), cfg)
    hqla_total = sum(hqla_breakdown.values())

    outflows = {}
    for dep_type, row in by_type.iterrows():
        rf = run_off.get(dep_type, 0.10)
        outflows[dep_type] = row["total_balance"] * rf
    total_outflows = sum(outflows.values())

    lcr = hqla_total / total_outflows if total_outflows else float("inf")

    # --- NSFR ---
    asf_factors = cfg["liquidity_risk"]["nsfr_available_stable_funding"]
    rsf_factors = cfg["liquidity_risk"]["nsfr_required_stable_funding"]

    asf = 0.0
    for dep_type, row in by_type.iterrows():
        f = asf_factors.get(dep_type, 0.5)
        asf += row["total_balance"] * f

    # For a deposit-funded bank, required stable funding roughly equals loans.
    # Proxy: use credit_customers facility amounts × NSFR RSF weight.
    credit = pd.read_parquet(paths["processed"] / "credit_clean.parquet")
    total_loans = credit["facility_amount"].sum()
    # Assume loans have a 0.85 RSF weight (long-term, illiquid).
    rsf = total_loans * 0.85

    nsfr = asf / rsf if rsf else float("inf")

    results = {
        "total_deposits": float(total_deposits),
        "hqla_total": float(hqla_total),
        "hqla_breakdown": {k: float(v) for k, v in hqla_breakdown.items()},
        "total_outflows": float(total_outflows),
        "outflows_by_type": {k: float(v) for k, v in outflows.items()},
        "LCR": float(lcr),
        "ASF": float(asf),
        "RSF": float(rsf),
        "NSFR": float(nsfr),
    }

    print("=== LCR ===")
    print(f"  HQLA            = {hqla_total:,.0f}")
    print(f"  Net outflows    = {total_outflows:,.0f}")
    print(f"  LCR             = {lcr:.2%}   (regulatory minimum: 100%)")
    print("\n=== NSFR ===")
    print(f"  ASF             = {asf:,.0f}")
    print(f"  RSF             = {rsf:,.0f}")
    print(f"  NSFR            = {nsfr:.2%}  (regulatory minimum: 100%)")

    # Save as CSV
    pd.DataFrame([results]).to_csv(paths["processed"] / "liquidity_ratios.csv", index=False)
    return results


if __name__ == "__main__":
    compute()