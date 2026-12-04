"""Aggregate key risk KPIs across credit, liquidity, and market risk.

Outputs a single tidy table consumed by build_report.py.
"""
from __future__ import annotations

import pandas as pd

from src.common.config_loader import load_config, resolve_paths


def build_kpis(cfg=None) -> pd.DataFrame:
    cfg = cfg or load_config()
    paths = resolve_paths(cfg)

    rows = []

    # --- Credit ---
    metrics = pd.read_csv(paths["processed"] / "pd_metrics.csv")
    best = metrics.iloc[0]
    el = pd.read_csv(paths["processed"] / "expected_loss_by_purpose.csv")
    credit = pd.read_parquet(paths["processed"] / "credit_clean.parquet")
    preds = pd.read_parquet(paths["processed"] / "pd_test_predictions.parquet")
    proba_cols = [c for c in preds.columns if c.startswith("proba_")]
    best_col = f"proba_{best['model']}"

    rows += [
        {"area": "Credit", "kpi": "Portfolio size (loans)", "value": f"{len(credit):,}"},
        {"area": "Credit", "kpi": "Observed default rate", "value": f"{credit['default_flag'].mean():.2%}"},
        {"area": "Credit", "kpi": "Best model", "value": str(best["model"])},
        {"area": "Credit", "kpi": "Best AUC", "value": f"{best['AUC']:.3f}"},
        {"area": "Credit", "kpi": "Best KS", "value": f"{best['KS']:.3f}"},
        {"area": "Credit", "kpi": "Avg predicted PD", "value": f"{preds[best_col].mean():.2%}"},
        {"area": "Credit", "kpi": "Total EAD", "value": f"{el['total_ead'].sum():,.0f}"},
        {"area": "Credit", "kpi": "Total Expected Loss", "value": f"{el['total_el'].sum():,.0f}"},
        {"area": "Credit", "kpi": "Portfolio EL rate",
         "value": f"{el['total_el'].sum() / el['total_ead'].sum():.2%}"},
    ]

    # --- Liquidity ---
    liq = pd.read_csv(paths["processed"] / "liquidity_ratios.csv").iloc[0]
    stress = pd.read_csv(paths["processed"] / "liquidity_stress.csv")
    rows += [
        {"area": "Liquidity", "kpi": "LCR", "value": f"{liq['LCR']:.1%}"},
        {"area": "Liquidity", "kpi": "NSFR", "value": f"{liq['NSFR']:.1%}"},
        {"area": "Liquidity", "kpi": "HQLA buffer", "value": f"{liq['hqla_total']:,.0f}"},
        {"area": "Liquidity", "kpi": "30-day net outflows", "value": f"{liq['total_outflows']:,.0f}"},
        {"area": "Liquidity", "kpi": "Severe-stress LCR",
         "value": f"{stress.loc[stress['scenario']=='severe','LCR'].iloc[0]:.1%}"},
    ]

    # --- Market ---
    mv = pd.read_csv(paths["processed"] / "market_var.csv")
    ms = pd.read_csv(paths["processed"] / "market_stress.csv")
    for _, r in mv.iterrows():
        rows.append({"area": "Market",
                     "kpi": f"VaR {r['confidence']:.0%} — {r['asset']}",
                     "value": f"{r['VaR']:.2%}"})
    worst = ms.loc[ms["impact_pct"].idxmin()]
    rows.append({"area": "Market", "kpi": "Worst stress scenario",
                 "value": f"{worst['scenario']} ({worst['impact_pct']:.1%})"})

    kpis = pd.DataFrame(rows)
    kpis.to_csv(paths["processed"] / "kpis.csv", index=False)

    print("\n=== Key KPIs ===")
    print(kpis.to_string(index=False))
    return kpis


if __name__ == "__main__":
    build_kpis()