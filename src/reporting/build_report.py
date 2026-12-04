"""Assemble a single Markdown report from all pipeline outputs."""
from __future__ import annotations

from datetime import datetime

import pandas as pd

from src.common.config_loader import load_config, resolve_paths
from src.reporting.kpis import build_kpis
from src.reporting.portfolio_risk import analyze_portfolio


def _table(df: pd.DataFrame, float_format: str = "{:.3f}") -> str:
    """Render a DataFrame as a Markdown table without extra dependencies."""
    cols = list(df.columns)
    header = "| " + " | ".join(cols) + " |"
    sep = "|" + "|".join(["---"] * len(cols)) + "|"
    lines = [header, sep]
    for _, row in df.iterrows():
        cells = []
        for c in cols:
            v = row[c]
            if isinstance(v, float):
                cells.append(float_format.format(v))
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def build(cfg=None) -> str:
    cfg = cfg or load_config()
    paths = resolve_paths(cfg)

    kpis = build_kpis(cfg)
    portfolio = analyze_portfolio(cfg)

    pd_metrics = pd.read_csv(paths["processed"] / "pd_metrics.csv")
    el_by_purpose = pd.read_csv(paths["processed"] / "expected_loss_by_purpose.csv")
    liq = pd.read_csv(paths["processed"] / "liquidity_ratios.csv").iloc[0]
    liq_stress = pd.read_csv(paths["processed"] / "liquidity_stress.csv")
    mvar = pd.read_csv(paths["processed"] / "market_var.csv")
    mstress = pd.read_csv(paths["processed"] / "market_stress.csv")

    fig = paths["figures"]
    rel = lambda p: str(p.relative_to(paths["root"])).replace("\\", "/")

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M")

    md = []
    md.append("# Banking Credit & Liquidity Risk Analytics — Report\n")
    md.append(f"*Generated: {timestamp}*\n")

    md.append("## Executive summary\n")
    md.append(
        f"This report consolidates risk analytics across the bank's credit, "
        f"liquidity, and market portfolios. The credit portfolio contains "
        f"**{portfolio['n_loans']:,}** loans with total EAD of "
        f"**{portfolio['total_ead']:,.0f}** and expected loss of "
        f"**{portfolio['total_el']:,.0f}** "
        f"(EL rate {portfolio['total_el']/portfolio['total_ead']:.2%}). "
        f"Liquidity ratios stand at LCR **{liq['LCR']:.1%}** and "
        f"NSFR **{liq['NSFR']:.1%}**. "
        f"Under a severe run-off scenario, LCR drops to "
        f"**{liq_stress.loc[liq_stress['scenario']=='severe','LCR'].iloc[0]:.1%}**.\n"
    )

    md.append("## Key KPIs\n")
    md.append(_table(kpis))
    md.append("\n")

    # ---------- Credit ----------
    md.append("## 1. Credit risk\n")
    md.append("### Model performance\n")
    md.append(_table(pd_metrics))
    md.append("\n")
    md.append(f"![ROC curves]({rel(fig / 'credit_roc_curves.png')})\n")
    md.append(f"![KS curves]({rel(fig / 'credit_ks_curves.png')})\n")
    md.append("### Default drivers\n")
    md.append(f"![Default by score]({rel(fig / 'eda_default_by_score.png')})\n")
    md.append(f"![Default by purpose]({rel(fig / 'eda_default_by_purpose.png')})\n")
    md.append(f"![Correlation]({rel(fig / 'eda_correlation.png')})\n")
    md.append("### Expected loss by loan purpose\n")
    md.append(_table(el_by_purpose))
    md.append("\n")
    md.append(f"**Portfolio average PD:** {portfolio['avg_pd']:.2%}  \n")
    md.append(f"**Portfolio EL rate:** {portfolio['total_el']/portfolio['total_ead']:.2%}  \n")
    md.append(f"**Top-10% EAD concentration:** {portfolio['top10_ead_share']:.1%}\n")

    # ---------- Liquidity ----------
    md.append("## 2. Liquidity risk\n")
    md.append("### Ratio summary\n")
    md.append(f"- HQLA: {liq['hqla_total']:,.0f}\n")
    md.append(f"- 30-day net outflows: {liq['total_outflows']:,.0f}\n")
    md.append(f"- **LCR:** {liq['LCR']:.1%}\n")
    md.append(f"- ASF: {liq['ASF']:,.0f}\n")
    md.append(f"- RSF: {liq['RSF']:,.0f}\n")
    md.append(f"- **NSFR:** {liq['NSFR']:.1%}\n\n")
    md.append(f"![Deposit balance trend]({rel(fig / 'liquidity_balance_trend.png')})\n")
    md.append("### Stress sensitivity\n")
    md.append(_table(liq_stress))
    md.append("\n")
    md.append(f"![LCR stress]({rel(fig / 'liquidity_lcr_stress.png')})\n")

    # ---------- Market ----------
    md.append("## 3. Market risk\n")
    md.append("### Historical VaR and Expected Shortfall\n")
    md.append(_table(mvar))
    md.append("\n")
    md.append(f"![VaR distribution]({rel(fig / 'market_var_distribution.png')})\n")
    md.append("### Stress scenarios\n")
    md.append(_table(mstress))
    md.append("\n")
    md.append(f"![Stress scenarios]({rel(fig / 'market_stress_scenarios.png')})\n")

    # ---------- Recommendations ----------
    md.append("## 4. Management recommendations\n")
    md.append(
        "1. **Credit concentration** — The top 10% of exposures account for "
        f"{portfolio['top10_ead_share']:.1%} of total EAD. Reducing this "
        "concentration (e.g., tighter caps on large loans) would materially "
        "lower idiosyncratic default risk.\n"
    )
    worst_purpose = el_by_purpose.iloc[0]
    md.append(
        f"2. **High-risk segments** — `{worst_purpose['loan_purpose']}` has the "
        f"highest expected-loss contribution at {worst_purpose['el_rate']:.2%} "
        "of EAD. Re-pricing or stricter underwriting in this segment is advised.\n"
    )
    sev = liq_stress.loc[liq_stress['scenario']=='severe','LCR'].iloc[0]
    md.append(
        f"3. **Liquidity buffer** — Under severe run-off, LCR falls to "
        f"{sev:.1%}. Strengthening the HQLA buffer by ~{(1-sev):.0%} of "
        "current outflows would keep the ratio above the 100% floor.\n"
    )
    worst_stress = mstress.loc[mstress['impact_pct'].idxmin()]
    md.append(
        f"4. **Market shocks** — The worst scenario (`{worst_stress['scenario']}`) "
        f"produces a {worst_stress['impact_pct']:.1%} impact. A hedging program "
        "on FX exposure is recommended.\n"
    )
    md.append(
        "5. **Model governance** — Recalibrate PD models quarterly and monitor "
        "KS and AUC drift. Any KS below 0.25 should trigger a review.\n"
    )

    out_path = paths["reports"] / "final_report.md"
    out_path.write_text("\n".join(md), encoding="utf-8")
    print(f"\n[report] wrote {out_path}")
    return str(out_path)


if __name__ == "__main__":
    build()