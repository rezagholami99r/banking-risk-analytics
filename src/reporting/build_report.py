"""Generate traceable management report and charts; no hard-coded model KPIs."""
from __future__ import annotations
from pathlib import Path
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import roc_curve

BLUE="#145D90"; TEAL="#12857C"; ORANGE="#DB7B36"; INK="#172D43"
plt.rcParams.update({"font.size":10,"axes.spines.top":False,
    "axes.spines.right":False,"axes.labelcolor":INK,"text.color":INK,
    "axes.titlecolor":INK,"figure.facecolor":"white","axes.facecolor":"white",
    "grid.alpha":.25,"savefig.bbox":"tight"})


def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path,dpi=145)
    plt.close(fig)


def _table(frame:pd.DataFrame, formats:dict|None=None):
    formats=formats or {}
    cols=list(frame.columns)
    lines=["| "+" | ".join(cols)+" |","|"+"|".join("---" for _ in cols)+"|"]
    for row in frame.itertuples(index=False,name=None):
        cells=[]
        for col,v in zip(cols,row):
            if col in formats:
                s=formats[col].format(v)
            elif isinstance(v,(float,np.floating)):
                s=f"{v:,.3f}"
            else:
                s=str(v)
            cells.append(s.replace("|","\\|"))
        lines.append("| "+" | ".join(cells)+" |")
    return "\n".join(lines)


def credit_chart(credit, out):
    fig,axes=plt.subplots(1,3,figsize=(13,4))
    y=credit["score"].default_flag
    for (model,p),color in zip(credit["test_probabilities"].items(),[BLUE,TEAL,ORANGE,"#765B9C"]):
        fpr,tpr,_=roc_curve(y,p)
        chosen=credit["selection"].query("model == @model").iloc[0].calibration
        metric=credit["metrics"].query("model == @model and calibration == @chosen").iloc[0]
        axes[0].plot(fpr,tpr,label=f"{model} ({metric.AUC:.3f})",color=color)
        obs,pred=calibration_curve(y,p,n_bins=8,strategy="quantile")
        axes[1].plot(pred,obs,"o-",label=model,color=color,markersize=4)
    for ax in axes[:2]:
        ax.plot([0,1],[0,1],"--",color="#AAB5C0",lw=1)
        ax.set_xlim(0,1);ax.set_ylim(0,1);ax.legend(fontsize=7,loc="lower right")
    axes[0].set(title="Out-of-time ROC",xlabel="False positive rate",ylabel="True positive rate")
    axes[1].set(title="Probability reliability",xlabel="Mean predicted probability",ylabel="Observed event rate")
    seg=credit["segments"].sort_values("EL_rate")
    axes[2].barh(seg.loan_purpose.fillna("UNKNOWN").str.replace("_"," ").str.title(),seg.EL_rate,color=TEAL)
    axes[2].xaxis.set_major_formatter(PercentFormatter(1))
    axes[2].set(title="Loss proxy / exposure",xlabel="Expected loss proxy rate")
    fig.suptitle("CREDIT | independent holdout and exposure-level economics",fontweight="bold")
    _save(fig,out/"credit.png")


def liquidity_chart(liq,out):
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    s=liq["scenarios"]
    axes[0].bar(s.scenario,s.LCR,color=[TEAL if v>=1 else ORANGE for v in s.LCR])
    axes[0].axhline(1,color=INK,ls="--",lw=1,label="Illustrative 100% benchmark")
    axes[0].yaxis.set_major_formatter(PercentFormatter(1))
    axes[0].set(title="LCR under runoff stress",ylabel="Coverage ratio");axes[0].legend(fontsize=8)
    h=liq["history"].pivot(index="month",columns="segment",values="closing_IRR")/1e9
    h.columns=h.columns.str.replace("_"," ").str.title()
    h.plot(ax=axes[1],color=[BLUE,TEAL,ORANGE],marker=".",linewidth=1.5)
    axes[1].set(title="Reconciled monthly deposit stocks",ylabel="IRR billions",xlabel="")
    axes[1].tick_params(axis="x",rotation=35);axes[1].legend(fontsize=7)
    fig.suptitle("LIQUIDITY | independently simulated IRR balance sheet",fontweight="bold")
    _save(fig,out/"liquidity.png")


def market_chart(market,out):
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    c=market["backtest"].confidence.max()
    bt=market["backtest"].query("confidence == @c")
    axes[0].plot(bt.date,bt.realized_loss_IRR/1e6,color="#91A6B7",lw=.75,label="Realized loss")
    axes[0].plot(bt.date,bt.forecast_VaR_IRR/1e6,color=ORANGE,lw=1,label=f"Rolling {c:.0%} VaR")
    exc=bt.loc[bt.exception]
    axes[0].scatter(exc.date,exc.realized_loss_IRR/1e6,color="#AA263A",s=12,label="Exception")
    axes[0].set(title="Historical forecast check",ylabel="IRR millions");axes[0].legend(fontsize=7)
    locator=mdates.AutoDateLocator(minticks=3,maxticks=6)
    axes[0].xaxis.set_major_locator(locator)
    axes[0].xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
    s=market["stress"].sort_values("pnl_pct")
    axes[1].barh(s.scenario.str.replace("_"," ").str.title(),s.pnl_pct,color=[ORANGE if v<0 else TEAL for v in s.pnl_pct])
    axes[1].xaxis.set_major_formatter(PercentFormatter(1))
    axes[1].set(title="Position-weighted stress P&L",xlabel="Share of portfolio notional")
    fig.suptitle("MARKET | synthetic equity / FX positions",fontweight="bold")
    _save(fig,out/"market.png")


def build_report(credit,liq,market,meta,out:Path):
    charts=out/"figures";charts.mkdir(exist_ok=True)
    credit_chart(credit,charts);liquidity_chart(liq,charts);market_chart(market,charts)
    scored=credit["score"];model=credit["champion"]
    method=credit["champion_calibration"]
    champion=credit["metrics"].query("model == @model and calibration == @method").iloc[0]
    base=liq["scenarios"].iloc[0];severe=liq["scenarios"].iloc[-1]
    worst=market["stress"].sort_values("pnl_pct").iloc[0]
    el=scored.EL_proxy.sum();ead=scored.EAD_proxy.sum()
    selected=credit["selection"].iloc[0]
    text=[
        "# Banking Risk Analytics | Management report",
        "**Illustrative research portfolio, not a bank risk report or investment recommendation.**",
        "Credit source: "+meta["credit"]["source"]+". Target: "+meta["credit"]["target"]+". Credit monetary values are in USD. Liquidity and market are independent IRR scenarios; never aggregate currencies or business units.",
        "Market observations: "+market["source"]+". Liquidity inputs: synthetic IRR stock-flow scenario.",
        "## Executive decision brief",
        f"- Credit: {model} ({method}) selected on the separate selection cohort (Brier {selected.Brier:.3f}); untouched test AUC {champion.AUC:.3f}, KS {champion.KS:.3f}, Brier {champion.Brier:.3f}. The holdout has {len(scored):,} originations and USD {ead:,.0f} notional; under the assumed LGD, the modeled loss proxy is {el/ead:.2%} of notional. Investigate exposure-weighted segment differences before revising underwriting.",
        f"- Liquidity: base LCR {base.LCR:.1%}; severe-runoff LCR {severe.LCR:.1%}, with modeled HQLA shortfall of IRR {severe.HQLA_shortfall/1e9:,.2f}bn against the illustrative 100% benchmark. NSFR {base.NSFR:.1%} under stated factors. Assess funding mix and buffer actions against the scenario, not a regulatory compliance claim.",
        f"- Market: worst of the defined shocks is {worst.scenario} ({worst.pnl_pct:.1%} of long notional). Review position limits and realistic hedging costs; no hedge is prescribed.",
        "## 1 | Credit: origination and loss analytics",
        _table(credit["splits"],{"observed_rate":"{:.2%}"}),
        "### Untouched out-of-time model results (raw and calibrated)",
        _table(credit["metrics"]),
        "![Holdout ROC, calibration and segment loss](figures/credit.png)",
        "### Exposure concentration and loss proxy",
        f"Top decile of loan exposures represents {credit['concentration']:.1%} of holdout notional. Different customers have their own estimated probability. LGD and EAD are assumptions, not estimated recovery or current exposure balances.",
        _table(credit["segments"],{"EAD":"{:,.0f}","EL":"{:,.0f}","EL_rate":"{:.2%}","mean_PD":"{:.2%}","observed_rate":"{:.2%}"}),
        "### Risk bands and illustrative policy trade-offs",
        _table(credit["bands"],{"mean_probability":"{:.2%}","observed_rate":"{:.2%}","EAD":"{:,.0f}","EL":"{:,.0f}"}),
        "Thresholds are fixed from selection-cohort probability quantiles; outcomes below are measured on the holdout, not recommended lending policies.",
        _table(credit["decision_scenarios"],{"eligible_share":"{:.1%}","observed_event_rate_eligible":"{:.2%}","eligible_EAD":"{:,.0f}"}),
        "LGD sensitivity (USD loss proxy):",
        _table(credit["stress"],{"LGD_assumption":"{:.0%}","EL_proxy":"{:,.0f}"}),
        "## 2 | Liquidity: stock-flow and funding stress",
        _table(liq["scenarios"][["scenario","LCR","NSFR","net_outflows","HQLA_shortfall"]],
             {"LCR":"{:.1%}","NSFR":"{:.1%}","net_outflows":"{:,.0f}","HQLA_shortfall":"{:,.0f}"}),
        "![Liquidity stress and funding stock](figures/liquidity.png)",
        "LCR uses assumed eligible assets with a Level 2A haircut and cap, and capped eligible inflows. NSFR uses explicit asset/funding categories on a reconciled synthetic balance sheet. The 100% comparison is illustrative; eligibility, jurisdictional factors and actual positions are not validated.",
        "## 3 | Market: position-weighted historical simulation",
        _table(market["var"],{"confidence":"{:.0%}","VaR_IRR":"{:,.0f}","ES_IRR":"{:,.0f}","VaR_pct":"{:.2%}","ES_pct":"{:.2%}"}),
        _table(market["backtest_summary"],{"confidence":"{:.0%}","observed_exception_rate":"{:.2%}","expected_exception_rate":"{:.2%}"}),
        "![VaR exception review and stress P&L](figures/market.png)",
        "Rolling forecasts use prior information only; exception counts are descriptive, not a regulatory model validation. FX is quoted as IRR per foreign-currency unit. Interest-rate risk is out of scope without instrument cash flows and durations.",
        "## 4 | Controls, assumptions and next decisions",
        "- Independent time cohorts and a separate calibration cohort; model selection does not access the test cohort.",
        "- SQL independently reconciles loss/exposure totals. Credit metrics and three data domains are reproducible from the run inputs.",
        "- Real-credit mode excludes unresolved loans and uses terminal charge-off, not 12-month default; it cannot support Basel IRB or IFRS 9 claims. Synthetic outcomes are generated by explicit assumptions.",
        "- Model monitoring should track calibration, discrimination, missingness, cohort mix and selection drift. Set action thresholds using observed uncertainty and governance, not fixed arbitrary KS cutoffs.",
        "- No production underwriting decision, capital calculation, customer ranking or regulatory submission should rely on these demonstrations.",
        "For methodology see the repository's docs/methodology.md. Run-level provenance: manifest.json."
    ]
    report="\n\n".join(text)+"\n"
    (out/"final_report.md").write_text(report,encoding="utf-8")
    return report
