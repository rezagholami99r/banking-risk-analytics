"""Traceable credit validation report and management case."""
from __future__ import annotations
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
from src.reporting.build_report import _table,_save,credit_chart,BLUE,TEAL,ORANGE,INK


def diagnostics_plot(diag,out:Path):
    fig,ax=plt.subplots(2,2,figsize=(11,8))
    vi=diag["vintages"]
    ax[0,0].plot(vi.vintage,vi.observed_event_rate,"o-",label="Observed event rate",color=ORANGE)
    ax[0,0].plot(vi.vintage,vi.mean_probability,"o-",label="Mean probability",color=BLUE)
    ax[0,0].yaxis.set_major_formatter(PercentFormatter(1,decimals=1))
    ax[0,0].set(title="Outcome and score by origination vintage",ylabel="Event rate / probability")
    ax[0,0].tick_params(axis="x",rotation=25);ax[0,0].legend(fontsize=8)
    ax[0,1].bar(vi.vintage,vi.PSI_vs_selection,color=TEAL)
    ax[0,1].set(title="Score distribution shift",ylabel="PSI vs selection")
    ax[0,1].tick_params(axis="x",rotation=25)
    imp=diag["importance"].sort_values("mean_AUC_drop")
    ax[1,0].barh(imp.feature.str.replace("_"," ").str.title(),imp.mean_AUC_drop,
                 xerr=imp.std_AUC_drop,color=BLUE,alpha=.85,capsize=3)
    ax[1,0].axvline(0,color=INK,lw=.8);ax[1,0].set(title="Global permutation importance",xlabel="AUC drop ± repeat SD")
    pol=diag["policies"]
    for row,color in zip(pol.itertuples(),[ORANGE,BLUE,TEAL,"#765B9C"]):
        ax[1,1].scatter(row.eligible_share,row.outcome_based_contribution_proxy_USD/1e6,s=70,label=row.policy.replace("_"," "),color=color)
    ax[1,1].axhline(0,color=INK,lw=.8)
    ax[1,1].xaxis.set_major_formatter(PercentFormatter(1,decimals=0))
    ax[1,1].set(title="Retrospective policy trade-offs",xlabel="Eligible share of holdout",ylabel="Contribution proxy (USD m)")
    ax[1,1].legend(fontsize=7)
    fig.suptitle("CREDIT VALIDATION | time stability, explanation and decision economics",fontweight="bold")
    _save(fig,out/"diagnostics.png")


def reference_baseline(cohorts, champion_brier:float)->str:
    p0=float(cohorts.loc[cohorts.split=="train","observed_rate"].iloc[0])
    outcome=float(cohorts.loc[cohorts.split=="test","observed_rate"].iloc[0])
    brier=outcome*(1-p0)**2+(1-outcome)*p0**2
    skill=1-champion_brier/brier if brier>0 else np.nan
    return (f"**No-skill probability reference:** a constant predicted probability equal to the training event rate "
            f"({p0:.2%}) has holdout Brier {brier:.3f}. Champion Brier skill relative to that reference is {skill:+.1%}. "
            "This is a fixed prior-rate benchmark, not a production acceptance criterion.")


def validation_interpretation(actual, intervals)->str:
    gap=float(actual.mean_probability-actual.observed_rate)
    ci=intervals.loc[intervals.metric=="mean_probability_minus_event_rate"].iloc[0]
    return (f"**Interpretation:** discrimination and calibration are separate. AUC {actual.AUC:.3f} "
            f"should not be treated as sufficient evidence for lending approval. Mean probability differs from observed outcomes "
            f"by {gap*100:+.2f} percentage points (conditional month-bootstrap interval "
            f"{ci.lower_95*100:+.2f} to {ci.upper_95*100:+.2f} pp). "
            "Treat the model as a research challenger; require independent validation and improvement before any operational use.")


def build_validation_report(credit, diag, meta, out:Path):
    figures=out/"figures";figures.mkdir(exist_ok=True)
    diagnostics_plot(diag,figures);credit_chart(credit,figures)
    score=credit["score"];model=credit["champion"];method=credit["champion_calibration"]
    actual=credit["metrics"].query("model == @model and calibration == @method").iloc[0]
    base=diag["policies"].query("policy == 'approve_all'").iloc[0]
    candidate=diag["policies"].query("policy == 'selection_value_max'").iloc[0]
    delta=candidate.outcome_based_contribution_proxy_USD-base.outcome_based_contribution_proxy_USD
    margin=diag["policy_assumptions"]["margin_assumption"];lgd=diag["policy_assumptions"]["LGD_assumption"]
    source=meta["credit"]["source"]
    snapshot=meta["credit"].get("observation_cutoff","not applicable")
    p=diag["bootstrap"]
    lines=[
        "# Credit portfolio validation | Risk committee case",
        "**Research case only. Not a production score, accepted lending policy, accounting reserve or regulatory model.**",
        "## 1 | Decision and evidence",
        f"**Data:** {source}; {meta['credit']['retained_rows']:,} eligible originations. Target: {meta['credit']['target']}. Snapshot cut: {snapshot}. Currency: USD.",
        f"**Decision under review:** can an origination event model distinguish risks, produce reasonably calibrated probabilities and support a transparent exposure-screening scenario?",
        f"**Model:** {model} with {method} calibration. Selected on a dedicated pre-holdout cohort. On {len(score):,} later holdout originations: AUC {actual.AUC:.3f}, KS {actual.KS:.3f}, Brier {actual.Brier:.3f}, average prediction {actual.mean_probability:.2%} versus observed {actual.observed_rate:.2%}.",
        reference_baseline(credit["splits"],float(actual.Brier)),
        validation_interpretation(actual,diag["intervals"]),
        f"Holdout notional: USD {score.EAD_proxy.sum():,.0f}; expected loss proxy rate {score.EL_proxy.sum()/score.EAD_proxy.sum():.2%} at assumed {lgd:.0%} LGD.",
        f"**Policy decision scenario:** relative to screening no exposures out, the cutoff fixed on the selection cohort ({candidate.fixed_cutoff:.3f}) retains {candidate.eligible_share:.1%} of holdout originations. Their observed event rate is {candidate.observed_event_rate:.2%} (overall holdout {base.observed_event_rate:.2%}). The outcome-based contribution proxy changes by USD {delta:,.0f} under the hypothetical economics below. This is not a realized saving or causal recommendation.",
        "**Decision gates:** use this as a basis for challenger analysis; do not deploy until the target is matched to the business horizon, exposure/recovery inputs are verified, rejected-applicant bias and compliance are addressed, and an independent reviewer approves calibration, stability, fairness and operational controls.",
        "## 2 | Data provenance and evaluation design",
        "Data source and observation assumptions are recorded in [manifest.json](manifest.json).",
        meta["credit"].get("limitations",""),
        "Snapshot basis: "+meta["credit"].get("snapshot_basis","not applicable")+".",
        _table(credit["splits"],{"observed_rate":"{:.2%}"}),
        "### All candidates on the untouched final holdout",
        _table(credit["metrics"]),
        "Champion was decided by selection-cohort Brier score, with AUC as tiebreaker; all final holdout results are disclosed but not used for retuning.",
        "![Out-of-time credit diagnostics](figures/credit.png)",
        "## 3 | Uncertainty and through-time stability",
        f"95% percentile bootstrap intervals conditional on the fitted model, resampling {p['holdout_month_clusters']} origination month clusters ({p['bootstrap_valid_replicates']} valid repetitions). This does not account for training/model-selection uncertainty; a small number of time clusters limits precision.",
        _table(diag["intervals"],{"point":"{:.4f}","lower_95":"{:.4f}","upper_95":"{:.4f}"}),
        "Quarterly score distribution PSI uses fixed bins derived solely from the selection cohort. PSI is descriptive, not an automatic model rejection threshold. AUC is unavailable when only one event class is present.",
        _table(diag["vintages"],{"observed_event_rate":"{:.2%}","mean_probability":"{:.2%}","calibration_gap":"{:+.2%}","Brier":"{:.4f}","PSI_vs_selection":"{:.4f}"}),
        "## 4 | Explainability",
        "Permutation importance shuffles one original feature at a time through the fixed preprocessing/model/calibrator pipeline. AUC loss measures predictive dependence on that feature; correlated predictors may substitute for each other. Repeat SD is not a causal uncertainty interval. No individual applicant reason codes are produced.",
        _table(diag["importance"]),
        "## 5 | Screening economics and risk trade-offs",
        f"Illustrative non-event net contribution {margin:.0%} of origination notional; event loss {lgd:.0%}. The break-even probability follows margin / (margin + LGD). A second threshold maximizes the retrospective proxy on the separate selection cohort only. No rejected applicants, funding costs, time discounting, regulatory capital or observed profit are modeled.",
        _table(diag["policies"],{"eligible_share":"{:.1%}","observed_event_rate":"{:.2%}","eligible_EAD_USD":"{:,.0f}","modeled_loss_proxy_USD":"{:,.0f}","expected_contribution_proxy_USD":"{:,.0f}","outcome_based_contribution_proxy_USD":"{:,.0f}"}),
        "![Stability, global explanation and screening economics](figures/diagnostics.png)",
        "## 6 | Model governance follow-through",
        "1. Validate event definition and availability at the decision date; assemble point-in-time cohorts and documented maturity/censoring policy.",
        "2. Investigate calibration gaps by vintage / product with uncertainty. Establish monitoring frequency, drift triggers and ownership before deployment.",
        "3. Challenge feature stability, correlated-feature effects, population representativeness and regulatory/fair-lending constraints. Model discrimination is not enough.",
        "4. Run shadow policy and independent validation on newly available data with actual margin, recoveries, exposure at default and decision alternatives before approving a production rule.",
        "Aggregate CSV evidence is included with this report. Source rows, predictions and fitted models are not distributed."
    ]
    text="\n\n".join(lines)+"\n"
    (out/"validation_report.md").write_text(text,encoding="utf-8")
    return text
