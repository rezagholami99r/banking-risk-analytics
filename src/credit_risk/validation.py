"""Independent holdout diagnostics and illustrative decision economics.

Neither bootstrap summaries nor permutation importance are model-selection inputs.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, brier_score_loss
from src.ingestion.credit_loader import FEATURES,TARGET
from src.credit_risk.model import apply_calibration


def _predict(fitted, frame):
    model, calibrator, method=fitted
    raw=model.predict_proba(frame[FEATURES])[:,1]
    return np.clip(apply_calibration(raw,method,calibrator),0,1)


def month_bootstrap(scored:pd.DataFrame, seed:int, replicates:int=250) -> tuple[pd.DataFrame,dict]:
    """Resample whole origination months; conditional on the fitted model."""
    rng=np.random.default_rng(seed)
    y=scored[TARGET].to_numpy();p=scored.PD_proxy.to_numpy()
    month=scored.issue_date.dt.to_period("M").astype(str).to_numpy()
    groups=[np.flatnonzero(month==m) for m in np.unique(month)]
    n=len(groups);samples=[]
    if n<3:
        raise ValueError("At least three holdout months required")
    for _ in range(replicates):
        idx=np.concatenate([groups[i] for i in rng.integers(0,n,n)])
        if len(np.unique(y[idx]))<2:
            continue
        samples.append([roc_auc_score(y[idx],p[idx]),brier_score_loss(y[idx],p[idx]),
                        float(np.average(p[idx]-y[idx])),
                        float(scored.EL_proxy.to_numpy()[idx].sum()/scored.EAD_proxy.to_numpy()[idx].sum())])
    if len(samples)<20:
        raise ValueError("Too few valid bootstrap replicates")
    arr=np.array(samples)
    base=[roc_auc_score(y,p),brier_score_loss(y,p),float(np.mean(p-y)),float(scored.EL_proxy.sum()/scored.EAD_proxy.sum())]
    ci=pd.DataFrame({"metric":["AUC","Brier","mean_probability_minus_event_rate","EL_proxy_rate"],"point":base,
                    "lower_95":np.quantile(arr,.025,axis=0),"upper_95":np.quantile(arr,.975,axis=0)})
    return ci,{"bootstrap_valid_replicates":len(samples),"holdout_month_clusters":n,
               "interpretation":"Conditional on fixed fitted model; resampled origination months, not training/model-selection uncertainty; few clusters imply unstable intervals"}


def _score_edges(ref):
    q=np.unique(np.quantile(np.asarray(ref),np.arange(.1,1,.1)))
    # Ignore redundant edges outside [0,1]; all observations map to exactly one bin.
    interior=q[(q>np.min(ref))&(q<np.max(ref))]
    if len(interior)<2:
        interior=np.linspace(0,1,11)[1:-1]
    return np.r_[-np.inf,interior,np.inf]


def population_stability(reference, observed, edges=None):
    """Fixed reference quantile bins; descriptive PSI with epsilon smoothing."""
    ref=np.asarray(reference,float);obs=np.asarray(observed,float)
    if not len(ref) or not len(obs) or not np.isfinite(ref).all() or not np.isfinite(obs).all():
        raise ValueError("PSI requires two finite, nonempty distributions")
    edges=_score_edges(ref) if edges is None else edges
    a=np.histogram(ref,bins=edges)[0].astype(float)+.5
    b=np.histogram(obs,bins=edges)[0].astype(float)+.5
    a/=a.sum();b/=b.sum()
    return float(np.sum((b-a)*np.log(b/a)))


def stability_by_vintage(scored,reference):
    result=[];edges=_score_edges(reference)
    for quarter,group in scored.groupby(scored.issue_date.dt.to_period("Q")):
        y=group[TARGET];p=group.PD_proxy
        result.append({"vintage":str(quarter),"loans":len(group),"observed_event_rate":float(y.mean()),
                       "mean_probability":float(p.mean()),"calibration_gap":float(p.mean()-y.mean()),
                       "AUC":float(roc_auc_score(y,p)) if y.nunique()>1 else np.nan,
                       "Brier":float(brier_score_loss(y,p)),
                       "PSI_vs_selection":population_stability(reference,p,edges)})
    return pd.DataFrame(result)


def grouped_permutation(fitted,scored,seed:int,repeats:int=5,max_rows:int=10000):
    """Raw-feature permutation: display only aggregate AUC drops, never borrower records."""
    rng=np.random.default_rng(seed)
    frame=scored.sample(n=min(max_rows,len(scored)),random_state=seed).copy()
    y=frame[TARGET]
    base=roc_auc_score(y,_predict(fitted,frame))
    rows=[]
    for feature in FEATURES:
        values=frame[feature].to_numpy(copy=True);drops=[]
        for _ in range(repeats):
            shuffled=frame.copy();shuffled[feature]=rng.permutation(values)
            drops.append(base-roc_auc_score(y,_predict(fitted,shuffled)))
        rows.append({"feature":feature,"mean_AUC_drop":float(np.mean(drops)),"std_AUC_drop":float(np.std(drops,ddof=1)),
                     "holdout_rows":len(frame),"repeats":repeats})
    return pd.DataFrame(rows).sort_values("mean_AUC_drop",ascending=False)


def policy_scenarios(credit, margin:float=.12, lgd:float=.45):
    """Illustrative economic screening; selection cohort fixes policies.

    Non-event net contribution = margin × origination amount; event contribution
    = -LGD × origination amount. No rejected-applicant data, actual profit or cash-flow timing.
    """
    if not 0<margin<1 or not 0<lgd<=1:
        raise ValueError("Margin and LGD must be positive fractions")
    selection=credit["split_data"]["selection"].copy()
    p=_predict(credit["fitted"],selection)
    amt=selection.facility_amount.to_numpy(); y=selection[TARGET].to_numpy()
    cutoff=float(margin/(margin+lgd))
    # Consider threshold grid, including no lending/approve all. Choose using selection only.
    thresholds=np.unique(np.r_[-1.0, np.quantile(p,np.linspace(0,1,51)),1.0,cutoff])
    selection_value=np.array([np.sum(amt[p<=t]*(np.where(y[p<=t]==1,-lgd,margin))) for t in thresholds])
    tuned=float(thresholds[int(selection_value.argmax())])
    hold=credit["score"];score=hold.PD_proxy.to_numpy();ead=hold.EAD_proxy.to_numpy();y=hold[TARGET].to_numpy()
    rows=[]
    for policy,t in [("approve_all",1.0),("economic_break_even",cutoff),("selection_value_max",tuned),("approve_none",-1.0)]:
        keep=score<=t
        accepted=float(ead[keep].sum()); n=int(keep.sum())
        realized=float(np.sum(ead[keep]*np.where(y[keep]==1,-lgd,margin)))
        expected=float(np.sum(ead[keep]*(margin*(1-score[keep])-lgd*score[keep])))
        rows.append({"policy":policy,"fixed_cutoff":t,"holdout_originations":len(hold),"eligible_loans":n,
                     "eligible_share":n/len(hold),"eligible_EAD_USD":accepted,
                     "modeled_loss_proxy_USD":float(np.sum(ead[keep]*lgd*score[keep])),
                     "observed_event_rate":float(y[keep].mean()) if n else np.nan,
                     "expected_contribution_proxy_USD":expected,"outcome_based_contribution_proxy_USD":realized})
    return pd.DataFrame(rows),{"margin_assumption":margin,"LGD_assumption":lgd,
                 "threshold_selected_on_selection_cohort":tuned,"economic_break_even":cutoff,
                 "limitation":"Retrospective accepted-only exposure screen. Not observed profit, optimal approval policy, or causal savings; ignores timing, funding, capital, pricing variation, rejected applicants and decision costs."}


def run_diagnostics(credit,seed:int,lgd:float,replicates:int=250):
    scored=credit["score"]
    ref=_predict(credit["fitted"],credit["split_data"]["selection"])
    intervals,bootstrap=month_bootstrap(scored,seed,replicates)
    policy,assumptions=policy_scenarios(credit,lgd=lgd)
    return {"intervals":intervals,"bootstrap":bootstrap,"vintages":stability_by_vintage(scored,ref),
            "importance":grouped_permutation(credit["fitted"],scored,seed),"policies":policy,
            "policy_assumptions":assumptions}
