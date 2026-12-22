"""Temporal model development, calibration, untouched evaluation and expected loss."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, log_loss,
                             roc_auc_score, roc_curve)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.ingestion.credit_loader import FEATURES, NUMERIC, CATEGORICAL, TARGET


def temporal_split(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Disjoint chronological origination cohorts; no random-row leakage."""
    months = sorted(df.issue_date.dt.to_period("M").unique())
    if len(months)<12:
        raise ValueError("Need at least 12 distinct monthly cohorts")
    groups = np.split(np.array(months, dtype=object),
                      [int(.55*len(months)), int(.70*len(months)), int(.85*len(months))])
    parts = {name:df.loc[df.issue_date.dt.to_period("M").isin(group)].copy()
             for name,group in zip(["train","calibration","selection","test"],groups)}
    for name,frame in parts.items():
        if len(frame)<30 or frame[TARGET].nunique()!=2:
            raise ValueError(f"Insufficient observations or target classes in {name}")
    return parts


def ks_statistic(y, probability) -> float:
    """Maximum separation at distinct thresholds; ties handled by ROC."""
    fpr,tpr,_ = roc_curve(y, probability, drop_intermediate=False)
    return float(np.max(np.abs(tpr-fpr)))


def metrics(y,p) -> dict:
    p = np.clip(np.asarray(p),1e-8,1-1e-8)
    return {"AUC":roc_auc_score(y,p),"KS":ks_statistic(y,p),
            "PR_AUC":average_precision_score(y,p),"Brier":brier_score_loss(y,p),
            "LogLoss":log_loss(y,p),"mean_probability":p.mean(),"observed_rate":np.mean(y)}


def _logit(p):
    p=np.clip(np.asarray(p),1e-6,1-1e-6)
    return np.log(p/(1-p)).reshape(-1,1)


def apply_calibration(raw,method,calibrator):
    if method=="isotonic":
        return calibrator.predict(raw)
    if method=="sigmoid":
        return calibrator.predict_proba(_logit(raw))[:,1]
    if method=="raw":
        return np.asarray(raw)
    raise ValueError(f"Unknown calibration: {method}")


def _preprocessor():
    return ColumnTransformer([
        ("numeric",Pipeline([("impute",SimpleImputer(strategy="median")),
                             ("scale",StandardScaler())]),NUMERIC),
        ("categorical",Pipeline([("impute",SimpleImputer(strategy="most_frequent")),
                            ("encode",OneHotEncoder(handle_unknown="ignore",sparse_output=False))]),CATEGORICAL)])


def _models(seed: int, boosted: bool):
    models = {"LogisticRegression":LogisticRegression(max_iter=1000,random_state=seed),
              "HistGradientBoosting":HistGradientBoostingClassifier(max_iter=100,
                            max_leaf_nodes=15,learning_rate=.07,random_state=seed)}
    if boosted:
        from xgboost import XGBClassifier
        from lightgbm import LGBMClassifier
        models["XGBoost"]=XGBClassifier(n_estimators=200,max_depth=3,
                            learning_rate=.05,n_jobs=2,random_state=seed)
        models["LightGBM"]=LGBMClassifier(n_estimators=200,num_leaves=15,
                            learning_rate=.05,n_jobs=2,random_state=seed,verbosity=-1)
    return models


def evaluate_credit(df: pd.DataFrame, seed: int, lgd: float, boosted: bool=False) -> dict:
    if not 0<=lgd<=1:
        raise ValueError("LGD must be in [0,1]")
    slices=temporal_split(df)
    train,cal,val,test=(slices[x] for x in ["train","calibration","selection","test"])
    records=[]; select=[]; predictions={}; fitted={}; candidates={}; all_test={}
    for name,clf in _models(seed,boosted).items():
        print(f"Fitting and calibrating {name}",flush=True)
        pipe=Pipeline([("pre",_preprocessor()),("clf",clf)])
        pipe.fit(train[FEATURES],train[TARGET])
        raw_cal=pipe.predict_proba(cal[FEATURES])[:,1]
        isotonic=IsotonicRegression(out_of_bounds="clip",y_min=0,y_max=1).fit(raw_cal,cal[TARGET])
        sigmoid=LogisticRegression(max_iter=1000,C=1000).fit(_logit(raw_cal),cal[TARGET])
        raw_val=pipe.predict_proba(val[FEATURES])[:,1]
        raw_test=pipe.predict_proba(test[FEATURES])[:,1]
        for method,calibrator in [("raw",None),("isotonic",isotonic),("sigmoid",sigmoid)]:
            val_p=apply_calibration(raw_val,method,calibrator)
            p=apply_calibration(raw_test,method,calibrator)
            select.append({"model":name,"calibration":method,**metrics(val[TARGET],val_p)})
            records.append({"model":name,"calibration":method,**metrics(test[TARGET],p)})
            predictions[(name,method)]=p
            fitted[(name,method)]=(pipe,calibrator,method)
            candidates[(name,method)]=val_p
    selection=pd.DataFrame(select).sort_values(["Brier","AUC"],ascending=[True,False])
    best=selection.iloc[0]
    champion,method=best.model,best.calibration
    for name in selection.model.unique():
        chosen=selection.loc[selection.model==name].iloc[0].calibration
        all_test[name]=predictions[(name,chosen)]
    scored=test.copy()
    scored["PD_proxy"]=predictions[(champion,method)]
    scored["EAD_proxy"]=scored.facility_amount
    scored["LGD_assumption"]=lgd
    scored["EL_proxy"]=expected_loss(scored.PD_proxy,lgd,scored.EAD_proxy)
    by_purpose=scored.groupby("loan_purpose",dropna=False).agg(
        loans=("loan_id","count"), EAD=("EAD_proxy","sum"),EL=("EL_proxy","sum"),
        mean_PD=("PD_proxy","mean"),observed_rate=(TARGET,"mean")).reset_index()
    by_purpose["EL_rate"]=by_purpose.EL/by_purpose.EAD
    concentration=float(scored.nlargest(max(1,int(np.ceil(len(scored)*.1))),"EAD_proxy").EAD_proxy.sum()/scored.EAD_proxy.sum())
    split_summary=pd.DataFrame([{"split":name,"rows":len(frame),
        "start":str(frame.issue_date.min().date()),"end":str(frame.issue_date.max().date()),
        "observed_rate":frame[TARGET].mean()} for name,frame in slices.items()])
    stress=pd.DataFrame([{"LGD_assumption":v,"EL_proxy":float(expected_loss(scored.PD_proxy,v,scored.EAD_proxy).sum())}
                         for v in [.25,lgd,.65]]).drop_duplicates("LGD_assumption")
    cut=pd.qcut(scored.PD_proxy,5,duplicates="drop")
    labels=cut.astype(object).map(lambda v:f"{max(0,v.left):.1%} to {v.right:.1%}" if isinstance(v,pd.Interval) else "single probability band")
    bands = scored.assign(risk_band=labels)
    bands = bands.groupby("risk_band",observed=True).agg(loans=("loan_id","size"),mean_probability=("PD_proxy","mean"),observed_rate=(TARGET,"mean"),EAD=("EAD_proxy","sum"),EL=("EL_proxy","sum")).reset_index()
    bands["risk_band"]=bands.risk_band.astype(str)
    bands=bands.sort_values("mean_probability")
    val_probs=candidates[(champion,method)]
    thresholds=np.unique(np.quantile(val_probs,[.50,.70,.85]))
    decision=pd.DataFrame([{"threshold":v,"eligible_share":float((scored.PD_proxy<=v).mean()),"observed_event_rate_eligible":float(scored.loc[scored.PD_proxy<=v,TARGET].mean()),"eligible_EAD":float(scored.loc[scored.PD_proxy<=v,"EAD_proxy"].sum())} for v in thresholds])
    return {"champion":champion,"champion_calibration":method,"bands":bands,"decision_scenarios":decision,"score":scored,"selection":selection,"metrics":pd.DataFrame(records),
            "segments":by_purpose,"stress":stress,"splits":split_summary,"concentration":concentration,
            "test_probabilities":all_test,"split_data":slices,"fitted":fitted[(champion,method)]}


def expected_loss(pd_value, lgd, ead):
    p,l,e=np.asarray(pd_value,float),np.asarray(lgd,float),np.asarray(ead,float)
    if (not np.all(np.isfinite(p)) or not np.all(np.isfinite(l)) or not np.all(np.isfinite(e))
        or np.any((p<0)|(p>1)) or np.any((l<0)|(l>1)) or np.any(e<0)):
        raise ValueError("Invalid PD, LGD or EAD")
    return p*l*e
