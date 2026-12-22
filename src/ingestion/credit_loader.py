"""Credit data contracts and reproducible origination cohorts."""
from __future__ import annotations
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

FEATURES = ["facility_amount", "annual_income", "debt_to_income",
            "credit_score", "employment_length", "loan_purpose", "home_ownership"]
NUMERIC = FEATURES[:5]
CATEGORICAL = FEATURES[5:]
TARGET = "default_flag"


def synthetic_credit(n: int = 12000, seed: int = 42) -> pd.DataFrame:
    """Illustrative USD originations with a simulated 12-month event."""
    if n < 1000:
        raise ValueError("Demo requires at least 1,000 originations")
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2015-01-01", periods=72, freq="MS")
    score = np.clip(rng.normal(690, 45, n), 550, 840).round()
    income = np.clip(rng.lognormal(np.log(65000), .55, n), 12000, 350000)
    amount = np.clip(rng.lognormal(np.log(12500), .7, n), 1000, 40000)
    dti = np.clip(rng.normal(19, 8, n), 0, 55)
    emp = rng.integers(0, 11, n)
    purpose = rng.choice(["debt_consolidation", "credit_card", "home_improvement", "other"],
                         n, p=[.55, .25, .1, .1])
    housing = rng.choice(["RENT", "MORTGAGE", "OWN"], n, p=[.42,.48,.10])
    month = rng.integers(0, len(dates), n)
    # Generating assumptions are deliberately explicit, not calibrated to a bank.
    logit = (-2.2 + (690-score)*.025 + (dti-19)*.06
             + 2.0*(amount/income-.2) + .35*(purpose=="other")
             + .20*(housing=="RENT") + .008*month)
    prob = 1/(1+np.exp(-logit))
    return pd.DataFrame({"loan_id": [f"S{i:07d}" for i in range(n)],
                         "issue_date": dates[month], "facility_amount": amount.round(2),
                         "annual_income": income.round(2), "debt_to_income": dti,
                         "credit_score": score, "employment_length": emp,
                         "loan_purpose": purpose, "home_ownership": housing,
                         TARGET: rng.binomial(1, prob)})


def _employment(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s.astype("string").str.replace(r"<\s*1.*", "0", regex=True)
                         .str.extract(r"(\d+)")[0], errors="coerce")


def lendingclub(path: Path, cutoff: str, sample_rows: int | None = None) -> tuple[pd.DataFrame, dict]:
    """Terminal charge-off among resolved, mature 36-month accepted loans (not 12m PD)."""
    mapping = {"id":"loan_id", "issue_d":"issue_date", "loan_amnt":"facility_amount",
               "annual_inc":"annual_income", "dti":"debt_to_income",
               "fico_range_low":"credit_score", "emp_length":"employment_length",
               "purpose":"loan_purpose", "home_ownership":"home_ownership"}
    required = set(mapping) | {"term","loan_status"}
    hdr = pd.read_csv(path, nrows=0)
    missing = required-set(hdr.columns)
    if missing:
        raise ValueError(f"Missing source columns: {sorted(missing)}")
    df = pd.read_csv(path, usecols=sorted(required), nrows=sample_rows, low_memory=False,
                     dtype={"id":"string"})
    raw_count = len(df)
    df = df.rename(columns=mapping)
    df["issue_date"] = pd.to_datetime(df.issue_date, format="%b-%Y", errors="coerce")
    df["term_months"] = pd.to_numeric(df.term.astype("string").str.extract(r"(\d+)")[0], errors="coerce")
    mature = (df.term_months.eq(36) & (df.issue_date <= pd.Timestamp(cutoff)-pd.DateOffset(months=39)))
    resolved = df.loan_status.isin(["Fully Paid","Charged Off"])
    df = df.loc[mature & resolved].copy()
    df[TARGET] = df.loan_status.eq("Charged Off").astype(int)
    df["employment_length"] = _employment(df.employment_length)
    df = df[["loan_id","issue_date",*FEATURES,TARGET]]
    before = len(df)
    df = validate_credit(df)
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024*1024),b""):
            digest.update(chunk)
    return df, {"source":"LendingClub accepted loans (user-supplied snapshot)",
                "source_sha256":digest.hexdigest(),"input_rows":raw_count,
                "eligible_rows_before_quality_checks":before,"retained_rows":len(df),
                "observation_cutoff":cutoff,"sample_rows":sample_rows,
                "target":"Terminal charge-off among resolved mature 36-month loans; not a fixed-horizon PD",
                "currency":"USD","limitations":"Accepted loans only, excludes unresolved and other statuses; selection bias. Cutoff is a user-declared snapshot date; no event-time history was supplied. A first-N sample is not representative."}


def validate_credit(df: pd.DataFrame) -> pd.DataFrame:
    needed = {"loan_id","issue_date",*FEATURES,TARGET}
    missing = needed-set(df.columns)
    if missing:
        raise ValueError(f"Missing credit columns: {sorted(missing)}")
    out = df.copy()
    out["issue_date"] = pd.to_datetime(out.issue_date, errors="coerce")
    for col in NUMERIC:
        out[col] = pd.to_numeric(out[col], errors="coerce")
    out["loan_id"] = out.loan_id.astype("string")
    out = out.loc[out.loan_id.notna() & out.issue_date.notna() &
                  out.facility_amount.gt(0) & out[TARGET].isin([0,1])].copy()
    if out.loan_id.duplicated().any():
        raise ValueError("Duplicate loan IDs; resolve source identity before modeling")
    for col in ["annual_income","debt_to_income","credit_score","employment_length"]:
        out.loc[~np.isfinite(out[col]) | (out[col] < 0),col] = np.nan
    for col in CATEGORICAL:
        out[col] = out[col].astype("object").where(out[col].notna(), np.nan)
    if len(out)<100 or out[TARGET].nunique()!=2:
        raise ValueError("Insufficient valid originations or target classes")
    return out.sort_values(["issue_date","loan_id"]).reset_index(drop=True)
