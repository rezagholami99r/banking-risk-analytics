"""Aggregate provenance checks; reads no names, addresses or free text."""
from __future__ import annotations
import argparse
import json
from collections import Counter
from pathlib import Path
import pandas as pd
from run_all import file_sha


def profile(path:Path):
    count=0;numeric_ids=0
    dates={x:set() for x in ["issue_d","last_credit_pull_d","last_pymnt_d"]}
    status=Counter()
    for part in pd.read_csv(path,usecols=["id","issue_d","last_credit_pull_d","last_pymnt_d","loan_status"],
                            chunksize=250000,dtype=str):
        count+=len(part)
        numeric_ids+=int(part.id.str.fullmatch(r"\d+").fillna(False).sum())
        status.update(part.loan_status.dropna().value_counts().to_dict())
        for col in dates:
            dates[col].update(part[col].dropna().unique())
    summaries={}
    for col,values in dates.items():
        parsed=pd.to_datetime(list(values),format="%b-%Y",errors="coerce")
        summaries[col]={"min":str(parsed.min().date()),"max":str(parsed.max().date()),
                        "unparsed_labels":int(parsed.isna().sum())}
    return {"source_sha256":file_sha(path),"source_rows":count,"numeric_id_rows":numeric_ids,
            "date_ranges":summaries,"status_counts":dict(status)}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("input",type=Path);p.add_argument("output",type=Path)
    args=p.parse_args()
    args.output.parent.mkdir(exist_ok=True,parents=True)
    args.output.write_text(json.dumps(profile(args.input),indent=2),encoding="utf-8")
