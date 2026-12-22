"""Advanced credit validation: real-data or synthetic case, aggregate outputs only."""
from __future__ import annotations
import argparse
import json
import platform
from pathlib import Path
import importlib.metadata as md

import pandas as pd
import yaml
from src.ingestion.credit_loader import synthetic_credit, validate_credit, lendingclub,FEATURES,TARGET
from src.credit_risk.model import evaluate_credit
from src.credit_risk.validation import run_diagnostics
from src.reporting.validation_report import build_validation_report

ROOT=Path(__file__).resolve().parent


def run(args):
    out=Path(args.output)
    out.mkdir(parents=True,exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError(f"Output directory must be empty: {out}")
    cfg=yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    seed=int(cfg["project"]["seed"]);lgd=float(cfg["credit"]["lgd_assumption"])
    if args.credit_file:
        if not args.snapshot_date:
            raise ValueError("--snapshot-date required for real dataset")
        df,source=lendingclub(Path(args.credit_file),args.snapshot_date,args.sample_rows)
        source["source_url"]=args.source_url
        if args.source_url:
            source["source"]="LendingClub accepted-loan public archive (pinned mirror)"
            source["limitations"]="Accepted loans only; excludes unresolved and other statuses, introducing selection bias. Maturity cutoff is a declared screening assumption, not a certified historical status snapshot. No event-time history was supplied."
        source["snapshot_basis"]=args.snapshot_basis or "User-declared dataset observation cut"
        if args.source_profile:
            profile=json.loads(Path(args.source_profile).read_text(encoding="utf-8"))
            if profile.get("source_sha256")!=source["source_sha256"]:
                raise ValueError("Source profile hash does not match credit file")
            source["profile"]=profile
    else:
        df=validate_credit(synthetic_credit(int(cfg["credit"]["demo_rows"]),seed))
        source={"source":"Synthetic USD originations, not observed customer records","retained_rows":len(df),
                "target":"Synthetic 12-month binary event","limitations":"Generator assumptions only","currency":"USD"}
    print(f"Eligible credit rows: {len(df):,}",flush=True)
    credit=evaluate_credit(df,seed,lgd,args.boosted)
    print(f"Champion: {credit['champion']} / {credit['champion_calibration']}",flush=True)
    diag=run_diagnostics(credit,seed,lgd,args.bootstrap_replicates)
    packages={}
    for pkg in ["numpy","pandas","scikit-learn","matplotlib","xgboost","xgboost-cpu","lightgbm","narwhals"]:
        try: packages[pkg]=md.version(pkg)
        except md.PackageNotFoundError: pass
    from run_all import file_sha
    metadata={"version":"2.1","credit":source,"seed":seed,"config_sha256":file_sha(Path(args.config)),
              "champion":credit["champion"],"calibration":credit["champion_calibration"],
              "model_candidates":sorted(credit["selection"].model.unique().tolist()),
              "bootstrap":diag["bootstrap"],"policy":diag["policy_assumptions"],
              "runtime":{"python":platform.python_version(),**packages}}
    (out/"manifest.json").write_text(json.dumps(metadata,indent=2),encoding="utf-8")
    quality=pd.DataFrame([{"split":s,"feature":f,"missing_rate":float(frame[f].isna().mean())}
                for s,frame in credit["split_data"].items() for f in FEATURES])
    tables={"model_metrics":credit["metrics"],"model_selection":credit["selection"],
            "cohorts":credit["splits"],"segments":credit["segments"],"risk_bands":credit["bands"],
            "uncertainty":diag["intervals"],"vintage_monitoring":diag["vintages"],
            "permutation_importance":diag["importance"],"policy_scenarios":diag["policies"],
            "data_quality":quality}
    for key,table in tables.items():
        table.to_csv(out/f"{key}.csv",index=False)
    build_validation_report(credit,diag,metadata,out)
    print("Credit validation report:",out/"validation_report.md",flush=True)
    return metadata


def parse():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config",default=str(ROOT/"config.yaml"));p.add_argument("--output",default="reports/credit-validation")
    p.add_argument("--demo",action="store_true");p.add_argument("--credit-file")
    p.add_argument("--snapshot-date");p.add_argument("--source-url");p.add_argument("--snapshot-basis");p.add_argument("--source-profile")
    p.add_argument("--sample-rows",type=int)
    p.add_argument("--boosted",action="store_true");p.add_argument("--bootstrap-replicates",type=int,default=250)
    args=p.parse_args()
    if args.demo and args.credit_file: p.error("--demo and --credit-file are mutually exclusive")
    return args

if __name__=="__main__":
    run(parse())
