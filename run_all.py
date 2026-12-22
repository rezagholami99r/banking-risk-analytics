"""Banking Risk Analytics V2 | single reproducible entry point."""
from __future__ import annotations
import argparse
import hashlib
import json
import platform
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd
import sklearn
import yaml

from src.ingestion.credit_loader import synthetic_credit, lendingclub, validate_credit, FEATURES, TARGET
from src.credit_risk.model import evaluate_credit
from src.liquidity_risk.model import evaluate_liquidity
from src.market_risk.model import evaluate_market
from src.reporting.build_report import build_report
from src.common.db_loader import reconcile_credit

ROOT=Path(__file__).resolve().parent


def file_sha(path:Path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(2**20),b""):
            h.update(chunk)
    return h.hexdigest()


def run(args):
    conf=Path(args.config)
    cfg=yaml.safe_load(conf.read_text(encoding="utf-8"))
    seed=int(cfg["project"]["seed"])
    out=Path(args.output)
    out.mkdir(parents=True,exist_ok=True)
    # Never mix outputs from distinct runs into an existing run directory.
    if any(out.iterdir()):
        raise FileExistsError(f"Output directory must be empty: {out}")
    if args.credit_file:
        if not args.snapshot_date:
            raise ValueError("--snapshot-date is required with --credit-file")
        df,meta_credit=lendingclub(Path(args.credit_file),args.snapshot_date,args.sample_rows)
    else:
        df=validate_credit(synthetic_credit(int(cfg["credit"]["demo_rows"]),seed))
        meta_credit={"source":"Synthetic USD originations; no actual customer records",
                    "target":"Simulated 12-month binary default event","currency":"USD",
                    "retained_rows":len(df),"limitations":"Generator assumptions only; not real-world model performance"}
    print(f"Credit observations: {len(df):,} | {meta_credit['source']}")
    credit=evaluate_credit(df,seed,float(cfg["credit"]["lgd_assumption"]),args.boosted)
    liq=evaluate_liquidity(cfg["liquidity"],seed)
    market=evaluate_market(cfg["market"],seed,args.market_csv)
    manifest={"version":"2.0","credit":meta_credit,"liquidity":{"source":"synthetic IRR",
                "balance_sheet_reconciled":True},"market":{"source":market["source"],
                "source_sha256":file_sha(Path(args.market_csv)) if args.market_csv else None},
              "seed":seed,"config_sha256":file_sha(conf),"champion":credit["champion"],"champion_calibration":credit["champion_calibration"],
              "runtime":{"python":platform.python_version(),"numpy":np.__version__,"pandas":pd.__version__,
                         "scikit_learn":sklearn.__version__,"matplotlib":matplotlib.__version__}}
    summaries={"credit_metrics":credit["metrics"],"credit_selection":credit["selection"],
             "credit_cohorts":credit["splits"],"credit_risk_bands":credit["bands"],"credit_decision_scenarios":credit["decision_scenarios"],"credit_segments":credit["segments"],
             "credit_lgd_sensitivity":credit["stress"],"liquidity_balance_sheet":liq["balance_sheet"],
             "liquidity_flows":liq["cashflows"],"liquidity_history":liq["history"],
             "liquidity_stress":liq["scenarios"],"market_var":market["var"],
             "market_backtest":market["backtest_summary"],"market_stress":market["stress"]}
    summaries["sql_reconciliation"]=reconcile_credit(credit["score"],out,ROOT)
    for name,frame in summaries.items():
        frame.to_csv(out/f"{name}.csv",index=False)
    # These are local-only, never published for real input.
    credit["score"].to_csv(out/"scored_credit_PRIVATE.csv",index=False)
    for s in ("train","test"):
        credit["split_data"][s][FEATURES+[TARGET]].to_csv(out/f"r_{s}_PRIVATE.csv",index=False)
    joblib.dump(credit["fitted"],out/"champion_PRIVATE.joblib")
    (out/"manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    build_report(credit,liq,market,manifest,out)
    print("Report:",out/"final_report.md")
    return manifest


def parse_args():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config",default=str(ROOT/"config.yaml"))
    p.add_argument("--output",default="reports/v2")
    p.add_argument("--demo",action="store_true",help="Explicit synthetic credit mode (default)")
    p.add_argument("--credit-file",help="Local LendingClub CSV or gzipped CSV")
    p.add_argument("--snapshot-date",help="Known dataset observation cutoff YYYY-MM-DD")
    p.add_argument("--sample-rows",type=int,help="Optional first-N source rows (nonrepresentative)")
    p.add_argument("--market-csv",help="date,equity_price,fx_price in IRR; otherwise synthetic")
    p.add_argument("--boosted",action="store_true",help="Include optional XGBoost and LightGBM")
    args=p.parse_args()
    if args.demo and args.credit_file:
        p.error("--demo and --credit-file are mutually exclusive")
    return args


if __name__=="__main__":
    run(parse_args())
