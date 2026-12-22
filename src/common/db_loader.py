"""Persist and reconcile the scored credit holdout using SQLite."""
from __future__ import annotations

import sqlite3
from pathlib import Path
import pandas as pd


def reconcile_credit(scored: pd.DataFrame, output_dir: Path, root: Path) -> pd.DataFrame:
    # Explicit schema and query are part of the executed pipeline.
    database=output_dir/"portfolio.sqlite"
    if database.exists():
        database.unlink()
    with sqlite3.connect(database) as conn:
        conn.executescript((root/"sql/schema.sql").read_text(encoding="utf-8"))
        rows=[(str(r.loan_id),str(r.issue_date.date()),str(r.loan_purpose) if pd.notna(r.loan_purpose) else "UNKNOWN",
               float(r.EAD_proxy),float(r.PD_proxy),float(r.LGD_assumption),
               float(r.EL_proxy),int(r.default_flag)) for r in scored.itertuples()]
        conn.executemany("INSERT INTO scored_loans VALUES (?,?,?,?,?,?,?,?)",rows)
        result=pd.read_sql_query((root/"sql/queries/portfolio_summary.sql").read_text(encoding="utf-8"),conn)
        if abs(result.total_EAD.sum()-scored.EAD_proxy.sum())>1e-5*max(1,scored.EAD_proxy.sum()):
            raise ValueError("SQLite exposure reconciliation failed")
        if abs(result.total_EL.sum()-scored.EL_proxy.sum())>1e-5*max(1,scored.EL_proxy.sum()):
            raise ValueError("SQLite expected loss reconciliation failed")
    return result
