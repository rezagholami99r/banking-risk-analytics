"""Load DataFrames into SQLite (default) or SQL Server, and run SQL queries."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
from sqlalchemy import create_engine, text


def get_engine(cfg, paths):
    engine_type = cfg["database"]["engine"].lower()
    if engine_type == "sqlite":
        paths["db"].parent.mkdir(parents=True, exist_ok=True)
        return create_engine(f"sqlite:///{paths['db']}")
    elif engine_type == "sqlserver":
        return create_engine(cfg["database"]["sqlserver_connection"])
    raise ValueError(f"Unsupported database.engine: {engine_type}")


def create_schema(cfg, paths) -> None:
    engine = get_engine(cfg, paths)
    schema_sql = (paths["root"] / "sql" / "schema.sql").read_text(encoding="utf-8")
    with engine.begin() as conn:
        for stmt in [s.strip() for s in schema_sql.split(";") if s.strip()]:
            conn.execute(text(stmt))
    print("[db_loader] schema created")


def load_dataframe(df: pd.DataFrame, table: str, cfg, paths) -> None:
    engine = get_engine(cfg, paths)
    df.to_sql(table, engine, if_exists="replace", index=False)
    print(f"[db_loader] loaded {len(df):>8,} rows → {table}")


def run_query(query_file: str, cfg, paths) -> pd.DataFrame:
    engine = get_engine(cfg, paths)
    sql = (paths["root"] / "sql" / "queries" / query_file).read_text(encoding="utf-8")
    return pd.read_sql(text(sql), engine)