"""Map arbitrary real-dataset columns onto the project's canonical names."""
from __future__ import annotations

from typing import Dict

import pandas as pd


def apply_mapping(df: pd.DataFrame, mapping: Dict[str, str]) -> pd.DataFrame:
    """mapping = {canonical_name: source_column}."""
    rename = {src: canon for canon, src in mapping.items() if src in df.columns}
    missing = [canon for canon, src in mapping.items() if src not in df.columns]

    out = df.rename(columns=rename)
    if missing:
        print(f"[column_mapper] WARNING — missing expected columns: {missing}")
    return out