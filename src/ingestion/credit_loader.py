"""Load and clean LendingClub data for PD modeling.

The raw Kaggle file has ~2.2M rows and 151 columns. We:
  1. Read only a sample (configurable) to keep runtime reasonable.
  2. Keep only rows whose loan_status is 'Fully Paid' or 'Charged Off'.
  3. Create binary `default_flag`: Charged Off → 1, Fully Paid → 0.
  4. Map source columns to canonical names.
  5. Save a clean parquet for downstream modules.
"""
from __future__ import annotations

import pandas as pd

from src.common.column_mapper import apply_mapping
from src.common.config_loader import load_config, resolve_paths


CANONICAL_COLUMNS = [
    "facility_amount", "monthly_income", "debt_to_income",
    "credit_score", "employment_length", "loan_purpose",
    "home_ownership", "loan_status", "default_flag",
]


def _clean_emp_length(x):
    """Convert '10+ years' → 10, '< 1 year' → 0, NaN → NaN."""
    if pd.isna(x):
        return None
    s = str(x).strip()
    if s.startswith("<"):
        return 0
    try:
        return int(s.split("+")[0].split()[0])
    except Exception:
        return None


def load_credit_data(cfg=None) -> pd.DataFrame:
    cfg = cfg or load_config()
    paths = resolve_paths(cfg)

    src = cfg["data"]["credit"]
    file_path = paths["root"] / src["file"]
    if not file_path.exists():
        raise FileNotFoundError(f"Credit file not found: {file_path}")

    nrows = src.get("sample_rows")
    print(f"[credit_loader] reading {file_path.name} (nrows={nrows}) ...")

    df = pd.read_csv(file_path, nrows=nrows, low_memory=False)
    print(f"[credit_loader] raw shape: {df.shape}")

    # Map source → canonical
    df = apply_mapping(df, src["column_mapping"])

    # Keep only resolved loans
    if "loan_status" not in df.columns:
        raise KeyError("loan_status column not found after mapping")
    before = len(df)
    df = df[df["loan_status"].isin(["Fully Paid", "Charged Off"])].copy()
    print(f"[credit_loader] kept {len(df):,} of {before:,} resolved loans")

    # Target
    df["default_flag"] = (df["loan_status"] == "Charged Off").astype(int)
    print(f"[credit_loader] default rate = {df['default_flag'].mean():.3f}")

    # Clean employment_length
    df["employment_length"] = df["employment_length"].apply(_clean_emp_length)

    # Keep only canonical columns that exist
    keep = [c for c in CANONICAL_COLUMNS if c in df.columns]
    df = df[keep].copy()

    paths["processed"].mkdir(parents=True, exist_ok=True)
    out_path = paths["processed"] / "credit_clean.parquet"
    df.to_parquet(out_path, index=False)
    print(f"[credit_loader] wrote {out_path}")
    return df


if __name__ == "__main__":
    load_credit_data()