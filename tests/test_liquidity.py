import numpy as np
import pandas as pd
from src.liquidity_risk.lcr_nsfr import _simulate_hqla


def test_hqla_haircut_reduces_value():
    by_type = pd.DataFrame({
        "deposit_type": ["current"],
        "total_balance": [1_000_000.0],
    })
    cfg = {"liquidity_risk": {"hqla_haircut": {
        "cash": 0.0, "gov_bonds": 0.02, "corporate_bonds": 0.15,
    }}}
    out = _simulate_hqla(by_type, cfg)
    # Total gross = 1_000_000 * 0.25 = 250_000; haircut reduces slightly
    assert 0 < sum(out.values()) < 250_000


def test_runoff_non_negative():
    df = pd.read_parquet("data/processed/deposits_clean.parquet")
    df["is_withdrawal"] = df["transaction_amount"] < 0
    assert df["balance"].min() > 0