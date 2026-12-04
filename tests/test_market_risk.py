import numpy as np
import pandas as pd
from src.market_risk.historical_var import _synthetic_market


def test_synthetic_market_shape():
    cfg = {"project": {"seed": 42}}
    df = _synthetic_market(cfg, n_days=500)
    assert df.shape == (500, 2)
    assert (df > 0).all().all()


def test_var_positive_for_loss_distribution():
    """VaR should be positive when losses exist in the tail."""
    rng = np.random.default_rng(0)
    returns = rng.standard_t(df=4, size=1000) * 0.01
    var_95 = -np.quantile(returns, 0.05)
    assert var_95 > 0