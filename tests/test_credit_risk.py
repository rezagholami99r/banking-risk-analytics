from src.credit_risk.evaluation import ks_statistic
import numpy as np


def test_ks_perfect_separation():
    y = np.array([0, 0, 1, 1])
    p = np.array([0.1, 0.2, 0.8, 0.9])
    assert ks_statistic(y, p) == 1.0


def test_ks_random():
    y = np.array([0, 1, 0, 1])
    p = np.array([0.5, 0.5, 0.5, 0.5])
    # With tied probabilities, KS should be close to 0
    assert abs(ks_statistic(y, p)) < 1e-9