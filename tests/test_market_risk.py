import unittest
from pathlib import Path
import numpy as np
import yaml
from src.market_risk.model import historical_loss, evaluate_market, synthetic_returns
ROOT=Path(__file__).resolve().parents[1]

class MarketTests(unittest.TestCase):
    def test_es_hand_calculation(self):
        var,es=historical_loss([0,1,2,3,4],.7)
        self.assertAlmostEqual(var,2.8)
        self.assertAlmostEqual(es,(4+.5*3)/1.5)
    def test_reproducibility(self):
        np.testing.assert_array_equal(synthetic_returns(42),synthetic_returns(42))
    def test_positions_and_stress(self):
        cfg=yaml.safe_load((ROOT/"config.yaml").read_text())["market"]
        m=evaluate_market(cfg,42)
        combined=m["stress"].query("scenario == 'combined_adverse'").iloc[0]
        self.assertAlmostEqual(combined.pnl_pct,-.13)
        self.assertTrue((m["var"].ES_IRR>=m["var"].VaR_IRR).all())
        first=m["backtest"].iloc[0]
        losses=-(m["returns"]*m["positions"]).sum(axis=1)
        var,_=historical_loss(losses.iloc[:250],first.confidence)
        np.testing.assert_allclose(var,first.forecast_VaR_IRR,rtol=1e-12)
    def test_horizon_nonoverlap(self):
        cfg=yaml.safe_load((ROOT/"config.yaml").read_text())["market"]
        cfg["horizon_days"]=5
        m=evaluate_market(cfg,42)
        self.assertTrue((m["var"].horizon_days==5).all())
        dates=m["backtest"].query("confidence == .95").date
        self.assertTrue((dates.diff().dropna().dt.days>=5).all())
