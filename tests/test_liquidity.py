import unittest
from pathlib import Path
import numpy as np
import yaml
import pandas as pd
from src.liquidity_risk.model import evaluate_liquidity, ratios
ROOT=Path(__file__).resolve().parents[1]

class LiquidityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cfg=yaml.safe_load((ROOT/"config.yaml").read_text())
        cls.liq=evaluate_liquidity(cfg["liquidity"],42)
    def test_stock_flow(self):
        h=self.liq["history"]
        np.testing.assert_allclose(h.closing_IRR,h.opening_IRR+h.inflow_IRR-h.withdrawal_IRR)
        for _,g in h.groupby("segment"):
            np.testing.assert_allclose(g.closing_IRR.iloc[:-1],g.opening_IRR.iloc[1:])
    def test_bs_reconciliation(self):
        bs=self.liq["balance_sheet"]
        a,b=bs.groupby("side").amount.sum()
        self.assertAlmostEqual(a/b,1)
        bad=bs.copy();bad.loc[0,"amount"]*=2
        with self.assertRaisesRegex(ValueError,"does not balance"):
            ratios(bad,self.liq["cashflows"])
    def test_stress_monotonic(self):
        s=self.liq["scenarios"]
        self.assertTrue(s.LCR.is_monotonic_decreasing)
        self.assertTrue(s.HQLA_shortfall.is_monotonic_increasing)
        self.assertTrue(s.NSFR.nunique()==1)
    def test_hqla_cap_and_inflow_cap(self):
        bs=pd.DataFrame([
            ["asset","cash",100.,0.,"L1"],["asset","bonds",300.,.15,"L2A"],
            ["funding","funding",400.,1.,"none"]],
            columns=["side","line","amount","factor","hqla"])
        flows=pd.DataFrame([["out","out",100.,1.,True],["in","in",300.,1.,False]],
                    columns=["line","direction","amount","factor","stressable"])
        x=ratios(bs,flows)
        self.assertAlmostEqual(x["HQLA"],100+100*2/3)
        self.assertAlmostEqual(x["net_outflows"],25)
