import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from src.credit_risk.model import ks_statistic, expected_loss, temporal_split, evaluate_credit
from src.ingestion.credit_loader import synthetic_credit, validate_credit, lendingclub

class CreditTests(unittest.TestCase):
    def test_ks_perfect_separation(self):
        self.assertEqual(ks_statistic([0,0,1,1],[.1,.2,.8,.9]),1)
    def test_ks_ties(self):
        self.assertEqual(ks_statistic([0,1,0,1],[.5]*4),0)
        self.assertEqual(ks_statistic([1,0,1,0],[.5]*4),0)
    def test_exposure_level_el(self):
        np.testing.assert_allclose(expected_loss([.1,.3],.4,[100,200]),[4,24])
        with self.assertRaises(ValueError):
            expected_loss([1.1],.5,100)
    def test_disjoint_temporal_cohorts(self):
        parts=list(temporal_split(validate_credit(synthetic_credit(2500))).values())
        for a,b in zip(parts,parts[1:]):
            self.assertLess(a.issue_date.max(),b.issue_date.min())
            self.assertFalse(set(a.loan_id)&set(b.loan_id))
    def test_duplicate_ids_rejected(self):
        df=synthetic_credit(1000)
        df.loc[1,"loan_id"]=df.loc[0,"loan_id"]
        with self.assertRaisesRegex(ValueError,"Duplicate"):
            validate_credit(df)
    def test_lendingclub_contract_and_annual_income(self):
        n=150
        raw=pd.DataFrame({"id":map(str,range(n)),"issue_d":["Jan-2013"]*n,
            "loan_amnt":[10000]*n,"annual_inc":[60000]*n,"dti":[20]*n,"fico_range_low":[680]*n,
            "emp_length":["10+ years"]*n,"purpose":["other"]*n,"home_ownership":["RENT"]*n,
            "loan_status":["Fully Paid","Charged Off"]*(n//2),"term":[" 36 months"]*n})
        raw.loc[0,"loan_status"]="Current"
        raw.loc[1,"term"]=" 60 months"
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"accepted.csv";raw.to_csv(path,index=False)
            df,meta=lendingclub(path,"2018-12-31")
            self.assertEqual(len(df),148)
            self.assertEqual(float(df.annual_income.iloc[0]),60000)
            self.assertIn("not a fixed-horizon PD",meta["target"])
    def test_calibration_and_loss_aggregation(self):
        credit=evaluate_credit(validate_credit(synthetic_credit(2500)),42,.45)
        score=credit["score"]
        self.assertTrue(score.PD_proxy.between(0,1).all())
        self.assertGreater(score.PD_proxy.nunique(),1)
        self.assertAlmostEqual(score.EL_proxy.sum(),credit["segments"].EL.sum(),places=6)
        self.assertEqual(credit["champion"],credit["selection"].iloc[0].model)
