import unittest
import numpy as np
import pandas as pd
from src.ingestion.credit_loader import FEATURES,TARGET
from src.credit_risk.validation import month_bootstrap, population_stability, policy_scenarios, grouped_permutation

class FixedModel:
    def predict_proba(self,df):
        p=np.asarray(df.credit_score)/1000
        return np.c_[1-p,p]

def fixture():
    dates=pd.date_range("2020-01-01",periods=6,freq="MS").repeat(4)
    d=pd.DataFrame({"issue_date":dates,"facility_amount":100.0,"credit_score":[100,200,700,800]*6,
        "annual_income":30000.0,"debt_to_income":20.0,"employment_length":5,
        "loan_purpose":"other","home_ownership":"RENT",TARGET:[0,0,1,1]*6})
    d["PD_proxy"]=d.credit_score/1000;d["EAD_proxy"]=d.facility_amount
    d["EL_proxy"]=d.PD_proxy*d.EAD_proxy*.45
    return d

class ValidationTests(unittest.TestCase):
    def test_population_stability_identical_and_shift(self):
        ref=np.linspace(.05,.95,100)
        self.assertAlmostEqual(population_stability(ref,ref),0)
        self.assertGreater(population_stability(ref,np.minimum(ref+.4,1)),0)
        self.assertGreater(population_stability(np.full(100,.3),np.full(100,.7)),0)
    def test_bootstrap_months_and_determinism(self):
        a,meta=month_bootstrap(fixture(),42,40)
        b,_=month_bootstrap(fixture(),42,40)
        pd.testing.assert_frame_equal(a,b)
        self.assertEqual(meta["holdout_month_clusters"],6)
        self.assertAlmostEqual(a.loc[a.metric=="AUC","point"].iloc[0],1)
        self.assertTrue((a.lower_95<=a.upper_95).all())
    def test_policy_threshold_independent_of_holdout_outcomes(self):
        df=fixture()
        credit={"split_data":{"selection":df.copy()},"score":df.copy(),"fitted":(FixedModel(),None,"raw")}
        table,meta=policy_scenarios(credit)
        credit["score"][TARGET]=1-credit["score"][TARGET]
        _,meta2=policy_scenarios(credit)
        self.assertEqual(meta["threshold_selected_on_selection_cohort"],meta2["threshold_selected_on_selection_cohort"])
        self.assertAlmostEqual(table.loc[table.policy=="approve_all","eligible_share"].iloc[0],1)
        self.assertAlmostEqual(table.loc[table.policy=="approve_none","eligible_share"].iloc[0],0)
    def test_global_permutation_locates_the_predictive_feature(self):
        d=grouped_permutation((FixedModel(),None,"raw"),fixture(),42,8,100)
        self.assertEqual(d.iloc[0].feature,"credit_score")
        self.assertGreater(d.iloc[0].mean_AUC_drop,0)

    def test_constant_probability_reference(self):
        from src.reporting.validation_report import reference_baseline
        cohorts=pd.DataFrame({"split":["train","test"],"observed_rate":[.1,.2]})
        note=reference_baseline(cohorts,.15)
        self.assertIn("Brier 0.170",note)
        self.assertIn("+11.8%",note)
