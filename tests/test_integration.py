import argparse
import json
import tempfile
import unittest
from pathlib import Path
import pandas as pd
import yaml
from run_all import run, ROOT

class IntegrationTests(unittest.TestCase):
    def test_end_to_end_demo(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);cfg=yaml.safe_load((ROOT/"config.yaml").read_text())
            cfg["credit"]["demo_rows"]=2500
            c=p/"test_config.yaml";c.write_text(yaml.safe_dump(cfg))
            out=p/"report"
            args=argparse.Namespace(config=str(c),output=str(out),credit_file=None,
                     snapshot_date=None,sample_rows=None,market_csv=None,boosted=False,demo=True)
            run(args)
            meta=json.loads((out/"manifest.json").read_text())
            self.assertIn("Synthetic",meta["credit"]["source"])
            report=(out/"final_report.md").read_text()
            for image in ("credit.png","liquidity.png","market.png"):
                self.assertIn(f"figures/{image}",report)
                self.assertTrue((out/"figures"/image).is_file())
            self.assertTrue((out/"portfolio.sqlite").is_file())
            sql=pd.read_csv(out/"sql_reconciliation.csv")
            score=pd.read_csv(out/"scored_credit_PRIVATE.csv")
            self.assertAlmostEqual(sql.total_EL.sum()/score.EL_proxy.sum(),1)
            with self.assertRaises(FileExistsError):
                run(args)
