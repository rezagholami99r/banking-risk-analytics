# Model card | credit classifier

**Purpose:** demonstrate origination scoring and exposure-weighted loss analysis. **Not designed for:** production underwriting, adverse action, credit scoring of individuals, regulatory IRB/IFRS 9, or credit policy automation.

**Data:** the tracked demonstration is synthetic. A separate user-supplied LendingClub accepted-loan mode estimates a different target (terminal charge-off among mature resolved loans). The demo does not claim results from this latter target. A separate [actual-data validation study](lendingclub/validation_report.md) reports the full public-archive run, four model families, three calibration alternatives and governance diagnostics. See [the validation protocol](validation_protocol.md) for source and cohort limitations.

**Development:** training, calibration, candidate selection and final test use four ordered, nonoverlapping monthly origination cohorts. The champion can be logistic or a boosted tree, and calibration may be raw, sigmoid or isotonic. Configuration and runtime lineage are written to the run manifest.

**Evaluation:** review the [real-data credit validation report](lendingclub/validation_report.md) for uncertainty, explanations, stability and decision economics; view the separate generated synthetic report for ranking, probability reliability and loss results, plus the SQL reconciliation. The holdout is used for evaluation only, not tuning. Synthetic data reflect assumptions, not observed performance; real-credit mode introduces accepted-loan and censoring/selection limitations and cannot validate a production 12-month PD.

**Governance gates:** point-in-time data and outcome definition, independent challenge, data quality reports, segment stability, calibration intervals, fairness assessment where lawful and relevant, model approval, monitoring and controlled retraining. Operational acceptance thresholds require business and risk owner approval. No automated customer decision is implemented.

**Artifact security:** serialized joblib models are local outputs; only load artifacts you trust. Never publish borrower-level data, private models or source CSVs. 
