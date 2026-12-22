# V2.1 credit validation experiment

## Prespecified evaluation

The question is whether a credit-event classifier can support transparent retrospective portfolio screening. Development uses disjoint origination-month cohorts for training, calibration, model/transform selection and evaluation (approximately 55/15/15/15% of months, not of records). All candidates use the same seven origination features and the same cohort partitions. Models: logistic regression, histogram gradient boosting, XGBoost (CPU) and LightGBM. Compare raw, sigmoid and isotonic probability outputs. Champion selection minimizes Brier score on selection data, not final-test performance. A fixed training-prevalence probability is also reported as a no-skill holdout Brier reference. Test metrics for every candidate are disclosed for diagnostics only.

This is a fixed protocol, not an exhaustive hyperparameter competition, a randomized benchmark or independent production model certification. The terminal-outcome LendingClub experiment is retrospective: it does not reconstruct the exact labels or covariates that would have been known at historical training dates.

## Public source and target

The actual-data case uses the [CodeSignal public LendingClub accepted-loan mirror](https://huggingface.co/datasets/codesignal/lending-club-loan-accepted) (publisher labels CC0-1.0), identified by pinned source revision and SHA-256 in the validation manifest. The same historical dataset is commonly attributed to the [Kaggle LendingClub archive](https://www.kaggle.com/datasets/wordsforthewise/lending-club). No source records are republished in this repository. The archive is historic, not a current banking portfolio and not Iranian customer data.

The source profile is computed by reading only IDs for record counting, origination/payment/credit-pull month fields for aggregate ranges, and outcome status for counts. The latest payment month is March 2019; latest credit-pull month is April 2019. March 31, 2019 is an explicit conservative maturity-screening assumption, **not an independently verified historical status-as-of snapshot**. Only resolved 36-month loans originated at least 39 months before that date enter the study. Footer/invalid records are excluded by date/amount/outcome and missing-ID checks. Nonstandard, unresolved, and 60-month loans are excluded. Rows are not sampled for the reported full-archive run. The target is terminal charge-off among resolved mature accepted loans. It is not 12-month PD or a regulator-approved default definition; the accepted-only and maturity selection limit generalization. A real 12-month study needs event time, censoring treatment and decision-time controls.

## Diagnostics

1. **Uncertainty:** 250 month-cluster bootstrap repetitions, resampling origination months within the final holdout. Percentile intervals are conditional on fixed fitted models; training/selection uncertainty is not included. Do not equate small intervals with external validity.
2. **Vintage stability:** quarterly AUC, Brier, mean predicted probability and observed event rate. PSI bins originate in the selection prediction distribution, with additive 0.5 smoothing for empty bin counts. Do not mandate arbitrary PSI/KS thresholds.
3. **Global explainability:** repeatedly permute each original feature through the entire fixed preprocessing/model/calibration pipeline on a deterministic holdout subsample of up to 10,000 rows. Measure AUC degradation and repeat SD. This is global predictive dependence, not causal influence, a compliant adverse-action reason code, or a borrower-level explanation.
4. **Screening economics:** illustrative non-event contribution of 12% of origination notional and event loss of 45%. Compare approve-all, algebraic break-even threshold, selection-cohort value-maximizing threshold and approve-none. Threshold selection precedes holdout evaluation. Observed outcomes are used only to compute a retrospective proxy, not actual realized profits or causal savings. The experiment ignores price variability, balance/recovery timing, capital/funding costs and rejected applicants.

## Reproduce the actual-data case

The CSV is approximately 1.675 GB. Download directly from the pinned public source, check its hash, and keep it outside Git.

```bash
pip install -r requirements-ml-cpu.lock  # tested Linux CPU direct dependency versions
mkdir -p data/raw
curl -L 'https://huggingface.co/datasets/codesignal/lending-club-loan-accepted/resolve/c435da047e81f2875a23827c1548f5083a33d178/accepted_2007_to_2018Q4.csv' -o data/raw/lendingclub_public.csv
sha256sum data/raw/lendingclub_public.csv
# expected: 3eae03c28fd9d2e8a076ebeb73507e8d4d0f44d90500decdb0936e0933d1f36a
python profile_lendingclub.py data/raw/lendingclub_public.csv data/raw/source_profile.json
python validate_credit.py --credit-file data/raw/lendingclub_public.csv \
  --snapshot-date 2019-03-31 \
  --source-url 'https://huggingface.co/datasets/codesignal/lending-club-loan-accepted/resolve/c435da047e81f2875a23827c1548f5083a33d178/accepted_2007_to_2018Q4.csv' \
  --snapshot-basis 'Conservative March 2019 maturity screen; latest payment March, credit pull April; not a certified as-of snapshot' \
  --source-profile data/raw/source_profile.json --boosted \
  --bootstrap-replicates 250 --output reports/lendingclub-validation
```

On other platforms use `requirements-ml.txt` if CPU-specific wheels are unavailable; compare runtime versions. On a constrained computer, run the synthetic demo first. The full actual-data experiment uses CPU and may take several minutes; no GPU or paid service is required. Do not interpret outputs from a first-N row sample as comparable to the full-archive results.

The lightweight validation demo is offline:

```bash
python validate_credit.py --demo --bootstrap-replicates 60 --output reports/validation-demo
```

Only aggregate artifacts and charts are emitted by the validation CLI. The main V2 pipeline separately demonstrates liquidity, market, SQL and optional R; its synthetic results must not be presented as actual LendingClub portfolio performance.

## References

- [Scikit-learn: probability calibration](https://scikit-learn.org/stable/modules/calibration.html)
- [Scikit-learn: permutation feature importance](https://scikit-learn.org/stable/modules/permutation_importance.html)
- [Scikit-learn: common modeling pitfalls and leakage](https://scikit-learn.org/stable/common_pitfalls.html)
- [Basel Framework: IRB risk components](https://www.bis.org/committees/bcbs/basel-framework/standard/cre/32/inforce/2023-01-01/published/2020-03-27)

References guide good practice; the study does not claim their requirements are fully implemented.
