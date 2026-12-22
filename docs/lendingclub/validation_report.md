# Credit portfolio validation | Risk committee case

**Research case only. Not a production score, accepted lending policy, accounting reserve or regulatory model.**

## 1 | Decision and evidence

**Data:** LendingClub accepted-loan public archive (pinned mirror); 618,584 eligible originations. Target: Terminal charge-off among resolved mature 36-month loans; not a fixed-horizon PD. Snapshot cut: 2019-03-31. Currency: USD.

**Decision under review:** can an origination event model distinguish risks, produce reasonably calibrated probabilities and support a transparent exposure-screening scenario?

**Model:** LogisticRegression with raw calibration. Selected on a dedicated pre-holdout cohort. On 340,417 later holdout originations: AUC 0.627, KS 0.184, Brier 0.123, average prediction 13.69% versus observed 14.82%.

**No-skill probability reference:** a constant predicted probability equal to the training event rate (11.27%) has holdout Brier 0.127. Champion Brier skill relative to that reference is +3.3%. This is a fixed prior-rate benchmark, not a production acceptance criterion.

**Interpretation:** discrimination and calibration are separate. AUC 0.627 should not be treated as sufficient evidence for lending approval. Mean probability differs from observed outcomes by -1.13 percentage points (conditional month-bootstrap interval -1.42 to -0.81 pp). Treat the model as a research challenger; require independent validation and improvement before any operational use.

Holdout notional: USD 4,339,834,550; expected loss proxy rate 6.04% at assumed 45% LGD.

**Policy decision scenario:** relative to screening no exposures out, the cutoff fixed on the selection cohort (0.214) retains 93.0% of holdout originations. Their observed event rate is 14.07% (overall holdout 14.82%). The outcome-based contribution proxy changes by USD 8,199,188 under the hypothetical economics below. This is not a realized saving or causal recommendation.

**Decision gates:** use this as a basis for challenger analysis; do not deploy until the target is matched to the business horizon, exposure/recovery inputs are verified, rejected-applicant bias and compliance are addressed, and an independent reviewer approves calibration, stability, fairness and operational controls.

## 2 | Data provenance and evaluation design

Data source and observation assumptions are recorded in [manifest.json](manifest.json).

Accepted loans only; excludes unresolved and other statuses, introducing selection bias. Maturity cutoff is a declared screening assumption, not a certified historical status snapshot. No event-time history was supplied.

Snapshot basis: Conservative March 2019 maturity screen; latest payment month March 2019, latest credit-pull month April 2019; terminal label snapshot not independently certified and not a historical as-of reconstruction.

| split | rows | start | end | observed_rate |
|---|---|---|---|---|
| train | 31154 | 2007-06-01 | 2012-01-01 | 11.27% |
| calibration | 74409 | 2012-02-01 | 2013-05-01 | 13.20% |
| selection | 172604 | 2013-06-01 | 2014-08-01 | 12.85% |
| test | 340417 | 2014-09-01 | 2015-12-01 | 14.82% |

### All candidates on the untouched final holdout

| model | calibration | AUC | KS | PR_AUC | Brier | LogLoss | mean_probability | observed_rate |
|---|---|---|---|---|---|---|---|---|
| LogisticRegression | raw | 0.627 | 0.184 | 0.210 | 0.123 | 0.408 | 0.137 | 0.148 |
| LogisticRegression | isotonic | 0.627 | 0.183 | 0.207 | 0.123 | 0.408 | 0.138 | 0.148 |
| LogisticRegression | sigmoid | 0.627 | 0.184 | 0.210 | 0.123 | 0.407 | 0.137 | 0.148 |
| HistGradientBoosting | raw | 0.621 | 0.181 | 0.201 | 0.124 | 0.409 | 0.133 | 0.148 |
| HistGradientBoosting | isotonic | 0.620 | 0.180 | 0.199 | 0.124 | 0.409 | 0.138 | 0.148 |
| HistGradientBoosting | sigmoid | 0.621 | 0.181 | 0.201 | 0.124 | 0.409 | 0.138 | 0.148 |
| XGBoost | raw | 0.624 | 0.181 | 0.204 | 0.124 | 0.408 | 0.135 | 0.148 |
| XGBoost | isotonic | 0.623 | 0.181 | 0.202 | 0.123 | 0.408 | 0.139 | 0.148 |
| XGBoost | sigmoid | 0.624 | 0.181 | 0.204 | 0.124 | 0.408 | 0.139 | 0.148 |
| LightGBM | raw | 0.619 | 0.174 | 0.201 | 0.124 | 0.410 | 0.134 | 0.148 |
| LightGBM | isotonic | 0.618 | 0.174 | 0.199 | 0.124 | 0.409 | 0.138 | 0.148 |
| LightGBM | sigmoid | 0.619 | 0.174 | 0.201 | 0.124 | 0.409 | 0.138 | 0.148 |

Champion was decided by selection-cohort Brier score, with AUC as tiebreaker; all final holdout results are disclosed but not used for retuning.

![Out-of-time credit diagnostics](figures/credit.png)

## 3 | Uncertainty and through-time stability

95% percentile bootstrap intervals conditional on the fitted model, resampling 16 origination month clusters (250 valid repetitions). This does not account for training/model-selection uncertainty; a small number of time clusters limits precision.

| metric | point | lower_95 | upper_95 |
|---|---|---|---|
| AUC | 0.6271 | 0.6246 | 0.6298 |
| Brier | 0.1233 | 0.1212 | 0.1254 |
| mean_probability_minus_event_rate | -0.0113 | -0.0142 | -0.0081 |
| EL_proxy_rate | 0.0604 | 0.0598 | 0.0612 |

Quarterly score distribution PSI uses fixed bins derived solely from the selection cohort. PSI is descriptive, not an automatic model rejection threshold. AUC is unavailable when only one event class is present.

| vintage | loans | observed_event_rate | mean_probability | calibration_gap | AUC | Brier | PSI_vs_selection |
|---|---|---|---|---|---|---|---|
| 2014Q3 | 7371 | 14.16% | 13.36% | -0.80% | 0.647 | 0.1181 | 0.0107 |
| 2014Q4 | 50020 | 14.53% | 14.09% | -0.43% | 0.623 | 0.1214 | 0.0143 |
| 2015Q1 | 56568 | 14.83% | 13.96% | -0.87% | 0.625 | 0.1235 | 0.0089 |
| 2015Q2 | 64222 | 15.38% | 13.80% | -1.58% | 0.624 | 0.1273 | 0.0051 |
| 2015Q3 | 73567 | 14.58% | 13.49% | -1.08% | 0.632 | 0.1214 | 0.0025 |
| 2015Q4 | 88669 | 14.82% | 13.38% | -1.44% | 0.628 | 0.1233 | 0.0032 |

## 4 | Explainability

Permutation importance shuffles one original feature at a time through the fixed preprocessing/model/calibrator pipeline. AUC loss measures predictive dependence on that feature; correlated predictors may substitute for each other. Repeat SD is not a causal uncertainty interval. No individual applicant reason codes are produced.

| feature | mean_AUC_drop | std_AUC_drop | holdout_rows | repeats |
|---|---|---|---|---|
| credit_score | 0.078 | 0.006 | 10000 | 5 |
| annual_income | 0.027 | 0.003 | 10000 | 5 |
| loan_purpose | 0.023 | 0.004 | 10000 | 5 |
| facility_amount | 0.008 | 0.003 | 10000 | 5 |
| debt_to_income | 0.005 | 0.001 | 10000 | 5 |
| home_ownership | 0.001 | 0.000 | 10000 | 5 |
| employment_length | 0.000 | 0.001 | 10000 | 5 |

## 5 | Screening economics and risk trade-offs

Illustrative non-event net contribution 12% of origination notional; event loss 45%. The break-even probability follows margin / (margin + LGD). A second threshold maximizes the retrospective proxy on the separate selection cohort only. No rejected applicants, funding costs, time discounting, regulatory capital or observed profit are modeled.

| policy | fixed_cutoff | holdout_originations | eligible_loans | eligible_share | eligible_EAD_USD | modeled_loss_proxy_USD | observed_event_rate | expected_contribution_proxy_USD | outcome_based_contribution_proxy_USD |
|---|---|---|---|---|---|---|---|---|---|
| approve_all | 1.000 | 340417 | 340417 | 100.0% | 4,339,834,550 | 262,278,900 | 14.82% | 188,560,207 | 164,432,306 |
| economic_break_even | 0.211 | 340417 | 313448 | 92.1% | 3,977,713,950 | 223,269,270 | 13.97% | 194,517,932 | 173,243,171 |
| selection_value_max | 0.214 | 340417 | 316709 | 93.0% | 4,018,465,650 | 227,160,141 | 14.07% | 194,479,700 | 172,631,493 |
| approve_none | -1.000 | 340417 | 0 | 0.0% | 0 | 0 | nan% | 0 | 0 |

![Stability, global explanation and screening economics](figures/diagnostics.png)

## 6 | Model governance follow-through

1. Validate event definition and availability at the decision date; assemble point-in-time cohorts and documented maturity/censoring policy.

2. Investigate calibration gaps by vintage / product with uncertainty. Establish monitoring frequency, drift triggers and ownership before deployment.

3. Challenge feature stability, correlated-feature effects, population representativeness and regulatory/fair-lending constraints. Model discrimination is not enough.

4. Run shadow policy and independent validation on newly available data with actual margin, recoveries, exposure at default and decision alternatives before approving a production rule.

Aggregate CSV evidence is included with this report. Source rows, predictions and fitted models are not distributed.
