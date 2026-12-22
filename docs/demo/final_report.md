# Banking Risk Analytics | Management report

**Illustrative research portfolio, not a bank risk report or investment recommendation.**

Credit source: Synthetic USD originations; no actual customer records. Target: Simulated 12-month binary default event. Credit monetary values are in USD. Liquidity and market are independent IRR scenarios; never aggregate currencies or business units.

Market observations: Synthetic correlated fat-tailed equity/FX returns (not TEDPIX or observed FX). Liquidity inputs: synthetic IRR stock-flow scenario.

## Executive decision brief

- Credit: LogisticRegression (sigmoid) selected on the separate selection cohort (Brier 0.144); untouched test AUC 0.790, KS 0.462, Brier 0.152. The holdout has 1,820 originations and USD 28,483,814 notional; under the assumed LGD, the modeled loss proxy is 11.76% of notional. Investigate exposure-weighted segment differences before revising underwriting.

- Liquidity: base LCR 185.6%; severe-runoff LCR 67.1%, with modeled HQLA shortfall of IRR 14.65bn against the illustrative 100% benchmark. NSFR 126.1% under stated factors. Assess funding mix and buffer actions against the scenario, not a regulatory compliance claim.

- Market: worst of the defined shocks is combined_adverse (-13.0% of long notional). Review position limits and realistic hedging costs; no hedge is prescribed.

## 1 | Credit: origination and loss analytics

| split | rows | start | end | observed_rate |
|---|---|---|---|---|
| train | 6518 | 2015-01-01 | 2018-03-01 | 20.77% |
| calibration | 1841 | 2018-04-01 | 2019-02-01 | 22.71% |
| selection | 1821 | 2019-03-01 | 2020-01-01 | 24.49% |
| test | 1820 | 2020-02-01 | 2020-12-01 | 25.93% |

### Untouched out-of-time model results (raw and calibrated)

| model | calibration | AUC | KS | PR_AUC | Brier | LogLoss | mean_probability | observed_rate |
|---|---|---|---|---|---|---|---|---|
| LogisticRegression | raw | 0.790 | 0.462 | 0.568 | 0.154 | 0.472 | 0.217 | 0.259 |
| LogisticRegression | isotonic | 0.789 | 0.455 | 0.544 | 0.153 | 0.496 | 0.234 | 0.259 |
| LogisticRegression | sigmoid | 0.790 | 0.462 | 0.568 | 0.152 | 0.467 | 0.234 | 0.259 |
| HistGradientBoosting | raw | 0.788 | 0.446 | 0.564 | 0.155 | 0.474 | 0.215 | 0.259 |
| HistGradientBoosting | isotonic | 0.783 | 0.429 | 0.534 | 0.155 | 0.474 | 0.237 | 0.259 |
| HistGradientBoosting | sigmoid | 0.788 | 0.446 | 0.564 | 0.153 | 0.469 | 0.236 | 0.259 |

![Holdout ROC, calibration and segment loss](figures/credit.png)

### Exposure concentration and loss proxy

Top decile of loan exposures represents 23.9% of holdout notional. Different customers have their own estimated probability. LGD and EAD are assumptions, not estimated recovery or current exposure balances.

| loan_purpose | loans | EAD | EL | mean_PD | observed_rate | EL_rate |
|---|---|---|---|---|---|---|
| credit_card | 500 | 8,069,601 | 1,002,329 | 23.58% | 23.40% | 12.42% |
| debt_consolidation | 959 | 15,029,282 | 1,719,213 | 23.04% | 26.07% | 11.44% |
| home_improvement | 181 | 2,797,540 | 299,760 | 23.23% | 29.83% | 10.72% |
| other | 180 | 2,587,391 | 328,114 | 25.46% | 28.33% | 12.68% |

### Risk bands and illustrative policy trade-offs

| risk_band | loans | mean_probability | observed_rate | EAD | EL |
|---|---|---|---|---|---|
| 0.3% to 7.0% | 364 | 4.07% | 5.22% | 4,399,551 | 83,457 |
| 7.0% to 13.7% | 364 | 10.38% | 11.81% | 5,295,001 | 247,353 |
| 13.7% to 23.3% | 364 | 18.33% | 16.76% | 5,534,300 | 459,634 |
| 23.3% to 37.8% | 364 | 30.06% | 36.26% | 6,535,319 | 893,991 |
| 37.8% to 93.3% | 364 | 54.37% | 59.62% | 6,719,643 | 1,664,979 |

Thresholds are fixed from selection-cohort probability quantiles; outcomes below are measured on the holdout, not recommended lending policies.

| threshold | eligible_share | observed_event_rate_eligible | eligible_EAD |
|---|---|---|---|
| 0.177 | 49.2% | 9.60% | 12,138,281 |
| 0.291 | 69.0% | 14.26% | 17,973,408 |
| 0.435 | 84.8% | 19.24% | 23,199,203 |

LGD sensitivity (USD loss proxy):

| LGD_assumption | EL_proxy |
|---|---|
| 25% | 1,860,786 |
| 45% | 3,349,415 |
| 65% | 4,838,044 |

## 2 | Liquidity: stock-flow and funding stress

| scenario | LCR | NSFR | net_outflows | HQLA_shortfall |
|---|---|---|---|---|
| base | 185.6% | 126.1% | 16,072,016,033 | 0 |
| mild | 130.7% | 126.1% | 22,818,716,730 | 0 |
| moderate | 82.1% | 126.1% | 36,312,118,124 | 6,482,703,981 |
| severe | 67.1% | 126.1% | 44,481,640,816 | 14,652,226,674 |

![Liquidity stress and funding stock](figures/liquidity.png)

LCR uses assumed eligible assets with a Level 2A haircut and cap, and capped eligible inflows. NSFR uses explicit asset/funding categories on a reconciled synthetic balance sheet. The 100% comparison is illustrative; eligibility, jurisdictional factors and actual positions are not validated.

## 3 | Market: position-weighted historical simulation

| confidence | horizon_days | VaR_IRR | ES_IRR | VaR_pct | ES_pct | observations |
|---|---|---|---|---|---|---|
| 95% | 1 | 128,827,818 | 179,220,670 | 1.29% | 1.79% | 250 |
| 99% | 1 | 216,832,917 | 236,807,476 | 2.17% | 2.37% | 250 |

| confidence | observations | exceptions | observed_exception_rate | expected_exception_rate |
|---|---|---|---|---|
| 95% | 750 | 36 | 4.80% | 5.00% |
| 99% | 750 | 10 | 1.33% | 1.00% |

![VaR exception review and stress P&L](figures/market.png)

Rolling forecasts use prior information only; exception counts are descriptive, not a regulatory model validation. FX is quoted as IRR per foreign-currency unit. Interest-rate risk is out of scope without instrument cash flows and durations.

## 4 | Controls, assumptions and next decisions

- Independent time cohorts and a separate calibration cohort; model selection does not access the test cohort.

- SQL independently reconciles loss/exposure totals. Credit metrics and three data domains are reproducible from the run inputs.

- Real-credit mode excludes unresolved loans and uses terminal charge-off, not 12-month default; it cannot support Basel IRB or IFRS 9 claims. Synthetic outcomes are generated by explicit assumptions.

- Model monitoring should track calibration, discrimination, missingness, cohort mix and selection drift. Set action thresholds using observed uncertainty and governance, not fixed arbitrary KS cutoffs.

- No production underwriting decision, capital calculation, customer ranking or regulatory submission should rely on these demonstrations.

For methodology see the repository's docs/methodology.md. Run-level provenance: manifest.json.
