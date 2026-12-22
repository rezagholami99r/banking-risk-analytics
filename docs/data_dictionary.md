# Data dictionary

| Field | Unit / type | Definition |
|---|---|---|
| loan_id | string | Unique source or synthetic origination ID; never a feature |
| issue_date | month | Origination cohort; split key |
| facility_amount | USD | Origination amount; EAD proxy |
| annual_income | USD/year | Reported annual income, not monthly income |
| debt_to_income | percentage points | Reported DTI, e.g. 20 means 20% |
| credit_score | score | Lower FICO range or synthetic analog |
| employment_length | years | Parsed employment duration |
| loan_purpose | categorical | Origination reason |
| home_ownership | categorical | Housing status |
| default_flag | 0/1 | Synthetic 12-month event or real terminal charge-off indicator; see manifest |
| PD_proxy | 0–1 | Model output for identified target; never assume real 12-month PD |
| LGD_assumption | 0–1 | Scenario loss-given-default constant |
| EAD_proxy | USD | Origination amount, not actual outstanding balance |
| EL_proxy | USD | Per-exposure PD proxy × LGD assumption × EAD proxy |
| opening_IRR/inflow_IRR/withdrawal_IRR/closing_IRR | IRR | Segment stock and monthly flows; closing = opening + inflows − withdrawals |
| HQLA | IRR | Assumed eligible liquid assets after haircut / cap |
| net_outflows | IRR | Modeled 30-day stressed cash outflows less capped eligible inflows |
| ASF/RSF | IRR | Weighted synthetic funding/asset balances |
| LCR/NSFR | ratio | Illustrative liquidity/funding coverage ratios |
| equity_price/fx_price | positive IRR/unit | Optional price input; unique dates, no forward fill |
| VaR_IRR, ES_IRR | IRR | Historical portfolio loss quantile and mean empirical tail |
| pnl_IRR | IRR | Scenario P&L on explicit long notionals |

The CSV outputs preserve units in headers or metadata; credit and ALM/market are independent cases. Never sum USD and IRR values. The real-input mode requires a snapshot date and validates essential columns, duplicate IDs and usable classes.

## V2.1 credit validation outputs

| Field | Unit | Definition |
|---|---|---|
| lower_95 / upper_95 | metric units | Conditional month-bootstrap percentile limits |
| PSI_vs_selection | nonnegative | Score-distribution divergence using selection-cohort quantile bins; descriptive only |
| calibration_gap | probability points | Mean probability minus observed event rate by holdout origination quarter |
| mean_AUC_drop | AUC units | Holdout AUC change from repeated raw-feature permutation through the fixed champion |
| fixed_cutoff | probability (or sentinel -1) | Policy threshold determined using selection cohort or algebra; -1 denotes no eligibility |
| eligible_share | 0–1 | Share of already accepted holdout applicants fitting the hypothetical screen |
| modeled_loss_proxy_USD | USD | Event probability × assumed LGD × eligible origination notional |
| expected_contribution_proxy_USD | USD | Probability-weighted hypothetical outcome contribution under stated margin/LGD |
| outcome_based_contribution_proxy_USD | USD | Hypothetical contribution replacing probability with observed terminal status; not actual profit |

See the [validation protocol](validation_protocol.md) for precise assumptions and limitations.
