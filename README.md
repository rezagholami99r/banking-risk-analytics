# Banking Risk Analytics · V2.0

**A reproducible banking risk research portfolio** | Python · SQL · R · model validation · ALM stress testing

**Reza Gholami** · Banking, finance and data analytics

Modeling credit event risk is only the first step: risk teams need reliable probability estimates, exposure-weighted loss, funding resilience and actionable portfolio evidence. This project implements three independent cases from data contracts and modeling to validation, SQL reconciliation and a management-ready report.

> **Research and portfolio demonstration, not a production credit decision system or regulatory submission.** The tracked run uses synthetic credit, deposit and market data. Credit amounts are USD; the separate liquidity and market cases are IRR. They are not the same bank or a consolidated portfolio.

[**Open the generated management report**](docs/demo/final_report.md) · [Run manifest](docs/demo/manifest.json) · [Methodology](docs/methodology.md) · [Model card](docs/model_card.md) · [Data dictionary](docs/data_dictionary.md)

## Demonstration results

The following figures are derived from the tracked 12,000-origination **synthetic** run (seed 42), not claimed empirical results:

| Risk case | Generated finding |
|---|---|
| Credit | Logistic regression + sigmoid calibration selected before the final holdout; OOT AUC ≈ 0.790, KS ≈ 0.462, Brier ≈ 0.152 |
| Credit loss | 1,820 holdout originations, loan-level probability and assumed LGD/EAD; 11.76% illustrative loss proxy / origination amount |
| Liquidity | Base LCR 185.6%, severe runoff 67.1%; modeled shortfall IRR 14.65bn; NSFR 126.1% under stated factors |
| Market | 99% one-day portfolio VaR ≈ 2.17% of long notional; adverse combined equity/FX shock −13.0% |

![Credit holdout ROC, reliability and risk segments](docs/demo/figures/credit.png)

<details>
<summary>Liquidity and market risk visuals</summary>

![Liquidity stress and deposit stock evolution](docs/demo/figures/liquidity.png)

![Portfolio VaR backtest and stress P&L](docs/demo/figures/market.png)

</details>

## What this demonstrates

| Workstream | Design and controls |
|---|---|
| Credit | Application feature contract, time-based train/calibration/selection/test cohorts, logistic and boosted baselines, raw/isotonic/sigmoid comparisons, Brier-led selection, independent holdout, risk bands and policy trade-offs, loan-level loss and concentration |
| Liquidity | Synthetic single-currency reconciled balance sheet and monthly deposit stock-flow, haircuts and eligibility assumptions, capped inflows, LCR/NSFR, runoff sensitivity |
| Market | Position-weighted historical VaR and expected shortfall, prior-only rolling forecasts, nonoverlapping realization windows, explicit equity/FX stress exposures |
| Engineering | YAML assumptions, one-command pipeline, data quality checks, local-only private artifacts, SQLite reconciliation, unit/integration tests, CI definition, generated Markdown and visuals |
| R | Independent numeric logistic sanity-check baseline on the exact exported training and holdout cohorts; optional, separate from Python execution |

## Architecture

```mermaid
flowchart LR
    A[Credit input: demo or local LendingClub] --> C[Data contract and time cohorts]
    C --> D[Train / calibrate / select]
    D --> E[Holdout: model risk and loss]
    E --> F[SQLite reconciliation]
    G[IRR deposit stock and funding] --> H[LCR / NSFR / runoff stress]
    I[Market price input or demo] --> J[Position-weighted VaR / ES / backtest]
    E --> K[Generated report and charts]
    F --> K
    H --> K
    J --> K
    C --> L[Optional R baseline]
```

## Quickstart

Requires Python 3.11+ (tracked run: Python 3.12). POSIX commands:

```bash
git clone --branch v2-professional-upgrade https://github.com/rezagholami99r/banking-risk-analytics.git
cd banking-risk-analytics
python -m venv .venv
source .venv/bin/activate
pip install -r requirements-demo.lock
python -m unittest discover -v
python run_all.py --demo --output reports/demo-run
```

On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1`. The demo requires no downloaded source data or network calls. Use a new or empty output folder per run.

The report is generated at `reports/demo-run/final_report.md`, alongside figures, aggregate CSVs and a provenance manifest. Borrower-level scores, model artifacts and SQLite are local-only and must not be published. The snapshot versions in the lock file match the demonstrated direct dependencies; transitive dependencies can still vary. See manifest for the run's core environment.

### Optional real-data experiment

Acquire the [LendingClub accepted-loan dataset](https://www.kaggle.com/datasets/wordsforthewise/lending-club) separately, subject to its terms. Supply the known observation date for your actual data snapshot; **do not simply copy a guessed date**.

```bash
python run_all.py --credit-file data/raw/accepted_2007_to_2018Q4.csv.gz \
  --snapshot-date YYYY-MM-DD --output reports/lendingclub-run
```

This mode estimates terminal charge-off among mature, resolved 36-month accepted loans. It is not a 12-month regulatory PD and has selection and censoring limitations. The complete pipeline was tested with a 3,000-row synthetic LendingClub-shaped contract fixture, not the actual downloaded dataset. A first-N row sample may not represent the full history.

To add XGBoost and LightGBM candidates, install `requirements-ml.txt` and pass `--boosted`. These candidates are optional and have not been run in the tracked baseline. For observed market prices, pass `--market-csv data/raw/prices.csv`; columns are date, equity_price, fx_price in IRR per unit. Validate the data provenance independently; no silent fallback occurs.

### Optional R cross-check

```bash
Rscript R/credit_risk_model.R reports/demo-run
```

This separate base-R logistic baseline uses the same train/test cohorts and numeric features, but not the Python champion's categorical features or calibration. Its metrics are not claimed in the tracked Python run.

## Project structure

- `src/ingestion/` — validated input contract and synthetic origination generation
- `src/credit_risk/` — probability development, validation, exposure economics
- `src/liquidity_risk/` — balance sheet, deposit history and stress
- `src/market_risk/` — historical risk, rolling forecasts and stress
- `src/reporting/` — report generation
- `src/common/`, `sql/` — SQLite load and reconciliation
- `R/`, `tests/`, `.github/workflows/` — cross-check and quality controls
- `docs/demo/` — curated synthetic report, figures and aggregate evidence (no private records)

## Limitations and controls

No regulatory compliance or real-bank performance is claimed. Default target, timing, data lineage, concentration, capital and loss accounting are distinct concepts. The project deliberately avoids treating lifetime charge-off as 12-month PD, mixing USD/IRR, inventing a rate shock without cash-flow durations, or reporting synthetic prices as actual TEDPIX/FX observations. Actual production use requires independent model validation, data availability checks, monitoring and jurisdiction-specific risk policies.

V1 described the repository as MIT-licensed; no separate license file was present. V2 does not make a new licensing decision.

**Contact:** Reza Gholami | [GitHub profile](https://github.com/rezagholami99r)
