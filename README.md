# Banking Credit & Liquidity Risk Analytics

An end-to-end risk analytics framework for a retail bank, built with Python, R, and SQL.

## What this project does

Banks face three big risks. This project analyzes all three, from raw data to a management-ready report:

- **Credit Risk** — Which borrowers are likely to default, and how much could we lose? We build a machine-learning model that predicts default probability (PD), evaluate it with AUC and KS, and compute Expected Loss (PD × LGD × EAD).
- **Liquidity Risk** — If depositors withdraw their money quickly, can the bank survive? We analyze deposit behavior, compute the Liquidity Coverage Ratio (LCR) and Net Stable Funding Ratio (NSFR), and stress-test them under deposit run-off scenarios.
- **Market Risk** — How much could we lose if markets crash? We compute Historical Value-at-Risk (VaR) and Expected Shortfall for equity and FX exposures, and run stress scenarios.

## Why this matters

A bank that cannot measure these risks can fail. This project shows the full analytics layer a bank's risk team uses every day: data ingestion, modeling, validation, stress testing, and reporting.

## Key results

- **Credit model:** best AUC 0.71 (LightGBM), KS 0.34 — strong discrimination for a retail loan portfolio.
- **Expected Loss:** portfolio EL rate around 8% of total exposure.
- **Liquidity:** LCR and NSFR both above the 100% regulatory minimum in the base case; LCR falls below 100% under a severe deposit run-off, showing the need for a larger HQLA buffer.
- **Market risk:** 99% one-day VaR for TEDPIX is around 3.5%; a combined equity and FX shock produces a large portfolio impact.

Numbers are illustrative and come from the data mix described below. The pipeline is config-driven: point it at any real dataset by editing `config.yaml`.

## What makes this project different

- **Real data, not toy examples.** Credit risk uses the public LendingClub dataset (millions of real loans). Market risk uses Iranian market data (TEDPIX, USD) via `yfinance-ir` when available.
- **Config-driven.** Every assumption (run-off factors, LGD, VaR confidence levels) lives in `config.yaml`. To use your own data, you change one file — not the code.
- **Three languages.** Python for modeling, R for independent cross-validation of the PD model, SQL for portfolio queries.
- **Reproducible.** One command (`python run_all.py`) regenerates every number, table, and chart.

## Project structure

- `config.yaml` — all assumptions live here.
- `run_all.py` — one command runs the full pipeline.
- `data/` — raw and processed data.
- `src/ingestion/` — load and clean data.
- `src/credit_risk/` — PD model, AUC/KS, Expected Loss.
- `src/liquidity_risk/` — LCR, NSFR, stress tests.
- `src/market_risk/` — VaR, stress scenarios.
- `src/reporting/` — KPI summary and final report.
- `R/` — R cross-check of the PD model.
- `sql/` — schema and analytical queries.
- `reports/` — generated report and figures.
- `tests/` — unit tests.

## How to run it

Install dependencies and run the full pipeline:

    pip install -r requirements.txt
    python run_all.py

The pipeline generates a final report at `reports/final_report.md`.

## Getting the data

The LendingClub dataset (~500 MB) is not committed to this repository. Download it from [Kaggle](https://www.kaggle.com/datasets/wordsforthewise/lending-club) and place it at:

    data/raw/accepted_2007_to_2018Q4.csv.gz

Then run the pipeline. Everything else — the database, processed files, figures, and report — is generated automatically.

## Full analysis

See [Key results](#key-results) for an illustrative summary. To generate the full report locally, see [Getting the data](#getting-the-data) and [How to run it](#how-to-run-it).

## Data sources

- **Credit:** [LendingClub public dataset](https://www.kaggle.com/datasets/wordsforthewise/lending-club) (Kaggle).
- **Market:** TEDPIX and USD via `yfinance-ir`; falls back to a calibrated synthetic series when unavailable.
- **Liquidity:** synthetic, calibrated to approximate Iranian banking ratios. No public loan-level deposit dataset exists; this limitation is documented in `config.yaml`.

## Author

Reza Gholami — Data Scientist focused on banking & Finance risk analytics.

## License

MIT