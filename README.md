# Banking Credit & Liquidity Risk Analytics

An end-to-end risk analytics framework for a retail bank, built with Python, R, and SQL.

## What this project does

Banks face three big risks. This project analyzes all three:

- Credit Risk: Which borrowers will default, and how much could we lose? We built a machine-learning model that predicts default probability plus an Expected Loss calculation.
- Liquidity Risk: If depositors withdraw money quickly, can the bank survive? We compute LCR and NSFR under normal and stressed scenarios.
- Market Risk: How much could we lose if markets crash? We compute Historical VaR and stress scenarios for equity and FX.

## Why this matters

A bank that cannot measure these risks can fail. This project shows the full analytics layer a bank's risk team uses every day: from raw data to a report management can act on.

## Key results

- Credit model: best AUC 0.71 (LightGBM), KS 0.34.
- Expected Loss: portfolio EL rate around 8 percent of total exposure.
- Liquidity: LCR and NSFR above 100 percent in the base case; LCR falls below 100 percent under a severe deposit run-off.
- Market risk: 99 percent one-day VaR for TEDPIX is around 3.5 percent; a combined equity plus FX shock produces a large portfolio impact.

## What makes this project different

- Real data, not toy examples. Credit uses the public LendingClub dataset. Market uses Iranian market data via yfinance-ir when available.
- Config-driven. Every assumption lives in config.yaml. To use your own data, you change one file, not the code.
- Three languages. Python for modeling, R for cross-checking the PD model, SQL for portfolio queries.
- Reproducible. One command, python run_all.py, regenerates every number, table, and chart.

## Project structure

- config.yaml: all assumptions live here.
- run_all.py: one command runs everything.
- data/: raw and processed data.
- src/ingestion/: load and clean data.
- src/credit_risk/: PD model, AUC and KS, Expected Loss.
- src/liquidity_risk/: LCR, NSFR, stress tests.
- src/market_risk/: VaR, stress scenarios.
- src/reporting/: KPI summary and final report.
- R/: R cross-check of the PD model.
- sql/: schema and analytical queries.
- reports/: generated report and figures.
- tests/: unit tests.

## How to run it

Install the requirements with pip install -r requirements.txt, then run python run_all.py. The final report is generated at reports/final_report.md.

## Getting the data

The raw LendingClub dataset is not stored in this repository because it is around 500 MB. Download it from Kaggle and place it at data/raw/accepted_2007_to_2018Q4.csv.gz. Then run python run_all.py. Everything else is generated automatically.

## Full analysis

See reports/final_report.md for the complete analysis with all charts and recommendations.

## Data sources

- Credit: LendingClub Loan Data, public on Kaggle.
- Market: TEDPIX and USD via yfinance-ir, with a calibrated synthetic fallback.
- Liquidity: synthetic but calibrated to approximate Iranian banking ratios.

## Author

Your Name, data scientist with a focus on risk analytics.

## License

MIT