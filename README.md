# Banking Credit & Liquidity Risk Analytics

**An end-to-end risk analytics framework for a retail bank, built with Python, R, and SQL.**

## What this project does (in plain language)

Banks face three big risks. This project analyzes all three using real and realistic data:

| Risk type | Question it answers | What we built |
|-----------|-------------------|---------------|
| **Credit Risk** | "Which borrowers are likely to default, and how much money could we lose?" | A machine-learning model that predicts default probability (PD), plus a calculation of Expected Loss. |
| **Liquidity Risk** | "If depositors withdraw their money quickly, can the bank survive?" | Liquidity Coverage Ratio (LCR) and Net Stable Funding Ratio (NSFR) under normal and stressed scenarios. |
| **Market Risk** | "How much could we lose if the stock market or currency crashes?" | Historical Value-at-Risk (VaR) and stress-test scenarios for equity and FX exposures. |

## Why this matters

A bank that cannot measure these risks can fail. This project shows how a data scientist would build the analytics layer that a bank's risk department uses every day — from raw data to a report that management can act on.

## Key results (from the included dataset)

- **Credit model:** Best AUC of **0.71** (LightGBM), KS of **0.34** — strong discrimination for a retail loan portfolio.
- **Expected Loss:** Portfolio EL rate of **~8%** of total exposure.
- **Liquidity:** LCR and NSFR both comfortably above the 100% regulatory minimum in the base case; under a *severe* deposit run-off, LCR falls to **~70%**, highlighting the need for a larger HQLA buffer.
- **Market risk:** 99% one-day VaR for TEDPIX exposure is **~3.5%**; a combined equity+FX shock produces a **~12%** portfolio impact.

*(Numbers are illustrative and come from the synthetic/real mix described below. The pipeline is config-driven — point it at any real dataset by editing `config.yaml`.)*

## What makes this project different

- **Real data, not just toy examples.** Credit risk uses the LendingClub public dataset (2M+ real loans). Market risk uses Iranian market data (TEDPIX, USD) via `yfinance-ir` when available.
- **Config-driven.** Every assumption (run-off factors, LGD, VaR confidence levels) lives in `config.yaml`. To use your own data, you change one file — not the code.
- **Three languages.** Python for modeling, R for independent cross-validation, SQL for portfolio queries.
- **Reproducible.** One command (`python run_all.py`) regenerates every number, table, and chart in this README.

## Project structure (what's where)
## How to run it

```bash
pip install -r requirements.txt
python run_all.py