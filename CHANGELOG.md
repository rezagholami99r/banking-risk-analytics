# Changelog

## 2.0

- Rebuilt credit development around chronological cohorts, candidate calibration, proper KS handling and exposure-level loss proxies; separate real-data target with explicit limitations.
- Reconciled single-currency liquidity stock/flow balance sheet; capped inflows and haircut-adjusted HQLA; transparent NSFR and runoff scenarios.
- Explicit portfolio positions, historical VaR/ES, rolling backtest and stress.
- SQLite reconciliation, optional same-cohort R cross-check, reproducible synthetic report, quality tests and CI workflow.
- Replaced the original entry point and removed obsolete V1 implementations from this branch; the main branch retains V1 unchanged.
