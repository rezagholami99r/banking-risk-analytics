"""Full pipeline (phases 1–5)."""
from __future__ import annotations

from src.common.config_loader import load_config, resolve_paths
from src.common import db_loader
from src.ingestion.credit_loader import load_credit_data
from src.ingestion.liquidity_generator import generate as generate_liquidity
from src.credit_risk.eda import run_eda
from src.credit_risk.train_pd_model import train_all
from src.credit_risk.evaluation import evaluate_all
from src.credit_risk.expected_loss import compute_expected_loss
from src.liquidity_risk.deposit_behavior import analyze as analyze_deposits
from src.liquidity_risk.lcr_nsfr import compute as compute_lcr_nsfr
from src.liquidity_risk.stress_sensitivity import analyze_stress as liquidity_stress
from src.market_risk.historical_var import compute_var
from src.market_risk.stress_scenarios import run_stress as market_stress
from src.reporting.build_report import build as build_report


def main() -> None:
    cfg = load_config()
    paths = resolve_paths(cfg)

    print("=== Phase 1: data ingestion ===")
    credit_df = load_credit_data(cfg)
    deposit_df = generate_liquidity(cfg)
    db_loader.create_schema(cfg, paths)
    db_loader.load_dataframe(credit_df, "credit_customers", cfg, paths)
    db_loader.load_dataframe(deposit_df, "deposit_transactions", cfg, paths)

    print("\n=== Phase 2: credit risk ===")
    run_eda(cfg)
    train_all(cfg)
    evaluate_all(cfg)
    compute_expected_loss(cfg)

    print("\n=== Phase 3: liquidity risk ===")
    analyze_deposits(cfg)
    compute_lcr_nsfr(cfg)
    liquidity_stress(cfg)

    print("\n=== Phase 4: market risk ===")
    compute_var(cfg)
    market_stress(cfg)

    print("\n=== Phase 5: reporting ===")
    build_report(cfg)

    print("\nPipeline complete.")


if __name__ == "__main__":
    main()