"""Historical VaR and Expected Shortfall for the Iranian market.

Tries to fetch real data via yfinance-ir (TEDPIX and USD).
If unavailable, falls back to a realistic synthetic series so the pipeline
can still run end-to-end for demonstration.

VaR definition used: the loss threshold at the given confidence level.
ES definition: the average loss conditional on exceeding VaR.
Both reported as positive loss magnitudes.
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.common.config_loader import load_config, resolve_paths


def _try_fetch_real(cfg):
    """Try to fetch TEDPIX and USD from yfinance-ir. Returns None on failure."""
    try:
        import yfinance_ir as yf
        start = cfg["data"]["market"]["start_date"]
        symbols = cfg["data"]["market"]["symbols"]

        tedpix = yf.Ticker(symbols["tedpix"]).history(start=start)["Close"]
        usd = yf.Ticker(symbols["usd"]).history(start=start)["Close"]

        df = pd.DataFrame({"tedpix": tedpix, "usd": usd}).dropna()
        if len(df) < 100:
            print(f"[market] real data too short ({len(df)} rows) — falling back")
            return None
        print(f"[market] fetched {len(df)} rows of real data via yfinance-ir")
        return df
    except Exception as e:
        print(f"[market] real data unavailable ({e}) — using synthetic fallback")
        return None


def _synthetic_market(cfg, n_days=1200):
    """Realistic synthetic fallback: TEDPIX and USD with fat tails."""
    rng = np.random.default_rng(cfg["project"]["seed"])
    dates = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=n_days)

    # TEDPIX: ~1.5% daily vol, slight positive drift
    tedpix_ret = rng.standard_t(df=5, size=n_days) * 0.015 + 0.0004
    # USD: ~0.8% daily vol, positive drift
    usd_ret = rng.standard_t(df=6, size=n_days) * 0.008 + 0.0003

    tedpix = 2_000_000 * np.exp(np.cumsum(tedpix_ret))
    usd = 500_000 * np.exp(np.cumsum(usd_ret))
    return pd.DataFrame({"tedpix": tedpix, "usd": usd}, index=dates)


def compute_var(cfg=None) -> pd.DataFrame:
    cfg = cfg or load_config()
    paths = resolve_paths(cfg)
    paths["figures"].mkdir(parents=True, exist_ok=True)

    prices = _try_fetch_real(cfg)
    if prices is None:
        prices = _synthetic_market(cfg)

    returns = prices.pct_change().dropna()
    returns.columns = ["tedpix_return", "usd_return"]

    lookback = cfg["market_risk"]["lookback_days"]
    returns_window = returns.tail(lookback)

    conf_levels = cfg["market_risk"]["confidence_levels"]
    rows = []

    for col in returns.columns:
        r = returns_window[col].values
        for conf in conf_levels:
            alpha = 1 - conf
            var = -np.quantile(r, alpha)
            tail = r[r <= -var]
            es = -tail.mean() if len(tail) > 0 else var
            rows.append({
                "asset": col,
                "confidence": conf,
                "VaR": var,
                "ES": es,
                "n_obs": len(r),
            })

    out = pd.DataFrame(rows)
    print("\n=== Historical VaR / ES ===")
    print(out.to_string(index=False))

    # Plot return distribution with VaR lines
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for i, col in enumerate(returns.columns):
        r = returns_window[col].values
        ax = axes[i]
        ax.hist(r, bins=60, color="#4C72B0", alpha=0.8)
        for conf in conf_levels:
            var = -np.quantile(r, 1 - conf)
            ax.axvline(-var, color="red", linestyle="--", linewidth=0.9,
                       label=f"VaR {conf:.0%}")
        ax.set_title(f"{col} — return distribution (last {lookback}d)")
        ax.set_xlabel("Daily return")
        ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(paths["figures"] / "market_var_distribution.png", dpi=120)
    plt.close()

    out.to_csv(paths["processed"] / "market_var.csv", index=False)
    returns_window.to_parquet(paths["processed"] / "market_returns_window.parquet")
    print(f"\n[market] VaR table saved to market_var.csv")
    return out


if __name__ == "__main__":
    compute_var()