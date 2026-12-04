"""Evaluate PD models: AUC, KS, ROC curves, KS plot."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

from src.common.config_loader import load_config, resolve_paths


def ks_statistic(y_true: np.ndarray, y_proba: np.ndarray) -> float:
    """Kolmogorov–Smirnov: max |CDF(defaults) − CDF(non-defaults)|."""
    order = np.argsort(y_proba)
    y_sorted = y_true[order]
    proba_sorted = y_proba[order]

    n_pos = (y_sorted == 1).sum()
    n_neg = (y_sorted == 0).sum()
    if n_pos == 0 or n_neg == 0:
        return float("nan")

    cum_pos = np.cumsum(y_sorted == 1) / n_pos
    cum_neg = np.cumsum(y_sorted == 0) / n_neg
    return float(np.max(np.abs(cum_pos - cum_neg)))


def evaluate_all(cfg=None) -> pd.DataFrame:
    cfg = cfg or load_config()
    paths = resolve_paths(cfg)
    paths["figures"].mkdir(parents=True, exist_ok=True)

    preds = pd.read_parquet(paths["processed"] / "pd_test_predictions.parquet")
    y_true = preds["y_true"].values

    rows = []
    fig_roc, ax_roc = plt.subplots(figsize=(6, 5))
    fig_ks, ax_ks = plt.subplots(figsize=(6, 5))

    for col in [c for c in preds.columns if c.startswith("proba_")]:
        name = col.replace("proba_", "")
        proba = preds[col].values
        auc = roc_auc_score(y_true, proba)
        ks = ks_statistic(y_true, proba)
        rows.append({"model": name, "AUC": auc, "KS": ks})

        fpr, tpr, _ = roc_curve(y_true, proba)
        ax_roc.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")

        # KS curve
        order = np.argsort(proba)
        y_sorted = y_true[order]
        cum_pos = np.cumsum(y_sorted == 1) / (y_sorted == 1).sum()
        cum_neg = np.cumsum(y_sorted == 0) / (y_sorted == 0).sum()
        x = np.arange(1, len(y_sorted) + 1) / len(y_sorted)
        ax_ks.plot(x, cum_pos, label=f"{name} – defaults")
        ax_ks.plot(x, cum_neg, linestyle="--", label=f"{name} – non-defaults")

    ax_roc.plot([0, 1], [0, 1], "k--", linewidth=0.7)
    ax_roc.set_xlabel("False positive rate")
    ax_roc.set_ylabel("True positive rate")
    ax_roc.set_title("ROC curves")
    ax_roc.legend(loc="lower right")
    fig_roc.tight_layout()
    fig_roc.savefig(paths["figures"] / "credit_roc_curves.png", dpi=120)
    plt.close(fig_roc)

    ax_ks.set_xlabel("Population (sorted by predicted PD)")
    ax_ks.set_ylabel("Cumulative share")
    ax_ks.set_title("KS curves")
    ax_ks.legend(fontsize=8)
    fig_ks.tight_layout()
    fig_ks.savefig(paths["figures"] / "credit_ks_curves.png", dpi=120)
    plt.close(fig_ks)

    metrics = pd.DataFrame(rows).sort_values("AUC", ascending=False)
    metrics.to_csv(paths["processed"] / "pd_metrics.csv", index=False)
    print(metrics.to_string(index=False))
    return metrics


if __name__ == "__main__":
    evaluate_all()