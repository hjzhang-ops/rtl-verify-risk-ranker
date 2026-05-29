"""Visualization helpers for experiment outputs."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def plot_metric_comparison(metrics: pd.DataFrame, output_path: str | Path) -> None:
    """Create a compact bar chart comparing key metrics."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    selected = metrics.set_index("method")[["f1", "roc_auc", "top1_pass_rate", "mean_ndcg_at_1"]]
    ax = selected.T.plot(kind="bar", figsize=(9, 5), rot=0)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("RTL candidate triage: baseline vs hybrid model")
    ax.legend(title="Method")
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()


def plot_risk_calibration(predictions: pd.DataFrame, output_path: str | Path) -> None:
    """Plot true risk against predicted risk for the improved model."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ax = predictions.plot.scatter(x="risk_score_true", y="hybrid_risk_pred", alpha=0.55, figsize=(6, 5))
    ax.set_xlabel("True synthetic risk")
    ax.set_ylabel("Predicted risk")
    ax.set_title("Risk regression sanity check")
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()
