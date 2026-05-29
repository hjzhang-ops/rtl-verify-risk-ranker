"""Evaluation utilities for classification and candidate ranking."""
from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, mean_absolute_error, roc_auc_score


def _safe_auc(y_true: np.ndarray, score: np.ndarray) -> float:
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(roc_auc_score(y_true, score))


def _safe_ap(y_true: np.ndarray, score: np.ndarray) -> float:
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(average_precision_score(y_true, score))


def ndcg_at_k(group: pd.DataFrame, score_col: str, label_col: str = "pass_label", k: int = 1) -> float:
    """Compute NDCG@k for one task group."""
    ranked = group.sort_values(score_col, ascending=False).head(k)
    gains = ranked[label_col].to_numpy(dtype=float)
    discounts = 1.0 / np.log2(np.arange(2, len(gains) + 2))
    dcg = float(np.sum(gains * discounts))

    ideal = group.sort_values(label_col, ascending=False).head(k)[label_col].to_numpy(dtype=float)
    idcg = float(np.sum(ideal * discounts[: len(ideal)]))
    return 0.0 if idcg == 0 else dcg / idcg


def top_k_pass_rate(df: pd.DataFrame, score_col: str, k: int = 1) -> float:
    """Share of tasks where at least one of the top-k candidates passes."""
    values = []
    for _, group in df.groupby("task_id"):
        top = group.sort_values(score_col, ascending=False).head(k)
        values.append(int(top["pass_label"].max() == 1))
    return float(np.mean(values)) if values else 0.0


def evaluate_predictions(df: pd.DataFrame, pass_score_col: str, risk_pred_col: str, label: str) -> Dict[str, float | str]:
    """Evaluate pass/fail prediction, risk regression, and ranking quality."""
    y_true = df["pass_label"].to_numpy()
    score = df[pass_score_col].to_numpy()
    pred = (score >= 0.5).astype(int)
    out: Dict[str, float | str] = {
        "method": label,
        "accuracy": float(accuracy_score(y_true, pred)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "roc_auc": _safe_auc(y_true, score),
        "average_precision": _safe_ap(y_true, score),
        "risk_mae": float(mean_absolute_error(df["risk_score_true"], df[risk_pred_col])),
        "top1_pass_rate": top_k_pass_rate(df, pass_score_col, k=1),
        "top2_pass_rate": top_k_pass_rate(df, pass_score_col, k=2),
        "mean_ndcg_at_1": float(np.mean([ndcg_at_k(g, pass_score_col, k=1) for _, g in df.groupby("task_id")])),
        "mean_ndcg_at_2": float(np.mean([ndcg_at_k(g, pass_score_col, k=2) for _, g in df.groupby("task_id")])),
    }
    return out
