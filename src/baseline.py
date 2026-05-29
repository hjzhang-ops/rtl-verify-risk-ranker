"""Rule-based baseline for RTL verification risk ranking."""
from __future__ import annotations

import numpy as np
import pandas as pd


class RuleBasedRiskRanker:
    """A transparent baseline that scores known RTL anti-patterns.

    The score is not learned. It gives higher risk to missing reset/default logic,
    width mismatch, blocking assignments in sequential logic, latch hints, and
    higher design complexity.
    """

    def fit(self, X: pd.DataFrame, y=None) -> "RuleBasedRiskRanker":
        return self

    def predict_risk(self, X: pd.DataFrame) -> np.ndarray:
        scores = np.zeros(len(X), dtype=float)
        scores += (1 - X["has_reset"].to_numpy()) * 0.16
        scores += (1 - X["has_default"].to_numpy()) * 0.10
        scores += (1 - X["uses_nonblocking"].to_numpy()) * 0.14
        scores += (1 - X["has_enable_guard"].to_numpy()) * 0.08
        scores += np.clip(np.abs(X["declared_width_delta"].to_numpy()), 0, 4) * 0.06
        scores += np.clip(X["comment_fault_hint_count"].to_numpy(), 0, 4) * 0.09
        scores += (X["width"].to_numpy() >= 16) * 0.04
        scores += X["candidate_rank_from_generator"].to_numpy() * -0.025
        return np.clip(scores, 0.0, 1.0)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        risk = self.predict_risk(X)
        pass_prob = 1.0 - risk
        return np.vstack([risk, pass_prob]).T

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return (self.predict_risk(X) < 0.38).astype(int)
