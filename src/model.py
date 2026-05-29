"""Improved lightweight model for RTL verification risk ranking."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import Pipeline

from .preprocessing import build_preprocessor


@dataclass
class HybridRiskRanker:
    """Hybrid static/text model for candidate-level risk scoring.

    Two estimators are trained:
    1. A classifier estimating probability that a candidate passes verification.
    2. A regressor estimating the continuous synthetic risk score.

    Ranking uses a blended score, favoring high pass probability and low risk.
    """

    random_state: int = 42

    def __post_init__(self) -> None:
        self.pass_model = Pipeline(
            steps=[
                ("features", build_preprocessor()),
                (
                    "clf",
                    LogisticRegression(max_iter=1000, class_weight="balanced", random_state=self.random_state),
                ),
            ]
        )
        self.risk_model = Pipeline(
            steps=[
                ("features", build_preprocessor()),
                (
                    "reg",
                    Ridge(alpha=1.0, random_state=self.random_state),
                ),
            ]
        )

    def fit(self, X: pd.DataFrame, y_pass: pd.Series, y_risk: pd.Series) -> "HybridRiskRanker":
        self.pass_model.fit(X, y_pass)
        self.risk_model.fit(X, y_risk)
        return self

    def predict_pass_probability(self, X: pd.DataFrame) -> np.ndarray:
        return self.pass_model.predict_proba(X)[:, 1]

    def predict_risk(self, X: pd.DataFrame) -> np.ndarray:
        return np.clip(self.risk_model.predict(X), 0.0, 1.0)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return (self.predict_pass_probability(X) >= 0.5).astype(int)

    def rank_score(self, X: pd.DataFrame) -> np.ndarray:
        pass_prob = self.predict_pass_probability(X)
        risk = self.predict_risk(X)
        return 0.68 * pass_prob + 0.32 * (1.0 - risk)

    def model_card(self) -> Dict[str, str]:
        return {
            "model_family": "TF-IDF + static RTL features + logistic/ridge models",
            "task": "Predict pass probability and rank generated RTL candidates before expensive verification",
            "intended_use": "Research prototype for candidate triage, not a replacement for formal verification or signoff flows",
        }
