"""Preprocessing and feature extraction for RTL candidate ranking."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np
import pandas as pd
from scipy.sparse import hstack, csr_matrix
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


STATIC_FEATURES = [
    "has_reset",
    "has_default",
    "uses_nonblocking",
    "has_enable_guard",
    "declared_width_delta",
    "line_count",
    "always_ff_count",
    "always_comb_count",
    "case_count",
    "comment_fault_hint_count",
]

NUMERIC_FEATURES = ["width", "candidate_rank_from_generator", *STATIC_FEATURES]
CATEGORICAL_FEATURES = ["block_type"]
TEXT_FEATURES = "text_context"


def add_static_rtl_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add lightweight static-analysis features from RTL-like code text."""
    out = df.copy()
    code = out["rtl_code"].fillna("").astype(str)
    out["has_reset"] = code.str.contains(r"if \(rst\)", regex=True).astype(int)
    out["has_default"] = code.str.contains("default:", regex=False).astype(int)
    out["uses_nonblocking"] = code.str.contains("<=", regex=False).astype(int)
    out["has_enable_guard"] = code.str.contains(r"if \(en\)", regex=True).astype(int)
    out["line_count"] = code.str.count("\n") + 1
    out["always_ff_count"] = code.str.count("always_ff")
    out["always_comb_count"] = code.str.count("always_comb")
    out["case_count"] = code.str.count("case")
    out["comment_fault_hint_count"] = code.str.count("omitted|risk|wraparound", flags=0)

    # Extract declared bus MSB and compare with expected width - 1.
    extracted = code.str.extract(r"logic \[(\d+):0\]")[0].astype(float)
    out["declared_width_delta"] = (out["width"].astype(float) - 1 - extracted).fillna(99.0)
    out[TEXT_FEATURES] = out["prompt"].astype(str) + "\n" + out["rtl_code"].astype(str)
    return out


@dataclass
class SplitData:
    """Container for task-level train/test splits."""

    train: pd.DataFrame
    test: pd.DataFrame


def task_level_split(df: pd.DataFrame, test_size: float = 0.25, seed: int = 42) -> SplitData:
    """Split by task_id to avoid candidates from the same prompt leaking across splits."""
    rng = np.random.default_rng(seed)
    task_ids = np.array(sorted(df["task_id"].unique()))
    rng.shuffle(task_ids)
    n_test = max(1, int(len(task_ids) * test_size))
    test_ids = set(task_ids[:n_test])
    test = df[df["task_id"].isin(test_ids)].copy()
    train = df[~df["task_id"].isin(test_ids)].copy()
    return SplitData(train=train, test=test)


def build_preprocessor() -> ColumnTransformer:
    """Build a reusable scikit-learn feature preprocessor."""
    numeric_pipeline = Pipeline([("scaler", StandardScaler())])
    categorical_pipeline = Pipeline([("onehot", OneHotEncoder(handle_unknown="ignore"))])
    text_pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(max_features=600, ngram_range=(1, 2), token_pattern=r"(?u)\b[\w'<>_=]+\b"))
    ])
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, NUMERIC_FEATURES),
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
            ("txt", text_pipeline, TEXT_FEATURES),
        ],
        remainder="drop",
    )


def prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    """Public wrapper used by experiments and tests."""
    return add_static_rtl_features(df)
