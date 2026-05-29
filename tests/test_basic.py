"""Basic smoke tests for the research prototype."""
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.baseline import RuleBasedRiskRanker
from src.data_generator import generate_dataset
from src.model import HybridRiskRanker
from src.preprocessing import prepare_features, task_level_split


def test_dataset_generation_shape_and_labels():
    df = generate_dataset(n_tasks=12, candidates_per_task=4, seed=7)
    assert len(df) == 48
    assert {"rtl_code", "pass_label", "risk_score_true", "task_id"}.issubset(df.columns)
    assert df["pass_label"].isin([0, 1]).all()


def test_baseline_outputs_valid_scores():
    df = prepare_features(generate_dataset(n_tasks=8, candidates_per_task=3, seed=11))
    model = RuleBasedRiskRanker().fit(df)
    scores = model.predict_risk(df)
    assert len(scores) == len(df)
    assert ((scores >= 0) & (scores <= 1)).all()


def test_hybrid_model_smoke_fit_predict():
    df = prepare_features(generate_dataset(n_tasks=30, candidates_per_task=4, seed=13))
    split = task_level_split(df, test_size=0.25, seed=13)
    model = HybridRiskRanker(random_state=13).fit(split.train, split.train["pass_label"], split.train["risk_score_true"])
    pass_scores = model.predict_pass_probability(split.test)
    risk_scores = model.predict_risk(split.test)
    assert len(pass_scores) == len(split.test)
    assert len(risk_scores) == len(split.test)
    assert ((pass_scores >= 0) & (pass_scores <= 1)).all()
    assert ((risk_scores >= 0) & (risk_scores <= 1)).all()
