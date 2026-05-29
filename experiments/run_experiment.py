"""Run the full reproducible RTL candidate-ranking experiment."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.baseline import RuleBasedRiskRanker
from src.data_generator import save_dataset
from src.evaluation import evaluate_predictions
from src.model import HybridRiskRanker
from src.preprocessing import prepare_features, task_level_split
from src.visualization import plot_metric_comparison, plot_risk_calibration


def run(seed: int = 42, n_tasks: int = 180, candidates_per_task: int = 5) -> pd.DataFrame:
    data_dir = PROJECT_ROOT / "data"
    results_dir = PROJECT_ROOT / "results"
    data_dir.mkdir(exist_ok=True)
    results_dir.mkdir(exist_ok=True)

    raw = save_dataset(data_dir / "rtl_candidates.csv", n_tasks=n_tasks, candidates_per_task=candidates_per_task, seed=seed)
    df = prepare_features(raw)
    split = task_level_split(df, test_size=0.25, seed=seed)

    baseline = RuleBasedRiskRanker().fit(split.train)
    test = split.test.copy()
    test["baseline_risk_pred"] = baseline.predict_risk(test)
    test["baseline_pass_score"] = 1.0 - test["baseline_risk_pred"]

    hybrid = HybridRiskRanker(random_state=seed).fit(
        split.train,
        y_pass=split.train["pass_label"],
        y_risk=split.train["risk_score_true"],
    )
    test["hybrid_pass_score"] = hybrid.predict_pass_probability(test)
    test["hybrid_risk_pred"] = hybrid.predict_risk(test)
    test["hybrid_rank_score"] = hybrid.rank_score(test)

    metrics = pd.DataFrame(
        [
            evaluate_predictions(test, "baseline_pass_score", "baseline_risk_pred", "rule_based_baseline"),
            evaluate_predictions(test, "hybrid_pass_score", "hybrid_risk_pred", "hybrid_static_text_model"),
        ]
    )

    metrics.to_csv(results_dir / "metrics.csv", index=False)
    test.to_csv(results_dir / "test_predictions.csv", index=False)
    plot_metric_comparison(metrics, results_dir / "metric_comparison.png")
    plot_risk_calibration(test, results_dir / "risk_calibration.png")

    print("\nExperiment complete.")
    print(f"Dataset: {data_dir / 'rtl_candidates.csv'}")
    print(f"Metrics: {results_dir / 'metrics.csv'}")
    print(metrics.round(4).to_string(index=False))
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run RTL verification risk ranking experiment.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-tasks", type=int, default=180)
    parser.add_argument("--candidates-per-task", type=int, default=5)
    args = parser.parse_args()
    run(seed=args.seed, n_tasks=args.n_tasks, candidates_per_task=args.candidates_per_task)
