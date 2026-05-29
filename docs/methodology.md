# Methodology

## 1. Research objective

The objective is to study early-stage triage of AI-generated RTL candidates. Given a design intent and multiple RTL-like candidates, the prototype predicts which candidates are more likely to pass basic verification checks and ranks them before deeper validation.

The central research question is:

> Can a lightweight hybrid model using static RTL features and prompt/code text features outperform a transparent rule-based baseline for candidate-level verification-risk ranking?

## 2. Dataset design

The repository uses a synthetic dataset because the goal is to provide a reproducible laptop-scale prototype. The generator creates small RTL tasks for five block families:

- Registered adder
- Saturating counter
- Priority encoder
- FIFO pointer update logic
- Round-robin arbiter

Each task has several candidate RTL-like snippets. The dataset generator injects controlled failure modes that resemble common issues in generated RTL:

- Missing reset
- Width mismatch
- Blocking assignment in sequential logic
- Incomplete case/default handling
- Latch-risk pattern
- Unsigned overflow behavior
- Missing enable guard

The generator also creates synthetic verification and implementation proxies:

- `pass_label`: whether the candidate passes the simulated checks
- `risk_score_true`: continuous risk score
- `coverage`: simulated coverage proxy
- `timing_slack`: simulated timing proxy
- `area_proxy`: approximate design-size proxy
- `ppa_score`: combined quality proxy

These labels are not real EDA results. They are controlled labels for reproducible method development.

## 3. Feature extraction

The preprocessing layer extracts two categories of features.

### Static RTL features

The static features are deliberately simple and interpretable:

- Reset presence
- Default-case presence
- Nonblocking assignment usage
- Enable guard presence
- Declared width delta
- Line count
- `always_ff` count
- `always_comb` count
- `case` count
- Comment-level fault-hint count

### Text features

The prompt and RTL snippet are concatenated into a `text_context` field and featurized using TF-IDF. This approximates a lightweight language-aware representation without requiring a transformer or GPU.

## 4. Train/test split

The split is performed at the `task_id` level. All candidates for a design task are kept either in train or test. This avoids leakage where candidates for the same prompt appear in both sets.

## 5. Baseline method

The baseline is a transparent rule-based risk scorer. It adds weighted penalties for anti-patterns such as:

- No reset
- No default branch
- Blocking assignment in sequential logic
- Width mismatch
- Missing enable guard
- Visible latch-risk hints

The baseline is useful because it represents the kind of checklist-style screening a design engineer might encode manually.

## 6. Improved method

The improved method is a hybrid static/text model implemented with scikit-learn:

- Numeric static features are standardized.
- Block type is one-hot encoded.
- Prompt and RTL text are transformed with TF-IDF.
- A histogram gradient boosting classifier predicts pass probability.
- A histogram gradient boosting regressor predicts continuous risk.

The ranking score blends pass probability and inverse predicted risk.

## 7. Evaluation metrics

The experiment reports both candidate-level and task-level metrics:

- Accuracy
- F1 score
- ROC-AUC
- Average precision
- Risk mean absolute error
- Top-1 pass rate
- Top-2 pass rate
- Mean NDCG@1
- Mean NDCG@2

Top-k metrics are important because the practical use case is candidate triage: for each design prompt, the workflow needs to know which generated snippet should be reviewed or verified first.

## 8. Reproducibility

The experiment is controlled by a random seed. Running the following command regenerates the dataset, trains both methods, evaluates them, and writes results:

```bash
python experiments/run_experiment.py --seed 42 --n-tasks 180 --candidates-per-task 5
```

## 9. Interpretation

A strong result for the hybrid model would suggest that combining static RTL indicators with prompt/code text features can improve early candidate ranking. The appropriate interpretation is method-development value, not production readiness.
