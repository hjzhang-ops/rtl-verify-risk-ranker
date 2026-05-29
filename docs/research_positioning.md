# Research Positioning

## Relation to the research and professional field

This prototype is positioned at the intersection of AI-assisted semiconductor design, RTL code generation, and verification automation. It matches a research direction focused on using transformer-based language models to generate RTL and streamline validation in advanced chip-design flows.

Rather than building a broad chip-design platform, the project isolates one specific technical problem: how to rank multiple AI-generated RTL candidates before deeper verification. This is a realistic subproblem because language models often generate several candidate implementations for the same design intent, and the design flow needs a way to identify candidates that deserve earlier simulation, formal checking, or human review.

The project also connects to research on reinforcement-learning-based optimization for advanced integrated circuits. Candidate ranking is not the same as physical-layout optimization, but both problems require automated decision-making under multiple technical constraints. A verification-risk score can later serve as a constraint, reward component, or filtering mechanism in broader design-space exploration workflows.

## Practical relevance of the problem

Modern semiconductor design flows face increasing pressure to reduce design iteration time while maintaining correctness. RTL generation can accelerate early development, but low-quality generated code can increase verification burden. A candidate triage layer helps address this gap by estimating whether a generated snippet contains patterns associated with verification risk.

The practical relevance is not that this prototype replaces verification. Instead, it demonstrates how automated scoring can support earlier prioritization. In a larger flow, this type of model could help decide which generated candidates should be checked first, which should be discarded, and which should be routed to more expensive validation steps.

## Technical implementation ability demonstrated

The repository demonstrates several implementation capabilities relevant to AI-driven semiconductor design automation:

1. **Problem formulation**

   It converts a broad research theme into a focused, testable technical question: ranking generated RTL candidates by verification risk.

2. **Synthetic benchmark construction**

   It builds a controlled dataset generator with task-level prompts, RTL-like candidate snippets, injected failure modes, and reproducible labels.

3. **Feature engineering for RTL text**

   It extracts interpretable static-analysis features from code text and combines them with lightweight text features.

4. **Baseline and improved model comparison**

   It includes a transparent rule-based baseline and a stronger hybrid machine-learning model.

5. **Ranking-oriented evaluation**

   It evaluates not only pass/fail prediction but also top-k candidate selection, which is closer to the intended design-flow use case.

6. **Reproducible experiment design**

   The experiment can be regenerated from a single command, producing datasets, predictions, metrics, and figures.

## Appropriate scope

This project is intentionally scoped as a research prototype. It avoids unsupported claims about production deployment or design-signoff readiness. Its value is in showing a credible, reproducible implementation of a narrow automation layer that fits AI-assisted semiconductor design and verification research.
