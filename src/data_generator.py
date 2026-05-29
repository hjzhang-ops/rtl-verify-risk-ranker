"""Synthetic RTL candidate dataset generator.

The generator creates small design-intent prompts and multiple RTL-like candidate
implementations per prompt. It does not claim to replace formal verification or
EDA tools. Instead, it creates a controlled research dataset that mimics common
failure modes observed when language models produce RTL snippets: missing reset,
incorrect bit width, inferred latch risk, blocking assignment misuse, and
incomplete case/default handling.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List
import random

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class DesignTemplate:
    """Definition of a small RTL design task."""

    block_type: str
    prompt_template: str
    base_complexity: int
    requires_reset: bool
    requires_default: bool


TEMPLATES: List[DesignTemplate] = [
    DesignTemplate(
        block_type="registered_adder",
        prompt_template="Generate a {width}-bit registered adder with synchronous reset and valid enable.",
        base_complexity=3,
        requires_reset=True,
        requires_default=False,
    ),
    DesignTemplate(
        block_type="saturating_counter",
        prompt_template="Generate a {width}-bit saturating up/down counter with reset and enable.",
        base_complexity=4,
        requires_reset=True,
        requires_default=True,
    ),
    DesignTemplate(
        block_type="priority_encoder",
        prompt_template="Generate a priority encoder for a {width}-bit request vector with valid output.",
        base_complexity=5,
        requires_reset=False,
        requires_default=True,
    ),
    DesignTemplate(
        block_type="fifo_pointer",
        prompt_template="Generate FIFO read/write pointer update logic for depth {width} with wraparound.",
        base_complexity=6,
        requires_reset=True,
        requires_default=False,
    ),
    DesignTemplate(
        block_type="arbiter",
        prompt_template="Generate a round-robin arbiter for {width} requesters with grant hold behavior.",
        base_complexity=7,
        requires_reset=True,
        requires_default=True,
    ),
]


FAILURE_MODES = [
    "missing_reset",
    "width_mismatch",
    "blocking_seq_assignment",
    "incomplete_case",
    "latch_risk",
    "unsigned_overflow",
    "missing_enable_guard",
]


def _rtl_snippet(block_type: str, width: int, injected_faults: List[str]) -> str:
    """Create a compact RTL-like candidate string with visible fault tokens."""
    reset_line = "if (rst) q <= '0;" if "missing_reset" not in injected_faults else "// reset omitted"
    assign_op = "=" if "blocking_seq_assignment" in injected_faults else "<="
    default_line = "default: y = '0;" if "incomplete_case" not in injected_faults else "// default omitted"
    width_decl = f"logic [{width-1}:0]" if "width_mismatch" not in injected_faults else f"logic [{max(width-2, 0)}:0]"
    enable_guard = "if (en)" if "missing_enable_guard" not in injected_faults else ""
    latch_note = "always_comb begin" if "latch_risk" not in injected_faults else "always_comb begin // partial assignment risk"
    overflow_note = "// saturating clamp included" if "unsigned_overflow" not in injected_faults else "// raw wraparound arithmetic"

    return "\n".join(
        [
            f"module {block_type}_{width}(input logic clk, rst, en, output {width_decl} q);",
            f"  always_ff @(posedge clk) begin {reset_line} else {enable_guard} q {assign_op} q + 1'b1; end",
            f"  {latch_note}",
            f"    unique case(req) 1'b1: y = q[0]; {default_line} endcase",
            f"    {overflow_note}",
            "  end",
            "endmodule",
        ]
    )


def _sample_faults(rng: random.Random, template: DesignTemplate, width: int, candidate_rank: int) -> List[str]:
    """Sample synthetic failure modes; later candidates are usually better."""
    base_p = 0.42 - 0.055 * candidate_rank
    width_penalty = 0.04 if width >= 16 else 0.0
    complexity_penalty = 0.015 * template.base_complexity
    p = min(max(base_p + width_penalty + complexity_penalty, 0.05), 0.75)

    faults: List[str] = []
    for mode in FAILURE_MODES:
        mode_p = p
        if mode == "missing_reset" and not template.requires_reset:
            mode_p *= 0.2
        if mode == "incomplete_case" and not template.requires_default:
            mode_p *= 0.35
        if rng.random() < mode_p:
            faults.append(mode)
    return faults


def _quality_metrics(template: DesignTemplate, width: int, faults: List[str], rng: random.Random) -> Dict[str, float]:
    """Convert fault modes into synthetic verification and PPA-style metrics."""
    fault_weight = {
        "missing_reset": 0.22,
        "width_mismatch": 0.26,
        "blocking_seq_assignment": 0.14,
        "incomplete_case": 0.18,
        "latch_risk": 0.20,
        "unsigned_overflow": 0.12,
        "missing_enable_guard": 0.16,
    }
    risk = sum(fault_weight[f] for f in faults)
    risk += 0.012 * template.base_complexity + 0.003 * width
    risk += rng.uniform(-0.035, 0.035)
    risk = float(np.clip(risk, 0.0, 1.0))

    pass_label = int(risk < 0.34 and "width_mismatch" not in faults and "latch_risk" not in faults)
    coverage = float(np.clip(0.97 - risk * 0.72 + rng.uniform(-0.04, 0.04), 0.0, 1.0))
    timing_slack = float(np.clip(0.42 - 0.045 * template.base_complexity - 0.006 * width - 0.35 * risk + rng.uniform(-0.05, 0.05), -1.0, 0.6))
    area_proxy = float(np.clip(template.base_complexity * width * (1.0 + 0.18 * len(faults)) + rng.uniform(-5, 5), 1.0, None))
    ppa_score = float(np.clip(0.55 * coverage + 0.30 * max(timing_slack, -0.3) + 0.15 * (1 / np.sqrt(area_proxy)), 0.0, 1.0))
    return {
        "risk_score_true": risk,
        "pass_label": pass_label,
        "coverage": coverage,
        "timing_slack": timing_slack,
        "area_proxy": area_proxy,
        "ppa_score": ppa_score,
    }


def generate_dataset(n_tasks: int = 180, candidates_per_task: int = 5, seed: int = 42) -> pd.DataFrame:
    """Generate a synthetic dataset of RTL generation candidates.

    Parameters
    ----------
    n_tasks:
        Number of design prompts.
    candidates_per_task:
        Number of candidate RTL snippets per prompt.
    seed:
        Random seed for reproducibility.
    """
    rng = random.Random(seed)
    widths = [4, 8, 16, 32]
    rows: List[Dict[str, object]] = []

    for task_id in range(n_tasks):
        template = rng.choice(TEMPLATES)
        width = rng.choice(widths)
        prompt = template.prompt_template.format(width=width)
        for candidate_rank in range(candidates_per_task):
            faults = _sample_faults(rng, template, width, candidate_rank)
            rtl = _rtl_snippet(template.block_type, width, faults)
            metrics = _quality_metrics(template, width, faults, rng)
            rows.append(
                {
                    "task_id": task_id,
                    "candidate_id": f"T{task_id:04d}_C{candidate_rank}",
                    "block_type": template.block_type,
                    "width": width,
                    "prompt": prompt,
                    "candidate_rank_from_generator": candidate_rank,
                    "rtl_code": rtl,
                    "fault_modes": ";".join(faults) if faults else "none",
                    "num_faults": len(faults),
                    **metrics,
                }
            )
    return pd.DataFrame(rows)


def save_dataset(output_path: str | Path, n_tasks: int = 180, candidates_per_task: int = 5, seed: int = 42) -> pd.DataFrame:
    """Generate and save the dataset as CSV."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df = generate_dataset(n_tasks=n_tasks, candidates_per_task=candidates_per_task, seed=seed)
    df.to_csv(output_path, index=False)
    return df


if __name__ == "__main__":
    save_dataset(Path("data") / "rtl_candidates.csv")
