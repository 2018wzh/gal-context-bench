"""Scoring, LLM-as-a-Judge, metrics, and 5-dimension report package."""

from gal_bench.scoring.auto_grader import GradedItem, grade_response, parse_json_response
from gal_bench.scoring.llm_judge import judge_t3_response, judge_t5_pairwise
from gal_bench.scoring.metrics import (
    DEPTH_BUCKETS,
    TRACK_WEIGHTS,
    compute_suite_metrics,
    compute_window_decay,
    faithfulness_gate_alpha,
    filter_contaminated_questions,
    normalized_context_gain,
)
from gal_bench.scoring.report import generate_markdown_report, save_report

__all__ = [
    "GradedItem",
    "parse_json_response",
    "grade_response",
    "judge_t3_response",
    "judge_t5_pairwise",
    "TRACK_WEIGHTS",
    "DEPTH_BUCKETS",
    "normalized_context_gain",
    "faithfulness_gate_alpha",
    "compute_window_decay",
    "filter_contaminated_questions",
    "compute_suite_metrics",
    "generate_markdown_report",
    "save_report",
]
