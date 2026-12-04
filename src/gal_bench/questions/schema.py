"""Strict Pydantic v2 schema for Gal-Context-Bench v1.0 questions.jsonl."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

TrackType = Literal[
    "T1_exact_retrieval",
    "T2_state_isolation",
    "T3_long_range_foreshadowing",
    "T4_counterfactual_faithfulness",
    "T5_context_localization",
]

AblationArm = Literal["closed_book", "open_book", "counterfactual"]

DepthBucket = Literal["0-20%", "20-40%", "40-60%", "60-80%", "80-100%"]


class GroundTruth(BaseModel):
    accepted_values: list[str] = Field(default_factory=list)
    # All groups must match; each inner list contains equivalent spellings.
    answer_components: list[list[str]] = Field(default_factory=list)
    required_anchors: list[str] = Field(default_factory=list)
    anchor_line_tolerance: int = 5
    # T3 LLM-as-a-Judge rubric points
    gold_rubric: list[str] = Field(default_factory=list)
    # T5 localization fields
    source_lines: list[str] = Field(default_factory=list)
    expected_line_count: int | None = None
    required_tags: list[str] = Field(default_factory=list)
    reference_translation: list[str] = Field(default_factory=list)
    context_dependencies: list[str] = Field(default_factory=list)


class TrapAnswers(BaseModel):
    prior_memory_trap: list[str] | None = None
    cross_route_trap: list[str] | None = None


class QuestionItem(BaseModel):
    id: str
    work: str
    track: TrackType
    ablation_arm: list[AblationArm]
    depth_pct: float = Field(ge=0.0, le=100.0)
    depth_bucket: DepthBucket
    evidence_anchors: list[str] = Field(min_length=1)
    question: str
    options: dict[str, str] | None = None
    ground_truth: GroundTruth
    trap_answers: TrapAnswers = Field(default_factory=TrapAnswers)
    cf_patch_id: str | None = None
    is_tagged_mode: bool = False
