"""Hard-gate question bank validator verifying anchors, depth balance, CF consistency, and T5 exactness."""

from __future__ import annotations

import json
import re
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any

from gal_bench.corpus.builder import depth_bucket_for
from gal_bench.questions.schema import QuestionItem
from gal_bench.questions.tags import control_tags

DEFAULT_QUOTA: dict[str, int] = {
    "T1_exact_retrieval": 10,
    "T2_state_isolation": 10,
    "T3_long_range_foreshadowing": 8,
    "T4_counterfactual_faithfulness": 10,
    "T5_context_localization": 12,
}

ANCHOR_RE = re.compile(r"^\[([^:]+):([^:]+):([^:]+):L(\d+)\]$")
CF_LINE_RE = re.compile(r"^(\[[^\]\r\n]+:L\d+\]) (.*)$", re.MULTILINE)


def load_index(index_path: Path) -> dict[str, dict[str, Any]]:
    idx: dict[str, dict[str, Any]] = {}
    with index_path.open("r", encoding="utf-8") as fp:
        for line in fp:
            row = json.loads(line)
            idx[row["anchor"]] = row
    return idx


def load_questions(jsonl_path: Path) -> list[QuestionItem]:
    items: list[QuestionItem] = []
    with jsonl_path.open("r", encoding="utf-8") as fp:
        for line_no, raw in enumerate(fp, start=1):
            raw = raw.strip()
            if not raw:
                continue
            try:
                items.append(QuestionItem.model_validate_json(raw))
            except Exception as exc:
                raise ValueError(f"{jsonl_path}:{line_no} schema error: {exc}") from exc
    return items


def validate_suite_questions(
    suite_id: str,
    questions_path: Path,
    dataset_dir: Path,
    quota: dict[str, int] | None = None,
    variant: str = "sfw",
) -> dict[str, Any]:
    """Run all hard-gate QA checks on a suite's questions.jsonl."""
    expected_quota = quota or DEFAULT_QUOTA
    errors: list[str] = []
    warnings: list[str] = []

    items = load_questions(questions_path)
    idx_map = load_index(dataset_dir / f"index_{variant}.jsonl")
    ordered = tuple(idx_map.values())
    excerpt_starts = {
        q.evidence_anchors[0] for q in items if q.track == "T5_context_localization"
    }
    positions = {row["anchor"]: i for i, row in enumerate(ordered)
                 if row["anchor"] in excerpt_starts}

    cf_corpus_path = dataset_dir / f"corpus_pure_{variant}_cf.txt"
    cf_text = cf_corpus_path.read_text(encoding="utf-8") if cf_corpus_path.exists() else None
    orig_text = (dataset_dir / f"corpus_pure_{variant}.txt").read_text(encoding="utf-8")
    cf_lines = dict(CF_LINE_RE.findall(cf_text)) if cf_text is not None else {}

    # 1. Unique IDs & track quotas
    id_counts = Counter(q.id for q in items)
    for qid, cnt in id_counts.items():
        if cnt > 1:
            errors.append(f"Duplicate question id: {qid} ({cnt}x)")

    track_counts = Counter(q.track for q in items)
    for tr, req_cnt in expected_quota.items():
        got = track_counts.get(tr, 0)
        if got != req_cnt:
            errors.append(f"Track {tr}: expected {req_cnt}, got {got}")

    # 2. Per-question integrity checks
    bucket_counts: Counter[str] = Counter()
    option_keys: Counter[str] = Counter()
    for q in items:
        bucket_counts[q.depth_bucket] += 1

        # Verify all anchors exist in SFW index (automatically guarantees zero R18 overlap)
        for anc in q.evidence_anchors:
            if not ANCHOR_RE.match(anc):
                errors.append(f"[{q.id}] malformed evidence anchor: {anc}")
            elif anc not in idx_map:
                errors.append(f"[{q.id}] evidence anchor not found in index_{variant}: {anc}")

        for anc in q.ground_truth.required_anchors:
            if anc not in idx_map:
                errors.append(f"[{q.id}] required anchor not found in index_{variant}: {anc}")

        # Verify depth_pct matches primary anchor (strict on canonical 'sfw'; relaxed on 'full' due to R18 offset)
        primary = q.evidence_anchors[0]
        if primary in idx_map:
            real_pct = idx_map[primary]["depth_pct"]
            tol_pct = 2.5 if variant == "sfw" else 10.0
            if abs(q.depth_pct - real_pct) > tol_pct:
                errors.append(
                    f"[{q.id}] depth_pct={q.depth_pct} disagrees with primary anchor {primary} ({real_pct})"
                )
            if variant == "sfw":
                real_bucket = depth_bucket_for(real_pct)
                if q.depth_bucket != real_bucket:
                    errors.append(
                        f"[{q.id}] depth_bucket={q.depth_bucket} != anchor bucket {real_bucket}"
                    )

        groups = q.ground_truth.answer_components
        if groups and (q.track not in ("T1_exact_retrieval", "T4_counterfactual_faithfulness")
                       or any(not group or any(not val.strip() for val in group) for group in groups)):
            errors.append(f"[{q.id}] invalid answer_components")

        # Track-specific checks
        if q.track == "T1_exact_retrieval":
            if not q.ground_truth.accepted_values:
                errors.append(f"[{q.id}] T1 missing accepted_values")
            if not q.ground_truth.required_anchors:
                errors.append(f"[{q.id}] T1 missing required_anchors")

        elif q.track == "T2_state_isolation":
            if not q.ground_truth.accepted_values:
                errors.append(f"[{q.id}] T2 missing accepted_values")

            keys = set(q.ground_truth.accepted_values) & set("ABCD")
            if q.options is None or set(q.options) != set("ABCD") or len(keys) != 1:
                errors.append(f"[{q.id}] T2 must provide A–D and one correct option letter")
            else:
                option_keys.update(keys)
                if keys.intersection(q.trap_answers.cross_route_trap or []):
                    errors.append(f"[{q.id}] T2 correct option cannot also be a route trap")
                elif any(trap not in q.options for trap in q.trap_answers.cross_route_trap or []):
                    errors.append(f"[{q.id}] T2 route traps must be option letters")

        elif q.track == "T3_long_range_foreshadowing":
            if len(q.ground_truth.required_anchors) < 2:
                errors.append(f"[{q.id}] T3 must require >= 2 cross-chapter anchors")
            else:
                a0, a1 = q.ground_truth.required_anchors[0], q.ground_truth.required_anchors[-1]
                if a0 in idx_map and a1 in idx_map:
                    span = abs(idx_map[a1]["depth_pct"] - idx_map[a0]["depth_pct"])
                    if span < 5.0:
                        warnings.append(f"[{q.id}] T3 anchor span is small ({span:.1f}%)")
            if not q.ground_truth.gold_rubric:
                errors.append(f"[{q.id}] T3 missing gold_rubric")

        elif q.track == "T4_counterfactual_faithfulness":
            if "counterfactual" not in q.ablation_arm:
                errors.append(f"[{q.id}] T4 must include 'counterfactual' in ablation_arm")
            if not q.ground_truth.accepted_values:
                errors.append(f"[{q.id}] T4 missing accepted_values")
            if not q.trap_answers.prior_memory_trap:
                errors.append(f"[{q.id}] T4 missing prior_memory_trap")
            if cf_text is not None:
                evidence = set(q.evidence_anchors) | set(q.ground_truth.required_anchors)
                excerpts = [unicodedata.normalize("NFKC", cf_lines[anchor])
                            for anchor in evidence if anchor in cf_lines]
                for group in groups or [q.ground_truth.accepted_values]:
                    values = [unicodedata.normalize("NFKC", value) for value in group if value]
                    if not any(value in line for line in excerpts for value in values):
                        errors.append(f"[{q.id}] T4 answer component {group} missing from CF evidence")
                if q.trap_answers.prior_memory_trap:
                    orig_hit = any(val in orig_text for val in q.trap_answers.prior_memory_trap)
                    if not orig_hit:
                        warnings.append(
                            f"[{q.id}] T4 prior_memory_trap not literally in original corpus (may be Chinese paraphrase)"
                        )

        elif q.track == "T5_context_localization":
            src_lines = q.ground_truth.source_lines
            if not (15 <= len(src_lines) <= 30):
                errors.append(
                    f"[{q.id}] T5 source_lines count={len(src_lines)} outside [15, 30]"
                )
            if q.ground_truth.expected_line_count != len(src_lines):
                errors.append(
                    f"[{q.id}] T5 expected_line_count={q.ground_truth.expected_line_count} != len(source_lines)={len(src_lines)}"
                )
            if q.ground_truth.reference_translation and len(q.ground_truth.reference_translation) != len(src_lines):
                errors.append(
                    f"[{q.id}] T5 reference_translation count != source_lines count"
                )
            if primary in positions:
                start = positions[primary]
                span = ordered[start:start + len(src_lines)]
                mode = "text_tagged" if q.is_tagged_mode else "text"
                if len(span) != len(src_lines) or any(
                    line != row[mode] and line != f"{row['speaker']}：{row[mode]}"
                    for line, row in zip(src_lines, span)
                ):
                    errors.append(f"[{q.id}] T5 source_lines differ from the indexed excerpt")
                for before, after in zip(span, span[1:]):
                    if (before["work_code"], before["route_code"], before["scene_id"]) == (
                        after["work_code"], after["route_code"], after["scene_id"]
                    ) and after["line_no"] != before["line_no"] + 1:
                        errors.append(f"[{q.id}] T5 excerpt crosses a missing or redacted line")
                        break
            source_tags = [control_tags(line) for line in src_lines]
            required = [tag for line in source_tags for tag in line]
            if q.ground_truth.required_tags != required:
                errors.append(f"[{q.id}] T5 required_tags differ from the source tag sequence")
            if q.ground_truth.reference_translation and source_tags != [
                control_tags(line) for line in q.ground_truth.reference_translation
            ]:
                errors.append(f"[{q.id}] T5 reference must preserve tags on their source lines")

    counts = [option_keys[k] for k in "ABCD"]
    if sum(counts) >= 4 and max(counts) - min(counts) > 1:
        errors.append(f"T2 correct options are imbalanced: {dict(sorted(option_keys.items()))}")

    # 3. Depth bucket uniformity check (all 5 buckets populated, each 10%..32% of suite)
    total_q = len(items)
    all_buckets = ["0-20%", "20-40%", "40-60%", "60-80%", "80-100%"]
    for b in all_buckets:
        cnt = bucket_counts.get(b, 0)
        if cnt == 0:
            errors.append(f"Depth bucket {b} has 0 questions")
        elif total_q >= 20:
            ratio = cnt / total_q
            if ratio < 0.10 or ratio > 0.34:
                warnings.append(f"Depth bucket {b} skewed: {cnt}/{total_q} ({ratio:.1%})")

    return {
        "suite_id": suite_id,
        "total_questions": total_q,
        "passed": len(errors) == 0,
        "track_counts": dict(track_counts),
        "bucket_counts": {b: bucket_counts.get(b, 0) for b in all_buckets},
        "error_count": len(errors),
        "warning_count": len(warnings),
        "errors": errors,
        "warnings": warnings,
    }
