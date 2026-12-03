"""LLM-as-a-Judge for T3 semantic reversal analysis and T5 blind Pairwise localization comparison."""

from __future__ import annotations

import hashlib
import json
from typing import Any

from gal_bench.harness.clients import BaseEvalClient
from gal_bench.questions.schema import QuestionItem
from gal_bench.scoring.auto_grader import parse_json_response

T3_JUDGE_SYSTEM = (
    "你是 Gal-Context-Bench 的严格文学与逻辑裁判。"
    "根据黄金解析要点，对被测模型的跨章伏笔回答给出 0-100 整数分，仅返回 JSON："
    '{"score": 0-100, "matched_points": [...], "reason": "..."}'
)

T5_PAIRWISE_SYSTEM = (
    "你是资深日文视觉小说汉化总校对。你会看到一段强语境依赖日文台词原文、关键语境要求，"
    "以及匿名译文 A 与译文 B。请从人物称呼一致性、口癖还原度、潜台词准确度、中文文学流畅度进行盲审比较，"
    '仅返回 JSON：{"winner": "A" | "B" | "tie", "score_a": 0-100, "score_b": 0-100, "reason": "..."}'
)


def judge_t3_response(
    judge_client: BaseEvalClient,
    q: QuestionItem,
    model_response_text: str,
) -> dict[str, Any]:
    """Score a T3 foreshadowing explanation against q.ground_truth.gold_rubric."""
    prompt = (
        f"【题目】\n{q.question}\n\n"
        f"【黄金解析要点】\n" + "\n".join(f"- {pt}" for pt in q.ground_truth.gold_rubric) + "\n\n"
        f"【被测模型回答】\n{model_response_text}"
    )
    resp = judge_client.generate(
        system_prompt=T3_JUDGE_SYSTEM,
        static_prefix="",
        question_prompt=prompt,
        max_output_tokens=1024,
    )
    parsed, _ = parse_json_response(resp.text)
    score = float(parsed.get("score", 0.0)) if parsed else 0.0
    score = max(0.0, min(100.0, score))
    return {"question_id": q.id, "score": score, "raw": parsed or resp.text}


def judge_t5_pairwise(
    judge_client: BaseEvalClient,
    q: QuestionItem,
    full_ctx_translations: list[str],
    baseline_translations: list[str],
) -> dict[str, Any]:
    """Blind Pairwise evaluation with deterministic hash-based A/B position randomization."""
    # Deterministic swap based on question ID so runs are reproducible yet position-unbiased
    h = int(hashlib.sha256(q.id.encode("utf-8")).hexdigest(), 16)
    full_is_a = (h % 2) == 0
    cand_a = full_ctx_translations if full_is_a else baseline_translations
    cand_b = baseline_translations if full_is_a else full_ctx_translations

    prompt = (
        f"【原文日文片段】\n"
        + "\n".join(f"{i + 1}. {s}" for i, s in enumerate(q.ground_truth.source_lines))
        + "\n\n【关键语境依赖点】\n"
        + "\n".join(f"- {d}" for d in q.ground_truth.context_dependencies)
        + "\n\n【匿名译文 A】\n"
        + json.dumps(cand_a, ensure_ascii=False, indent=1)
        + "\n\n【匿名译文 B】\n"
        + json.dumps(cand_b, ensure_ascii=False, indent=1)
    )
    resp = judge_client.generate(
        system_prompt=T5_PAIRWISE_SYSTEM,
        static_prefix="",
        question_prompt=prompt,
        max_output_tokens=1024,
    )
    parsed, _ = parse_json_response(resp.text)
    if not parsed:
        return {
            "question_id": q.id,
            "winner": "tie",
            "full_score": 0.0,
            "baseline_score": 0.0,
        }

    raw_winner = str(parsed.get("winner", "tie")).strip().upper()
    sa = float(parsed.get("score_a", 0.0))
    sb = float(parsed.get("score_b", 0.0))

    if raw_winner == "A":
        winner = "full_ctx" if full_is_a else "baseline"
    elif raw_winner == "B":
        winner = "baseline" if full_is_a else "full_ctx"
    else:
        winner = "tie"

    return {
        "question_id": q.id,
        "winner": winner,
        "full_score": sa if full_is_a else sb,
        "baseline_score": sb if full_is_a else sa,
        "reason": parsed.get("reason", ""),
    }
