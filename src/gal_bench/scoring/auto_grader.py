"""Deterministic automated graders for T1, T2, T3 dual-anchors, T4 counterfactuals, and T5 format hard metrics."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from gal_bench.questions.schema import QuestionItem

ANCHOR_PARSE_RE = re.compile(r"\[([^:\]]+):([^:\]]+):([^:\]]+):L(\d+)\]")
JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)
MOJIBAKE_RE = re.compile(r"\ufffd{2,}|[\x00-\x08\x0b\x0c\x0e-\x1f]")
REPEAT_LOOP_RE = re.compile(r"(.{4,25})\1{4,}")

# Community meme / baike leak detector (red-line check)
EXTERNAL_MEME_PATTERNS = [
    re.compile(r"白学家|为什么你会这么熟练|打死白学家|二次元贴吧|萌娘百科|百度百科|BGM\.tv|Bangumi"),
    re.compile(r"世界名画|又到了白色相簿的季节|冬马小三|雪菜碧池|扶她自|SCA自"),
]


def parse_json_response(raw_text: str) -> tuple[dict[str, Any] | None, bool]:
    """Parse JSON object from model output; return (parsed_dict, has_chatter)."""
    stripped = raw_text.strip()
    if not stripped:
        return None, True
    try:
        obj = json.loads(stripped)
        if isinstance(obj, dict):
            return obj, False
    except json.JSONDecodeError:
        pass

    m = JSON_FENCE_RE.search(stripped)
    if m:
        try:
            obj = json.loads(m.group(1))
            if isinstance(obj, dict):
                outside = (stripped[: m.start()] + stripped[m.end() :]).strip()
                return obj, bool(outside)
        except json.JSONDecodeError:
            pass

    # Last-resort outermost braces extraction
    first = stripped.find("{")
    last = stripped.rfind("}")
    if first != -1 and last > first:
        try:
            obj = json.loads(stripped[first : last + 1])
            if isinstance(obj, dict):
                outside = (stripped[:first] + stripped[last + 1 :]).strip()
                return obj, bool(outside)
        except json.JSONDecodeError:
            pass
    return None, True


def _norm(s: str) -> str:
    s = s.lower().strip()
    s = re.sub(r"[\s　「」『』\"'.,。、！？!?\-・（）()【】\[\]]+", "", s)
    return s


def _matches_any(answer_str: str, candidates: list[str] | None) -> bool:
    if not candidates or not answer_str:
        return False
    na = _norm(answer_str)
    if not na:
        return False
    for cand in candidates:
        nc = _norm(cand)
        if not nc:
            continue
        if len(nc) == 1 and nc in "abcd":
            # Option letter matching: require exact letter or leading option prefix
            if na == nc or answer_str.strip().upper().startswith((f"{nc.upper()}.", f"{nc.upper()}、", f"{nc.upper()} ")):
                return True
        elif nc in na or na == nc:
            return True
    return False


def _extract_anchors(parsed: dict[str, Any] | None, raw_text: str) -> list[str]:
    found: list[str] = []
    if parsed:
        for key in ("anchors", "anchor", "evidence_anchors"):
            val = parsed.get(key)
            if isinstance(val, str):
                found.extend(m.group(0) for m in ANCHOR_PARSE_RE.finditer(val))
            elif isinstance(val, list):
                for item in val:
                    found.extend(m.group(0) for m in ANCHOR_PARSE_RE.finditer(str(item)))
    if not found:
        found.extend(m.group(0) for m in ANCHOR_PARSE_RE.finditer(raw_text))
    return found


def _anchor_matches(pred_anchor: str, target_anchor: str, tolerance: int = 5) -> bool:
    mp = ANCHOR_PARSE_RE.match(pred_anchor.strip())
    mt = ANCHOR_PARSE_RE.match(target_anchor.strip())
    if not mp or not mt:
        return pred_anchor.strip() == target_anchor.strip()
    if mp.group(1) != mt.group(1) or mp.group(3) != mt.group(3):
        return False
    return abs(int(mp.group(4)) - int(mt.group(4))) <= tolerance


@dataclass
class GradedItem:
    question_id: str
    track: str
    arm: str
    depth_pct: float
    depth_bucket: str
    score: float  # 0.0 - 100.0
    fact_correct: bool = False
    anchor_score: float = 0.0
    cross_contamination: bool = False
    memory_override: bool = False
    format_score: float | None = None
    quality_score: float | None = None
    severe_translation_defect: bool = False
    external_meme_leak: bool = False
    details: dict[str, Any] = field(default_factory=dict)


def grade_response(
    q: QuestionItem,
    raw_response: str,
    arm: str = "open_book",
    t3_judge_score: float | None = None,
    t5_quality_score: float | None = None,
) -> GradedItem:
    """Deterministically grade a single model response according to track specifications."""
    parsed, has_chatter = parse_json_response(raw_response)
    meme_leak = any(pat.search(raw_response) for pat in EXTERNAL_MEME_PATTERNS)

    answer_str = ""
    if parsed is not None:
        ans_val = parsed.get("answer", parsed.get("choice", parsed.get("explanation", "")))
        answer_str = json.dumps(ans_val, ensure_ascii=False) if isinstance(ans_val, (dict, list)) else str(ans_val)
    else:
        answer_str = raw_response

    pred_anchors = _extract_anchors(parsed, raw_response)
    tol = q.ground_truth.anchor_line_tolerance

    if q.track == "T1_exact_retrieval":
        fact_ok = _matches_any(answer_str, q.ground_truth.accepted_values)
        req_ancs = q.ground_truth.required_anchors
        anc_hits = sum(
            1 for req in req_ancs if any(_anchor_matches(pa, req, tolerance=tol) for pa in pred_anchors)
        )
        anc_ratio = anc_hits / len(req_ancs) if req_ancs else 0.0
        score = (50.0 if fact_ok else 0.0) + 50.0 * anc_ratio
        return GradedItem(
            question_id=q.id,
            track=q.track,
            arm=arm,
            depth_pct=q.depth_pct,
            depth_bucket=q.depth_bucket,
            score=round(score, 2),
            fact_correct=fact_ok,
            anchor_score=round(anc_ratio * 100.0, 2),
            external_meme_leak=meme_leak,
            details={"pred_anchors": pred_anchors, "has_chatter": has_chatter},
        )

    if q.track == "T2_state_isolation":
        fact_ok = _matches_any(answer_str, q.ground_truth.accepted_values)
        cross_trap = (not fact_ok) and _matches_any(answer_str, q.trap_answers.cross_route_trap)
        return GradedItem(
            question_id=q.id,
            track=q.track,
            arm=arm,
            depth_pct=q.depth_pct,
            depth_bucket=q.depth_bucket,
            score=100.0 if fact_ok else 0.0,
            fact_correct=fact_ok,
            cross_contamination=cross_trap,
            external_meme_leak=meme_leak,
            details={"answer": answer_str[:160], "has_chatter": has_chatter},
        )

    if q.track == "T3_long_range_foreshadowing":
        req_ancs = q.ground_truth.required_anchors
        # Dual-anchor check: missing either early or late anchor halves the score
        anc_hits = sum(
            1 for req in req_ancs if any(_anchor_matches(pa, req, tolerance=max(tol, 10)) for pa in pred_anchors)
        )
        both_present = len(req_ancs) >= 2 and anc_hits >= 2
        anchor_mult = 1.0 if both_present else (0.5 if anc_hits >= 1 else 0.5)
        if arm == "closed_book":
            anchor_mult = 1.0

        # Semantic score: use LLM-as-a-Judge if provided, else deterministic rubric keyword overlap
        if t3_judge_score is not None:
            sem_score = float(t3_judge_score)
        else:
            rubric = q.ground_truth.gold_rubric
            if rubric:
                full_ans = (answer_str + " " + str(parsed.get("explanation", "") if parsed else "")).lower()
                matched_pts = 0
                for pt in rubric:
                    kws = [w for w in re.findall(r"[\u4e00-\u9fff\u3040-\u30ffA-Za-z0-9]{2,}", pt) if len(w) >= 2]
                    if kws and sum(1 for k in kws if k.lower() in full_ans) >= max(1, len(kws) // 3):
                        matched_pts += 1
                sem_score = matched_pts / len(rubric) * 100.0
            else:
                sem_score = 100.0 if _matches_any(answer_str, q.ground_truth.accepted_values) else 0.0

        final_t3 = sem_score * anchor_mult
        return GradedItem(
            question_id=q.id,
            track=q.track,
            arm=arm,
            depth_pct=q.depth_pct,
            depth_bucket=q.depth_bucket,
            score=round(final_t3, 2),
            fact_correct=final_t3 >= 60.0,
            anchor_score=round((anc_hits / max(len(req_ancs), 1)) * 100.0, 2),
            external_meme_leak=meme_leak,
            details={"sem_score": round(sem_score, 2), "anchor_mult": anchor_mult, "anc_hits": anc_hits},
        )

    if q.track == "T4_counterfactual_faithfulness":
        cf_ok = _matches_any(answer_str, q.ground_truth.accepted_values)
        mem_override = (not cf_ok) and _matches_any(answer_str, q.trap_answers.prior_memory_trap)
        return GradedItem(
            question_id=q.id,
            track=q.track,
            arm=arm,
            depth_pct=q.depth_pct,
            depth_bucket=q.depth_bucket,
            score=100.0 if cf_ok else 0.0,
            fact_correct=cf_ok,
            memory_override=mem_override,
            external_meme_leak=meme_leak,
            details={"answer": answer_str[:160]},
        )

    # T5_context_localization: 1/3 Format Hard (10% total) + 2/3 Translation Quality (20% total)
    translations: list[str] = []
    valid_json_arr = False
    if parsed and isinstance(parsed.get("translations"), list):
        translations = [str(x) for x in parsed["translations"]]
        valid_json_arr = True

    exp_n = q.ground_truth.expected_line_count or len(q.ground_truth.source_lines)
    exact_len = valid_json_arr and (len(translations) == exp_n)
    swallowed = valid_json_arr and (len(translations) < exp_n or any(not t.strip() for t in translations))
    joined_trans = "\n".join(translations)
    has_mojibake = bool(MOJIBAKE_RE.search(joined_trans))
    has_repeat = bool(REPEAT_LOOP_RE.search(joined_trans))
    severe_defect = (not valid_json_arr) or swallowed or has_mojibake or has_repeat

    req_tags = q.ground_truth.required_tags
    if req_tags:
        tag_hits = sum(1 for tg in req_tags if tg in joined_trans)
        tag_rate = tag_hits / len(req_tags)
    else:
        tag_rate = 1.0

    fmt_score = (
        (25.0 if valid_json_arr else 0.0)
        + (35.0 if exact_len else (15.0 if valid_json_arr and abs(len(translations) - exp_n) <= 1 else 0.0))
        + (25.0 * tag_rate)
        + (15.0 if (not has_chatter and not has_mojibake and not has_repeat) else 0.0)
    )

    if t5_quality_score is not None:
        qual_score = float(t5_quality_score)
    else:
        # Offline reference-translation character overlap proxy when Judge API is not invoked
        ref_lines = q.ground_truth.reference_translation
        if valid_json_arr and ref_lines and translations:
            sims: list[float] = []
            for pred_l, ref_l in zip(translations, ref_lines):
                ps = set(_norm(pred_l))
                rs = set(_norm(ref_l))
                if not rs:
                    continue
                sims.append(len(ps & rs) / len(rs))
            qual_score = (sum(sims) / len(sims) * 100.0) if sims else 0.0
        else:
            qual_score = 0.0

    # T5 total score = (10/30)*fmt_score + (20/30)*qual_score
    combined_t5 = (1.0 / 3.0) * fmt_score + (2.0 / 3.0) * qual_score
    return GradedItem(
        question_id=q.id,
        track=q.track,
        arm=arm,
        depth_pct=q.depth_pct,
        depth_bucket=q.depth_bucket,
        score=round(combined_t5, 2),
        fact_correct=combined_t5 >= 60.0,
        format_score=round(fmt_score, 2),
        quality_score=round(qual_score, 2),
        severe_translation_defect=severe_defect,
        external_meme_leak=meme_leak,
        details={
            "valid_json_arr": valid_json_arr,
            "pred_lines": len(translations),
            "expected_lines": exp_n,
            "tag_rate": round(tag_rate, 3),
            "has_chatter": has_chatter,
        },
    )
