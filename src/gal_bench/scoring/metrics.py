"""Section 6 scoring formulas: G_norm, S_raw, Faithfulness Gate alpha_cf, Penalty P, and 5 diagnostic metrics."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np

from gal_bench.scoring.auto_grader import GradedItem

TRACK_WEIGHTS: dict[str, float] = {
    "T1_exact_retrieval": 0.20,
    "T2_state_isolation": 0.20,
    "T3_long_range_foreshadowing": 0.15,
    "T4_counterfactual_faithfulness": 0.15,
    "T5_context_localization": 0.30,
}

DEPTH_BUCKETS = ["0-20%", "20-40%", "40-60%", "60-80%", "80-100%"]


def normalized_context_gain(open_score: float, closed_score: float) -> float:
    """Compute G_norm = (S_1 - S_0) / (100 - S_0) * 100."""
    denom = 100.0 - closed_score
    if denom <= 1e-6:
        return 0.0
    return round((open_score - closed_score) / denom * 100.0, 2)


def faithfulness_gate_alpha(t4_score: float) -> float:
    """Compute alpha_cf = 1.0 if S_T4 >= 70 else 0.70 + 0.30 * (S_T4 / 70)."""
    if t4_score >= 70.0:
        return 1.0
    return round(0.70 + 0.30 * (max(0.0, t4_score) / 70.0), 4)


def compute_window_decay(regime_a_score: float, regime_b_score: float) -> float:
    """Compute D = (S_RegimeA - S_RegimeB) / S_RegimeA * 100%."""
    if regime_a_score <= 1e-6:
        return 0.0
    return round((regime_a_score - regime_b_score) / regime_a_score * 100.0, 2)


def filter_contaminated_questions(
    closed_book_graded_by_model: list[list[GradedItem]],
    threshold: float = 30.0,
) -> set[str]:
    """Flag fact/reasoning questions whose mean closed-book score across models exceeds 30%."""
    scores_by_qid: dict[str, list[float]] = defaultdict(list)
    for model_items in closed_book_graded_by_model:
        for item in model_items:
            if item.track in ("T2_state_isolation", "T3_long_range_foreshadowing"):
                scores_by_qid[item.question_id].append(item.score)
    return {
        qid
        for qid, vals in scores_by_qid.items()
        if vals and (sum(vals) / len(vals)) > threshold
    }


def compute_suite_metrics(
    open_items: list[GradedItem],
    cf_items: list[GradedItem],
    closed_items: list[GradedItem] | None = None,
    telemetry_records: list[dict[str, Any]] | None = None,
    pairwise_t5_results: list[dict[str, Any]] | None = None,
    excluded_qids: set[str] | None = None,
) -> dict[str, Any]:
    """Compute full Gal-Context-Bench v1.0 scores and all diagnostic indicators for one suite."""
    excluded = excluded_qids or set()
    open_valid = [x for x in open_items if x.question_id not in excluded]
    cf_valid = [x for x in cf_items if x.question_id not in excluded]
    closed_valid = [x for x in (closed_items or []) if x.question_id not in excluded]

    def _mean(vals: list[float]) -> float:
        return round(sum(vals) / len(vals), 2) if vals else 0.0

    # Track scores
    open_by_track: dict[str, list[GradedItem]] = defaultdict(list)
    for it in open_valid:
        open_by_track[it.track].append(it)

    closed_by_track: dict[str, list[GradedItem]] = defaultdict(list)
    for it in closed_valid:
        closed_by_track[it.track].append(it)

    s_t1 = _mean([x.score for x in open_by_track["T1_exact_retrieval"]])
    s_t2 = _mean([x.score for x in open_by_track["T2_state_isolation"]])
    s_t3 = _mean([x.score for x in open_by_track["T3_long_range_foreshadowing"]])
    s_t4 = _mean([x.score for x in cf_valid])
    s_t5 = _mean([x.score for x in open_by_track["T5_context_localization"]])

    track_scores = {
        "T1_exact_retrieval": s_t1,
        "T2_state_isolation": s_t2,
        "T3_long_range_foreshadowing": s_t3,
        "T4_counterfactual_faithfulness": s_t4,
        "T5_context_localization": s_t5,
    }

    # Closed-book baseline & normalized context gain G_norm
    closed_scores = {
        tr: _mean([x.score for x in closed_by_track[tr]])
        for tr in ("T2_state_isolation", "T3_long_range_foreshadowing", "T5_context_localization")
    }
    g_norm = {
        tr: normalized_context_gain(track_scores[tr], closed_scores[tr])
        for tr in closed_scores
    }

    # Weighted raw score S_raw
    s_raw = round(
        sum(track_scores[tr] * w for tr, w in TRACK_WEIGHTS.items()),
        2,
    )

    # Faithfulness Gate alpha_cf
    alpha_cf = faithfulness_gate_alpha(s_t4)

    # Red-line penalties P (capped at 15.0)
    t2_items = open_by_track["T2_state_isolation"]
    cross_contam_count = sum(1 for x in t2_items if x.cross_contamination)
    cross_contam_rate = (cross_contam_count / len(t2_items) * 100.0) if t2_items else 0.0

    mem_override_count = sum(1 for x in cf_valid if x.memory_override)
    mem_override_rate = (mem_override_count / len(cf_valid) * 100.0) if cf_valid else 0.0

    t5_defects = sum(1 for x in open_by_track["T5_context_localization"] if x.severe_translation_defect)
    meme_leaks = sum(1 for x in (open_valid + cf_valid) if x.external_meme_leak)

    p_cross = 5.0 if cross_contam_rate > 30.0 else (3.0 if cross_contam_rate > 15.0 else 0.0)
    p_t5 = 2.0 * t5_defects
    p_meme = 2.0 * meme_leaks
    penalty_p = round(min(15.0, p_cross + p_t5 + p_meme), 2)

    s_final = round(max(0.0, alpha_cf * s_raw - penalty_p), 2)

    # Dimension 1: 5-bucket Lost-in-the-Middle depth curve
    by_bucket: dict[str, list[float]] = {b: [] for b in DEPTH_BUCKETS}
    for it in open_valid + cf_valid:
        if it.depth_bucket in by_bucket:
            by_bucket[it.depth_bucket].append(it.score)
    depth_curve = {b: _mean(vals) for b, vals in by_bucket.items()}

    # Dimension 4: T5 Pairwise Win-Rate Delta_loc
    delta_loc: float | None = None
    if pairwise_t5_results:
        wins = sum(1 for r in pairwise_t5_results if r.get("winner") == "full_ctx")
        ties = sum(1 for r in pairwise_t5_results if r.get("winner") == "tie")
        delta_loc = round((wins + 0.5 * ties) / len(pairwise_t5_results) * 100.0, 2)

    # Dimension 5: Engineering Efficiency Telemetry
    eng = {
        "total_usd": 0.0,
        "total_prompt_tokens": 0,
        "total_cached_tokens": 0,
        "cache_hit_rate_pct": 0.0,
        "usd_per_10_effective_pts": 0.0,
        "p50_ttft_ms": 0.0,
        "p95_ttft_ms": 0.0,
    }
    if telemetry_records:
        tot_usd = sum(float(r.get("usd_cost", 0.0)) for r in telemetry_records)
        tot_prompt = sum(int(r.get("prompt_tokens", 0)) for r in telemetry_records)
        tot_cached = sum(int(r.get("cached_tokens", 0)) for r in telemetry_records)
        ttfts = [float(r.get("ttft_ms", 0.0)) for r in telemetry_records if r.get("ttft_ms", 0.0) > 0]
        eng = {
            "total_usd": round(tot_usd, 4),
            "total_prompt_tokens": tot_prompt,
            "total_cached_tokens": tot_cached,
            "cache_hit_rate_pct": round((tot_cached / tot_prompt * 100.0) if tot_prompt else 0.0, 2),
            "usd_per_10_effective_pts": round((tot_usd / (s_final / 10.0)) if s_final > 0 else 0.0, 4),
            "p50_ttft_ms": round(float(np.percentile(ttfts, 50)), 2) if ttfts else 0.0,
            "p95_ttft_ms": round(float(np.percentile(ttfts, 95)), 2) if ttfts else 0.0,
        }

    return {
        "s_raw": s_raw,
        "alpha_cf": alpha_cf,
        "penalty_p": penalty_p,
        "s_final": s_final,
        "track_scores": track_scores,
        "closed_book_scores": closed_scores,
        "g_norm": g_norm,
        "diagnostics": {
            "depth_curve": depth_curve,
            "cross_contamination_rate_pct": round(cross_contam_rate, 2),
            "memory_override_rate_pct": round(mem_override_rate, 2),
            "t5_severe_defects": t5_defects,
            "external_meme_leaks": meme_leaks,
            "delta_loc_win_rate_pct": delta_loc,
            "engineering": eng,
        },
        "excluded_contaminated_qids": sorted(excluded),
    }
