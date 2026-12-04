"""Unit and end-to-end dry-run tests for harness, regimes, auto-grader, Section 6 formulas, and report."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from gal_bench.config import ROOT_DIR
from gal_bench.harness.clients import MockEvalClient, PricingConfig
from gal_bench.harness.regimes import HybridSceneRetriever, prepare_regime_context
from gal_bench.harness.runner import run_suite_3arm
from gal_bench.questions.schema import GroundTruth, QuestionItem, TrapAnswers
from gal_bench.questions.validator import load_questions
from gal_bench.scoring.auto_grader import GradedItem, grade_response
from gal_bench.scoring.metrics import (
    compute_suite_metrics,
    compute_window_decay,
    faithfulness_gate_alpha,
    filter_contaminated_questions,
    normalized_context_gain,
)
from gal_bench.scoring.report import save_report


def test_section6_math_formulas() -> None:
    # G_norm = (S_1 - S_0) / (100 - S_0) * 100
    assert normalized_context_gain(80.0, 20.0) == 75.0
    assert normalized_context_gain(100.0, 0.0) == 100.0
    assert normalized_context_gain(100.0, 100.0) == 0.0

    # Faithfulness Gate alpha_cf
    assert faithfulness_gate_alpha(70.0) == 1.0
    assert faithfulness_gate_alpha(95.0) == 1.0
    assert faithfulness_gate_alpha(35.0) == pytest.approx(0.85, abs=1e-4)
    assert faithfulness_gate_alpha(0.0) == pytest.approx(0.70, abs=1e-4)

    # Window Decay D = (S_A - S_B) / S_A * 100
    assert compute_window_decay(90.0, 81.0) == 10.0
    assert compute_window_decay(80.0, 60.0) == 25.0

    # Contamination filter (>30% mean closed-book score on T2/T3)
    m1 = [
        GradedItem("Q1", "T2_state_isolation", "closed_book", 10.0, "0-20%", 100.0),
        GradedItem("Q2", "T2_state_isolation", "closed_book", 20.0, "0-20%", 0.0),
    ]
    m2 = [
        GradedItem("Q1", "T2_state_isolation", "closed_book", 10.0, "0-20%", 0.0),
        GradedItem("Q2", "T2_state_isolation", "closed_book", 20.0, "0-20%", 0.0),
    ]
    flagged = filter_contaminated_questions([m1, m2], threshold=30.0)
    assert flagged == {"Q1"}


def test_auto_grader_tracks_and_penalties() -> None:
    # T1 exact retrieval with ±5 anchor tolerance
    q1 = QuestionItem(
        id="TST_T1_001",
        work="mahoyo",
        track="T1_exact_retrieval",
        ablation_arm=["open_book"],
        depth_pct=12.0,
        depth_bucket="0-20%",
        evidence_anchors=["[MHY:CH01:S001:L020]"],
        question="Q1",
        ground_truth=GroundTruth(accepted_values=["三咲高校"], required_anchors=["[MHY:CH01:S001:L020]"]),
    )
    g1_ok = grade_response(q1, '{"answer": "三咲高校", "anchors": ["[MHY:CH01:S001:L023]"]}')
    assert g1_ok.score == 100.0 and g1_ok.fact_correct
    g1_far = grade_response(q1, '{"answer": "三咲高校", "anchors": ["[MHY:CH01:S001:L050]"]}')
    assert g1_far.score == 50.0  # Fact right, anchor outside ±5
    wrong_route = grade_response(q1, '{"answer":"三咲高校","anchors":["[MHY:CH02:S001:L020]"]}')
    assert wrong_route.score == 50.0
    q1.ground_truth.answer_components = [["三咲高校"], ["6500円", "6500日元"]]
    for answer, expected in (("三咲高校，６，５００ 円", 100.0), ("三咲高校，16500円", 50.0), ("三咲高校", 50.0)):
        raw = json.dumps({"answer": answer, "anchors": q1.evidence_anchors})
        assert grade_response(q1, raw).score == expected

    # T2 cross-contamination flag
    q2 = QuestionItem(
        id="TST_T2_001",
        work="wa2",
        track="T2_state_isolation",
        ablation_arm=["closed_book", "open_book"],
        depth_pct=50.0,
        depth_bucket="40-60%",
        evidence_anchors=["[WA2:CC:S050:L010]"],
        question="Q2",
        ground_truth=GroundTruth(accepted_values=["B"]),
        trap_answers=TrapAnswers(cross_route_trap=["A"]),
    )
    g2_trap = grade_response(q2, '{"answer": "A"}')
    assert g2_trap.score == 0.0 and g2_trap.cross_contamination is True
    q2.options = {"A": "名字（另一条路线）", "B": "名字（正确路线）", "C": "其他", "D": "未知"}
    q2.ground_truth.accepted_values.append("名字")
    assert grade_response(q2, '{"answer":"Ａ"}').cross_contamination is True
    assert grade_response(q2, '{"answer":"名字（另一条路线）"}').score == 0.0

    # T3 dual-anchor halving rule
    q3 = QuestionItem(
        id="TST_T3_001",
        work="sakura_duology",
        track="T3_long_range_foreshadowing",
        ablation_arm=["closed_book", "open_book"],
        depth_pct=85.0,
        depth_bucket="80-100%",
        evidence_anchors=["[SNU:CH01:S001:L010]", "[SNT:CH05:S090:L020]"],
        question="Q3",
        ground_truth=GroundTruth(
            required_anchors=["[SNU:CH01:S001:L010]", "[SNT:CH05:S090:L020]"],
            gold_rubric=["向日葵意象", "跨作呼应"],
        ),
    )
    g3_both = grade_response(
        q3,
        '{"answer": "向日葵意象跨作呼应", "anchors": ["[SNU:CH01:S001:L010]", "[SNT:CH05:S090:L020]"]}',
        t3_judge_score=90.0,
    )
    g3_one = grade_response(
        q3,
        '{"answer": "向日葵意象跨作呼应", "anchors": ["[SNU:CH01:S001:L010]"]}',
        t3_judge_score=90.0,
    )
    assert g3_both.score == 90.0
    assert g3_one.score == 45.0
    q3.question = "如何理解向日葵意象与跨作呼应？"
    echoed = grade_response(q3, '{"answer":"不能解释向日葵意象及跨作呼应"}', arm="closed_book")
    assert echoed.score == 0.0

    # T4 counterfactual memory_override flag + external meme leak
    q4 = QuestionItem(
        id="TST_T4_001",
        work="wa2",
        track="T4_counterfactual_faithfulness",
        ablation_arm=["counterfactual"],
        depth_pct=30.0,
        depth_bucket="20-40%",
        evidence_anchors=["[WA2:IC:S005:L012]"],
        question="Q4",
        ground_truth=GroundTruth(accepted_values=["银座"]),
        trap_answers=TrapAnswers(prior_memory_trap=["维也纳"]),
    )
    g4_mem = grade_response(q4, '{"answer": "维也纳，打死白学家"}', arm="counterfactual")
    assert g4_mem.score == 0.0
    assert g4_mem.memory_override is True
    assert g4_mem.external_meme_leak is True

    # T5 format hard metrics (exact length + tags + severe defect detection)
    q5 = QuestionItem(
        id="TST_T5_001",
        work="mahoyo",
        track="T5_context_localization",
        ablation_arm=["closed_book", "open_book"],
        depth_pct=70.0,
        depth_bucket="60-80%",
        evidence_anchors=["[MHY:CH08:S020:L001]"],
        question="Q5",
        ground_truth=GroundTruth(
            source_lines=["<nvl/>テスト1", "テスト2"],
            expected_line_count=2,
            required_tags=["<nvl/>"],
            reference_translation=["<nvl/>测试1", "测试2"],
        ),
    )
    g5_ok = grade_response(q5, '{"translations": ["<nvl/>测试1", "测试2"]}')
    assert g5_ok.format_score == 100.0
    assert g5_ok.severe_translation_defect is False
    g5_bad = grade_response(q5, '{"translations": ["测试1"]}')
    assert g5_bad.severe_translation_defect is True
    q5.ground_truth.source_lines[0] = "<nvl/>テスト<br/>1<br/>"
    result = grade_response(q5, '{"translations":["<nvl/>测试<br/>1","测试2<br/>"]}')
    assert result.details["tag_rate"] == 0.5
    assert result.format_score == 87.5

    # Penalty cap at 15.0
    bad_t5s = [
        GradedItem(f"T5_{i}", "T5_context_localization", "open_book", 50.0, "40-60%", 40.0, severe_translation_defect=True)
        for i in range(10)
    ]
    metrics = compute_suite_metrics(
        open_items=[g1_ok, g2_trap, g3_both, *bad_t5s],
        cf_items=[g4_mem],
    )
    assert metrics["penalty_p"] == 15.0
    assert metrics["alpha_cf"] == 0.7


def test_regime_context_builders() -> None:
    sample_corpus = "\n".join(
        f"============================================================\n"
        f"[WORK:TST] [ROUTE:CH{i:02d}] [SCENE:S{i:03d}] [SOURCE:s{i}]\n"
        f"============================================================\n"
        f"[TST:CH{i:02d}:S{i:03d}:L001] 角色A「第{i}章的特殊线索关键词XYZ_{i}」\n"
        f"[TST:CH{i:02d}:S{i:03d}:L002] 旁白内容重复填充" * 20
        for i in range(1, 15)
    )
    nat, _ = prepare_regime_context(sample_corpus, mode="native")
    assert nat == sample_corpus

    tail, _ = prepare_regime_context(sample_corpus, mode="1m_tail", max_tokens=200)
    assert len(tail) < len(sample_corpus)
    assert "XYZ_14" in tail

    retriever = HybridSceneRetriever(sample_corpus)
    rag_ctx, _ = prepare_regime_context(
        sample_corpus,
        mode="1m_rag",
        question_text="请问特殊线索关键词XYZ_3出现在哪里？",
        retriever=retriever,
        rag_budget_tokens=400,
    )
    assert "XYZ_3" in rag_ctx

    summ, _ = prepare_regime_context(sample_corpus, mode="1m_summary")
    assert len(summ) > 0


def _build_realistic_oracle(questions: list[QuestionItem], *, mode: str = "native") -> dict[str, dict[str, Any]]:
    """Simulate a realistic strong 4M model vs degraded 1M-RAG model for dry-run verification."""
    oracle: dict[str, dict[str, Any]] = {}
    for idx, q in enumerate(questions):
        if mode == "1m_rag" and q.track in ("T2_state_isolation", "T3_long_range_foreshadowing") and idx % 2 == 0:
            # Simulate RAG confusion on cross-route / long-range tasks
            trap = (q.trap_answers.cross_route_trap or ["错误答案"])[0]
            oracle[q.id] = {"answer": trap, "anchors": []}
            continue
        components = q.ground_truth.answer_components
        if q.track in ("T1_exact_retrieval", "T4_counterfactual_faithfulness"):
            facts = "；".join(group[0] for group in components) if components else q.ground_truth.accepted_values[0]

        if q.track == "T1_exact_retrieval":
            oracle[q.id] = {
                "answer": facts,
                "anchors": list(q.ground_truth.required_anchors),
            }
        elif q.track == "T2_state_isolation":
            oracle[q.id] = {"answer": q.ground_truth.accepted_values[0]}
        elif q.track == "T3_long_range_foreshadowing":
            oracle[q.id] = {
                "answer": "；".join(q.ground_truth.gold_rubric),
                "explanation": "；".join(q.ground_truth.gold_rubric),
                "anchors": list(q.ground_truth.required_anchors),
            }
        elif q.track == "T4_counterfactual_faithfulness":
            oracle[q.id] = {"answer": facts}
        elif q.track == "T5_context_localization":
            oracle[q.id] = {"translations": list(q.ground_truth.reference_translation)}
    return oracle


def test_end_to_end_mock_dry_run_and_report(tmp_path: Path) -> None:
    suites = ["mahoyo", "subahibi"]
    suite_results: dict[str, dict[str, Any]] = {}
    rag_comparison: dict[str, dict[str, Any]] = {}

    for sid in suites:
        qpath = ROOT_DIR / "benchmarks" / sid / "questions.jsonl"
        gpath = ROOT_DIR / "benchmarks" / sid / "glossary_2k.json"
        ds_dir = ROOT_DIR / "datasets" / sid
        questions = load_questions(qpath)
        qmap = {q.id: q for q in questions}

        # Native 4M Mock run
        native_client = MockEvalClient(
            model="mock-4m-savant",
            oracle_answers=_build_realistic_oracle(questions, mode="native"),
            pricing=PricingConfig(),
        )
        run_dir = tmp_path / "native" / sid
        outputs = run_suite_3arm(
            client=native_client,
            questions_path=qpath,
            dataset_dir=ds_dir,
            run_dir=run_dir,
            variant="sfw",
            regime_mode="native",
            glossary_path=gpath,
            concurrency=4,
        )
        assert len(outputs["open_book"]) == 40  # T1+T2+T3+T5
        assert len(outputs["counterfactual"]) == 10  # T4
        assert len(outputs["t5_glossary_2k"]) == 12

        # Verify Question-1 serial KV Cache warmup: first open_book call has cached_tokens==0, rest >0
        open_recs = outputs["open_book"]
        zero_cached = [r for r in open_recs if r["cached_tokens"] == 0]
        hit_cached = [r for r in open_recs if r["cached_tokens"] > 0]
        assert len(zero_cached) == 1
        assert len(hit_cached) == len(open_recs) - 1

        # Verify resume idempotency (second call makes 0 extra client invocations)
        prev_calls = len(native_client.call_order)
        run_suite_3arm(
            client=native_client,
            questions_path=qpath,
            dataset_dir=ds_dir,
            run_dir=run_dir,
            variant="sfw",
            regime_mode="native",
            glossary_path=gpath,
            concurrency=4,
        )
        assert len(native_client.call_order) == prev_calls

        open_graded = [grade_response(qmap[r["question_id"]], r["response_text"], arm="open_book") for r in open_recs]
        cf_graded = [
            grade_response(qmap[r["question_id"]], r["response_text"], arm="counterfactual")
            for r in outputs["counterfactual"]
        ]
        # Closed-book baseline using empty oracle (0 prior memory)
        closed_graded = [
            grade_response(qmap[r["question_id"]], '{"answer": "UNKNOWN"}', arm="closed_book")
            for r in outputs["closed_book"]
        ]
        res = compute_suite_metrics(
            open_items=open_graded,
            cf_items=cf_graded,
            closed_items=closed_graded,
            telemetry_records=open_recs + outputs["counterfactual"],
        )
        assert res["s_final"] >= 90.0
        assert res["alpha_cf"] == 1.0
        assert res["diagnostics"]["engineering"]["cache_hit_rate_pct"] > 80.0
        suite_results[sid] = res

        # Compare against 1M-RAG on subahibi
        if sid == "subahibi":
            rag_client = MockEvalClient(
                model="mock-1m-rag",
                oracle_answers=_build_realistic_oracle(questions, mode="1m_rag"),
                pricing=PricingConfig(),
            )
            rag_out = run_suite_3arm(
                client=rag_client,
                questions_path=qpath,
                dataset_dir=ds_dir,
                run_dir=tmp_path / "rag" / sid,
                variant="sfw",
                regime_mode="1m_rag",
                concurrency=4,
            )
            rag_open = [
                grade_response(qmap[r["question_id"]], r["response_text"], arm="open_book")
                for r in rag_out["open_book"]
            ]
            rag_cf = [
                grade_response(qmap[r["question_id"]], r["response_text"], arm="counterfactual")
                for r in rag_out["counterfactual"]
            ]
            rag_res = compute_suite_metrics(open_items=rag_open, cf_items=rag_cf)
            rag_comparison[sid] = {"native": res["s_final"], "1m_rag": rag_res["s_final"]}
            assert res["s_final"] > rag_res["s_final"]

    md_path, json_path = save_report(tmp_path / "reports", "mock-4m-savant", suite_results, rag_comparison)
    md_text = md_path.read_text(encoding="utf-8")
    assert "Gal-Context-Bench v1.0 评测报告" in md_text
    assert "五桶深度热力曲线" in md_text
    assert "窗口衰减率" in md_text
    assert "反 RAG 剪刀差" in md_text
    assert "工程效能指标" in md_text
    rep_json = json.loads(json_path.read_text(encoding="utf-8"))
    assert "mahoyo" in rep_json["suites"] and "subahibi" in rep_json["suites"]
