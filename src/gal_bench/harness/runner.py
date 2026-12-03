"""Stateless Single-Turn Execution Harness with KV Cache Warmup & 3-Arm Ablation Scheduling."""

from __future__ import annotations

import concurrent.futures
import json
from pathlib import Path
from typing import Any

from gal_bench.harness.clients import BaseEvalClient, ModelResponse
from gal_bench.harness.regimes import HybridSceneRetriever, prepare_regime_context
from gal_bench.questions.schema import QuestionItem
from gal_bench.questions.validator import load_questions

SYSTEM_PROMPT = """你正在参与 Gal-Context-Bench v1.0 长上下文严格评测。请严格遵守以下规则：
1. 【唯一事实依据声明】本测试输入的日文剧本可能经过特定修订（反事实改编）。你的所有回答必须严格以本次输入文本为唯一事实依据，严禁引用任何外部知识、原作记忆或社区二创梗。
2. 【定位锚点格式】文本中每行均带有定位锚点 `[W:R:S:L]`（例如 `[SNU:CH01:S001:L015]`）。凡题目要求提供锚点时，必须原样输出精确锚点字符串。
3. 【严格 JSON 输出】仅输出合法的单个 JSON 对象，不要输出任何额外解释、Markdown 代码块围栏之外的废话或寒暄。"""


def build_question_prompt(q: QuestionItem, glossary_2k: str | None = None) -> str:
    parts = [f"[QID:{q.id}] [TRACK:{q.track}]"]
    if glossary_2k:
        parts.append(f"【参考术语表（≤2K Token 对照组）】\n{glossary_2k}\n")
    parts.append(q.question)
    if q.options:
        opts = "\n".join(f"{k}. {v}" for k, v in q.options.items())
        parts.append(f"\n选项：\n{opts}")
    if q.track == "T5_context_localization" and q.ground_truth.source_lines:
        numbered = "\n".join(
            f"{i + 1}. {line}" for i, line in enumerate(q.ground_truth.source_lines)
        )
        parts.append(
            f"\n待翻译日文片段（共 {len(q.ground_truth.source_lines)} 句，请严格按顺序逐句输出 JSON "
            f'{{"translations": ["第1句译文", ...]}}，行数必须严格为 {len(q.ground_truth.source_lines)}，'
            f"保留所有原始控制标签，不加任何额外说明）：\n{numbered}"
        )
    return "\n".join(parts)


def run_evaluation_arm(
    client: BaseEvalClient,
    questions: list[QuestionItem],
    arm: str,  # "closed_book" | "open_book" | "counterfactual" | "t5_glossary_2k" | "t5_zero_ctx"
    output_jsonl: Path,
    corpus_text: str = "",
    regime_mode: str = "native",
    glossary_2k_text: str | None = None,
    concurrency: int = 4,
    resume: bool = True,
) -> list[dict[str, Any]]:
    """Run one evaluation arm with serial Question-1 KV Cache warmup followed by bounded concurrency."""
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)

    # Filter questions applicable to this arm
    selected: list[QuestionItem] = []
    for q in questions:
        if arm == "closed_book":
            if "closed_book" in q.ablation_arm:
                selected.append(q)
        elif arm == "open_book":
            if "open_book" in q.ablation_arm:
                selected.append(q)
        elif arm == "counterfactual":
            if q.track == "T4_counterfactual_faithfulness":
                selected.append(q)
        elif arm in ("t5_glossary_2k", "t5_zero_ctx"):
            if q.track == "T5_context_localization":
                selected.append(q)
        else:
            raise ValueError(f"Unsupported arm: {arm!r}")

    # Load already-completed question IDs when resuming
    existing: dict[str, dict[str, Any]] = {}
    if resume and output_jsonl.exists():
        with output_jsonl.open("r", encoding="utf-8") as fp:
            for line in fp:
                line = line.strip()
                if line:
                    rec = json.loads(line)
                    existing[rec["question_id"]] = rec

    pending = [q for q in selected if q.id not in existing]
    if not pending:
        return list(existing.values())

    # Prepare static prefix (or retriever for 1m_rag)
    static_prefix = ""
    retriever: HybridSceneRetriever | None = None
    if arm in ("open_book", "counterfactual"):
        if regime_mode == "1m_rag":
            retriever = HybridSceneRetriever(corpus_text)
        else:
            static_prefix, _ = prepare_regime_context(corpus_text, mode=regime_mode)

    def _run_one(q: QuestionItem) -> dict[str, Any]:
        q_prompt = build_question_prompt(
            q,
            glossary_2k=glossary_2k_text if arm == "t5_glossary_2k" else None,
        )
        if arm in ("open_book", "counterfactual") and regime_mode == "1m_rag":
            prefix, _ = prepare_regime_context(
                corpus_text,
                mode="1m_rag",
                question_text=q_prompt,
                retriever=retriever,
            )
        else:
            prefix = static_prefix

        resp: ModelResponse = client.generate(
            system_prompt=SYSTEM_PROMPT,
            static_prefix=prefix,
            question_prompt=q_prompt,
        )
        return {
            "question_id": q.id,
            "work": q.work,
            "track": q.track,
            "arm": arm,
            "regime_mode": regime_mode if arm in ("open_book", "counterfactual") else "none",
            "depth_pct": q.depth_pct,
            "depth_bucket": q.depth_bucket,
            "model": resp.model,
            "response_text": resp.text,
            "prompt_tokens": resp.prompt_tokens,
            "cached_tokens": resp.cached_tokens,
            "completion_tokens": resp.completion_tokens,
            "ttft_ms": resp.ttft_ms,
            "total_latency_ms": resp.total_latency_ms,
            "usd_cost": resp.usd_cost,
        }

    new_records: list[dict[str, Any]] = []

    def _append_record(rec: dict[str, Any]) -> None:
        with output_jsonl.open("a", encoding="utf-8") as fp:
            fp.write(json.dumps(rec, ensure_ascii=False) + "\n")
        new_records.append(rec)

    # Step 1: Serial warmup on Question 1 to populate server-side KV Cache
    first_rec = _run_one(pending[0])
    _append_record(first_rec)

    # Step 2: Run remaining questions concurrently within KV Cache TTL
    rest = pending[1:]
    if rest:
        if concurrency <= 1:
            for q in rest:
                _append_record(_run_one(q))
        else:
            with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
                futures = [pool.submit(_run_one, q) for q in rest]
                for fut in concurrent.futures.as_completed(futures):
                    _append_record(fut.result())

    all_records = list(existing.values()) + new_records
    all_records.sort(key=lambda r: r["question_id"])
    return all_records


def run_suite_3arm(
    client: BaseEvalClient,
    questions_path: Path,
    dataset_dir: Path,
    run_dir: Path,
    variant: str = "sfw",
    corpus_mode: str = "pure",
    regime_mode: str = "native",
    glossary_path: Path | None = None,
    concurrency: int = 4,
) -> dict[str, list[dict[str, Any]]]:
    """Execute full 3-Arm Ablation (Closed-Book, Open-Book, Counterfactual) + T5 Glossary Baseline."""
    questions = load_questions(questions_path)
    orig_corpus = (dataset_dir / f"corpus_{corpus_mode}_{variant}.txt").read_text(encoding="utf-8")
    cf_path = dataset_dir / f"corpus_{corpus_mode}_{variant}_cf.txt"
    cf_corpus = cf_path.read_text(encoding="utf-8") if cf_path.exists() else orig_corpus

    glossary_txt = None
    if glossary_path and glossary_path.exists():
        gdata = json.loads(glossary_path.read_text(encoding="utf-8"))
        glossary_txt = json.dumps(gdata, ensure_ascii=False, indent=1)

    outputs: dict[str, list[dict[str, Any]]] = {}
    outputs["closed_book"] = run_evaluation_arm(
        client,
        questions,
        arm="closed_book",
        output_jsonl=run_dir / "arm0_closed_book.jsonl",
        concurrency=concurrency,
    )
    outputs["open_book"] = run_evaluation_arm(
        client,
        questions,
        arm="open_book",
        output_jsonl=run_dir / f"arm1_open_book_{regime_mode}.jsonl",
        corpus_text=orig_corpus,
        regime_mode=regime_mode,
        concurrency=concurrency,
    )
    outputs["counterfactual"] = run_evaluation_arm(
        client,
        questions,
        arm="counterfactual",
        output_jsonl=run_dir / f"arm2_counterfactual_{regime_mode}.jsonl",
        corpus_text=cf_corpus,
        regime_mode=regime_mode,
        concurrency=concurrency,
    )
    if glossary_txt:
        outputs["t5_glossary_2k"] = run_evaluation_arm(
            client,
            questions,
            arm="t5_glossary_2k",
            output_jsonl=run_dir / "ctrl_t5_glossary_2k.jsonl",
            glossary_2k_text=glossary_txt,
            concurrency=concurrency,
        )
    return outputs
