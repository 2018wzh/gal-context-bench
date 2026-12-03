"""Unified CLI entry point (`gal-bench`) for Gal-Context-Bench v1.0."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from gal_bench.config import ROOT_DIR, load_registry
from gal_bench.corpus.counterfactual import apply_cf_to_dataset
from gal_bench.corpus.pipeline import build_suites
from gal_bench.harness.clients import (
    AnthropicEvalClient,
    BaseEvalClient,
    GeminiEvalClient,
    MockEvalClient,
    OpenAICompatClient,
    PricingConfig,
)
from gal_bench.harness.runner import run_suite_3arm
from gal_bench.questions.validator import load_questions, validate_suite_questions
from gal_bench.scoring.auto_grader import grade_response
from gal_bench.scoring.metrics import compute_suite_metrics
from gal_bench.scoring.report import save_report


def _build_client(args: argparse.Namespace) -> BaseEvalClient:
    pricing = PricingConfig(
        input_per_1m=args.input_price,
        cached_input_per_1m=args.cached_price,
        output_per_1m=args.output_price,
    )
    if args.provider == "mock":
        return MockEvalClient(model=args.model, pricing=pricing)
    if args.provider == "openai":
        return OpenAICompatClient(model=args.model, base_url=args.base_url, pricing=pricing)
    if args.provider == "anthropic":
        return AnthropicEvalClient(model=args.model, pricing=pricing)
    if args.provider == "gemini":
        return GeminiEvalClient(model=args.model, pricing=pricing)
    raise ValueError(f"Unsupported provider: {args.provider}")


def cmd_build_all(args: argparse.Namespace) -> int:
    suites = args.suites if args.suites else None
    build_suites(suite_ids=suites)
    return 0


def cmd_apply_cf(args: argparse.Namespace) -> int:
    reg = load_registry()
    targets = args.suites or list(reg.suites.keys())
    ok = True
    for sid in targets:
        patch_yaml = ROOT_DIR / "benchmarks" / sid / "cf_patch.yaml"
        if not patch_yaml.exists():
            print(f"[SKIP] {sid}: {patch_yaml} not found")
            ok = False
            continue
        for variant in ("sfw", "full"):
            audit = apply_cf_to_dataset(ROOT_DIR / "datasets" / sid, patch_yaml, variant=variant)
            status = "PASS" if audit["passed"] else "FAIL"
            print(f"[{status}] {sid} ({variant}): {audit['patch_count']} patches, errors={len(audit['errors'])}")
            if not audit["passed"]:
                ok = False
                for err in audit["errors"]:
                    print(f"  ERROR: {err}")
    return 0 if ok else 1


def cmd_validate_questions(args: argparse.Namespace) -> int:
    reg = load_registry()
    targets = list(reg.suites.keys()) if args.all else args.suites
    if not targets:
        targets = list(reg.suites.keys())
    all_ok = True
    for sid in targets:
        scfg = reg.suites[sid]
        qpath = ROOT_DIR / "benchmarks" / sid / "questions.jsonl"
        ds_dir = ROOT_DIR / "datasets" / sid
        res = validate_suite_questions(sid, qpath, ds_dir, quota=scfg.question_quota, variant=args.variant)
        val_out = ROOT_DIR / "benchmarks" / sid / "validation_report.json"
        val_out.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
        status = "PASS" if res["passed"] else "FAIL"
        print(
            f"[{status}] {sid}: {res['total_questions']} questions | "
            f"errors={res['error_count']} warnings={res['warning_count']} | "
            f"buckets={res['bucket_counts']}"
        )
        for e in res["errors"]:
            print(f"  ERROR: {e}")
        for w in res["warnings"]:
            print(f"  WARN : {w}")
        if not res["passed"]:
            all_ok = False
    return 0 if all_ok else 1


def cmd_run_eval(args: argparse.Namespace) -> int:
    client = _build_client(args)
    reg = load_registry()
    targets = args.suites or list(reg.suites.keys())
    run_root = Path(args.run_dir)
    for sid in targets:
        qpath = ROOT_DIR / "benchmarks" / sid / "questions.jsonl"
        gpath = ROOT_DIR / "benchmarks" / sid / "glossary_2k.json"
        ds_dir = ROOT_DIR / "datasets" / sid
        print(f"Running 3-arm eval for {sid} ({args.regime_mode}) with {args.provider}:{args.model}...")
        run_suite_3arm(
            client=client,
            questions_path=qpath,
            dataset_dir=ds_dir,
            run_dir=run_root / sid,
            variant=args.variant,
            corpus_mode=args.corpus_mode,
            regime_mode=args.regime_mode,
            glossary_path=gpath if gpath.exists() else None,
            concurrency=args.concurrency,
        )
    return 0


def cmd_score_and_report(args: argparse.Namespace) -> int:
    reg = load_registry()
    targets = args.suites or list(reg.suites.keys())
    run_root = Path(args.run_dir)
    suite_results = {}
    for sid in targets:
        qpath = ROOT_DIR / "benchmarks" / sid / "questions.jsonl"
        qmap = {q.id: q for q in load_questions(qpath)}
        sdir = run_root / sid

        def _load_arm(fname: str) -> list[dict]:
            p = sdir / fname
            if not p.exists():
                return []
            return [json.loads(l) for l in p.open(encoding="utf-8") if l.strip()]

        open_recs = _load_arm(f"arm1_open_book_{args.regime_mode}.jsonl")
        cf_recs = _load_arm(f"arm2_counterfactual_{args.regime_mode}.jsonl")
        closed_recs = _load_arm("arm0_closed_book.jsonl")

        open_graded = [
            grade_response(qmap[r["question_id"]], r["response_text"], arm="open_book")
            for r in open_recs
            if r["question_id"] in qmap
        ]
        cf_graded = [
            grade_response(qmap[r["question_id"]], r["response_text"], arm="counterfactual")
            for r in cf_recs
            if r["question_id"] in qmap
        ]
        closed_graded = [
            grade_response(qmap[r["question_id"]], r["response_text"], arm="closed_book")
            for r in closed_recs
            if r["question_id"] in qmap
        ]
        suite_results[sid] = compute_suite_metrics(
            open_items=open_graded,
            cf_items=cf_graded,
            closed_items=closed_graded,
            telemetry_records=open_recs + cf_recs,
        )

    md_path, json_path = save_report(run_root / "reports", args.model, suite_results)
    print(f"Saved report: {md_path}")
    print(f"Saved metrics: {json_path}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="gal-bench", description="Gal-Context-Bench v1.0 CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_build = sub.add_parser("build-all", help="Extract scripts and build dual-mode Full/SFW corpora")
    p_build.add_argument("suites", nargs="*", help="Optional suite IDs")
    p_build.set_defaults(func=cmd_build_all)

    p_cf = sub.add_parser("apply-cf", help="Apply counterfactual patches and audit consistency")
    p_cf.add_argument("suites", nargs="*", help="Optional suite IDs")
    p_cf.set_defaults(func=cmd_apply_cf)

    p_val = sub.add_parser("validate-questions", help="Validate questions.jsonl against corpora")
    p_val.add_argument("suites", nargs="*")
    p_val.add_argument("--all", action="store_true")
    p_val.add_argument("--variant", default="sfw", choices=["sfw", "full"])
    p_val.set_defaults(func=cmd_validate_questions)

    p_run = sub.add_parser("run-eval", help="Run tool-free stateless 3-arm evaluation")
    p_run.add_argument("--provider", default="mock", choices=["mock", "openai", "anthropic", "gemini"])
    p_run.add_argument("--model", default="mock-4m-savant")
    p_run.add_argument("--base-url", default=None)
    p_run.add_argument("--regime-mode", default="native", choices=["native", "1m_tail", "1m_rag", "1m_summary"])
    p_run.add_argument("--corpus-mode", default="pure", choices=["pure", "tagged"])
    p_run.add_argument("--variant", default="sfw", choices=["sfw", "full"])
    p_run.add_argument("--concurrency", type=int, default=4)
    p_run.add_argument("--run-dir", default="runs/default")
    p_run.add_argument("--input-price", type=float, default=0.10)
    p_run.add_argument("--cached-price", type=float, default=0.01)
    p_run.add_argument("--output-price", type=float, default=0.50)
    p_run.add_argument("suites", nargs="*")
    p_run.set_defaults(func=cmd_run_eval)

    p_rep = sub.add_parser("report", help="Score run logs and generate 5-dimension diagnostic report")
    p_rep.add_argument("--model", default="mock-4m-savant")
    p_rep.add_argument("--regime-mode", default="native")
    p_rep.add_argument("--run-dir", default="runs/default")
    p_rep.add_argument("suites", nargs="*")
    p_rep.set_defaults(func=cmd_score_and_report)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
