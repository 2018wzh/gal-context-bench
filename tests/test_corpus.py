"""Tests verifying built corpora, anchor invariants, counterfactual audits, glossaries, and 200 questions."""

from __future__ import annotations

import json

import pytest
import tiktoken

from gal_bench.config import ROOT_DIR, load_registry
from gal_bench.corpus.counterfactual import apply_cf_to_dataset
from gal_bench.questions.validator import load_index, validate_suite_questions

SUITES = ["mahoyo", "subahibi", "wa2", "sakura_duology"]


@pytest.mark.parametrize("suite_id", SUITES)
def test_corpus_stats_and_anchor_alignment(suite_id: str) -> None:
    ds_dir = ROOT_DIR / "datasets" / suite_id
    stats = json.loads((ds_dir / "stats.json").read_text(encoding="utf-8"))

    # Token scale sanity checks matching our benchmark tiers
    pure_sfw_tok = stats["sfw"]["pure_tokens"]["o200k_base"]
    assert pure_sfw_tok > 650_000
    if suite_id == "mahoyo":
        assert pure_sfw_tok <= 850_000, "Regime A benchmark must fit within 850K tokens"
    elif suite_id == "sakura_duology":
        assert pure_sfw_tok >= 3_000_000, "L4 full-load suite must exceed 3M tokens"

    # Every SFW anchor must exist verbatim in Full index (exact line-number preservation invariant)
    idx_sfw = load_index(ds_dir / "index_sfw.jsonl")
    idx_full = load_index(ds_dir / "index_full.jsonl")
    assert len(idx_sfw) > 0
    assert len(idx_full) >= len(idx_sfw)

    prev_pct = -1.0
    for anc, row in idx_sfw.items():
        assert anc in idx_full, f"SFW anchor missing from Full index: {anc}"
        assert row["depth_pct"] >= prev_pct - 1e-6, f"Non-monotonic depth_pct at {anc}"
        prev_pct = row["depth_pct"]


@pytest.mark.parametrize("suite_id", SUITES)
@pytest.mark.parametrize("variant", ["sfw", "full"])
def test_counterfactual_audits_passed(suite_id: str, variant: str) -> None:
    audit_path = ROOT_DIR / "datasets" / suite_id / f"cf_audit_{variant}.json"
    assert audit_path.exists(), f"Missing CF audit: {audit_path}"
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    assert audit["passed"] is True, f"CF audit failed for {suite_id} ({variant}): {audit['errors']}"
    assert audit["patch_count"] == 10
    assert len(audit["errors"]) == 0
    # Verify CF corpus actually differs from original corpus
    orig = (ROOT_DIR / "datasets" / suite_id / f"corpus_pure_{variant}.txt").read_text(encoding="utf-8")
    cf = (ROOT_DIR / "datasets" / suite_id / f"corpus_pure_{variant}_cf.txt").read_text(encoding="utf-8")
    assert orig != cf
    assert audit["tagged"]["passed"] is True
    for mode in (audit, audit["tagged"]):
        assert all(p["changed_target_anchors"] == sorted(p["target_anchors"]) for p in mode["patches"])


def test_cf_audit_rejects_a_hit_outside_target(tmp_path) -> None:
    patch = tmp_path / "patch.yaml"
    patch.write_text(json.dumps({
        "suite_id": "test",
        "patches": [{
            "patch_id": "CF_01", "depth_bucket": "0-20%", "description": "replace title",
            "original_fact": "old", "counterfactual_fact": "new",
            "target_anchors": ["[TST:R:S:L001]"],
            "replacements": [{"pattern": "old", "replacement": "new"}],
        }],
    }), encoding="utf-8")
    for mode, first in (("pure", "old"), ("tagged", "o<br/>ld")):
        raw = f"[TST:R:S:L001] {first}\n[TST:R:S:L002] old\n"
        (tmp_path / f"corpus_{mode}_sfw.txt").write_text(raw, encoding="utf-8")

    audit = apply_cf_to_dataset(tmp_path, patch)

    assert not audit["passed"]
    assert audit["errors"] == ["[tagged] [CF_01] target anchor not changed: [TST:R:S:L001]"]
    assert not (tmp_path / "corpus_pure_sfw_cf.txt").exists()


@pytest.mark.parametrize("suite_id", SUITES)
@pytest.mark.parametrize("variant", ["sfw", "full"])
def test_question_bank_validation(suite_id: str, variant: str) -> None:
    reg = load_registry()
    scfg = reg.suites[suite_id]
    res = validate_suite_questions(
        suite_id=suite_id,
        questions_path=ROOT_DIR / "benchmarks" / suite_id / "questions.jsonl",
        dataset_dir=ROOT_DIR / "datasets" / suite_id,
        quota=scfg.question_quota,
        variant=variant,
    )
    assert res["passed"] is True, f"{suite_id} ({variant}) errors: {res['errors']}"
    assert res["total_questions"] == 50
    assert res["error_count"] == 0
    assert res["warning_count"] == 0


@pytest.mark.parametrize("suite_id", SUITES)
def test_glossary_2k_budget(suite_id: str) -> None:
    gpath = ROOT_DIR / "benchmarks" / suite_id / "glossary_2k.json"
    assert gpath.exists()
    text = gpath.read_text(encoding="utf-8")
    data = json.loads(text)
    assert isinstance(data, dict) and len(data) > 0
    enc = tiktoken.get_encoding("o200k_base")
    tok_count = len(enc.encode(text))
    assert tok_count <= 2000, f"{suite_id} glossary exceeds 2K token budget: {tok_count}"
