"""Declarative Counterfactual Perturbation Engine with global consistency auditing."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field


_LINE_ANCHOR = re.compile(r"^\[([^:]+):([^:]+):([^:]+):L\d+\]")


class ReplacementRule(BaseModel):
    pattern: str
    replacement: str
    is_regex: bool = False
    min_hits: int = 1


class CounterfactualPatch(BaseModel):
    patch_id: str
    depth_bucket: str
    description: str
    original_fact: str
    counterfactual_fact: str
    target_anchors: list[str]
    scope_routes: list[str] = Field(default_factory=list)  # empty => global
    scope_work_codes: list[str] = Field(default_factory=list)
    replacements: list[ReplacementRule]
    forbidden_residual_patterns: list[str] = Field(default_factory=list)


class CounterfactualPatchSet(BaseModel):
    suite_id: str
    patches: list[CounterfactualPatch]


def _line_in_scope(line: str, patch: CounterfactualPatch) -> bool:
    if not patch.scope_routes and not patch.scope_work_codes:
        return True
    m = _LINE_ANCHOR.match(line)
    if not m:
        return False
    wcode, rcode = m.group(1), m.group(2)
    if patch.scope_work_codes and wcode not in patch.scope_work_codes:
        return False
    if patch.scope_routes and rcode not in patch.scope_routes:
        return False
    return True


def apply_counterfactual_patches(
    corpus_text: str,
    patch_set: CounterfactualPatchSet,
) -> tuple[str, dict[str, Any]]:
    """Apply all patches to a corpus and verify zero residual leaks of original facts."""
    lines = corpus_text.splitlines(keepends=True)
    audit_records: list[dict[str, Any]] = []
    errors: list[str] = []

    for patch in patch_set.patches:
        rule_hits: list[dict[str, Any]] = []
        changed_samples: list[dict[str, str]] = []
        targets = set(patch.target_anchors)
        original_targets: dict[int, str] = {}

        for rule in patch.replacements:
            hits = 0
            pat = re.compile(rule.pattern) if rule.is_regex else None
            for i, line in enumerate(lines):
                if not _line_in_scope(line, patch):
                    continue
                if pat is not None:
                    new_line, cnt = pat.subn(rule.replacement, line)
                else:
                    cnt = line.count(rule.pattern)
                    new_line = line.replace(rule.pattern, rule.replacement) if cnt else line
                if cnt > 0:
                    if new_line != line and line.split(" ", 1)[0] in targets:
                        original_targets.setdefault(i, line)
                    hits += cnt
                    if len(changed_samples) < 3:
                        changed_samples.append(
                            {"before": line.strip()[:140], "after": new_line.strip()[:140]}
                        )
                    lines[i] = new_line

            rule_hits.append(
                {
                    "pattern": rule.pattern,
                    "replacement": rule.replacement,
                    "hits": hits,
                    "min_hits": rule.min_hits,
                }
            )
            if hits < rule.min_hits:
                errors.append(
                    f"[{patch.patch_id}] pattern {rule.pattern!r} matched {hits} < min_hits {rule.min_hits}"
                )

        changed_targets = {
            line.split(" ", 1)[0] for i, line in original_targets.items() if lines[i] != line
        }
        for target in sorted(targets - changed_targets):
            errors.append(f"[{patch.patch_id}] target anchor not changed: {target}")

        # Residual check inside scope
        residuals: list[dict[str, Any]] = []
        for forb in patch.forbidden_residual_patterns:
            fpat = re.compile(forb)
            res_count = 0
            res_examples: list[str] = []
            for line in lines:
                if not _line_in_scope(line, patch):
                    continue
                if fpat.search(line):
                    res_count += 1
                    if len(res_examples) < 3:
                        res_examples.append(line.strip()[:120])
            if res_count > 0:
                residuals.append({"pattern": forb, "count": res_count, "examples": res_examples})
                errors.append(
                    f"[{patch.patch_id}] residual pattern {forb!r} still found {res_count} times"
                )

        audit_records.append(
            {
                "patch_id": patch.patch_id,
                "depth_bucket": patch.depth_bucket,
                "original_fact": patch.original_fact,
                "counterfactual_fact": patch.counterfactual_fact,
                "changed_target_anchors": sorted(changed_targets),
                "target_anchors": patch.target_anchors,
                "rule_hits": rule_hits,
                "residuals": residuals,
                "samples": changed_samples,
            }
        )

    patched_text = "".join(lines)
    audit = {
        "suite_id": patch_set.suite_id,
        "patch_count": len(patch_set.patches),
        "passed": len(errors) == 0,
        "errors": errors,
        "patches": audit_records,
    }
    return patched_text, audit


def apply_cf_to_dataset(
    dataset_dir: Path,
    patch_yaml: Path,
    variant: str = "sfw",
) -> dict[str, Any]:
    """Load cf_patch.yaml and generate counterfactual pure & tagged corpora + audit JSON."""
    raw = yaml.safe_load(patch_yaml.read_text(encoding="utf-8"))
    patch_set = CounterfactualPatchSet(**raw)

    pure_path = dataset_dir / f"corpus_pure_{variant}.txt"
    pure_text = pure_path.read_text(encoding="utf-8")
    cf_pure, audit = apply_counterfactual_patches(pure_text, patch_set)
    tagged_text = (dataset_dir / f"corpus_tagged_{variant}.txt").read_text(encoding="utf-8")
    cf_tagged, tagged_audit = apply_counterfactual_patches(tagged_text, patch_set)
    audit["tagged"] = tagged_audit
    audit["passed"] = audit["passed"] and tagged_audit["passed"]
    audit["errors"].extend(f"[tagged] {message}" for message in tagged_audit["errors"])
    if audit["passed"]:
        (dataset_dir / f"corpus_pure_{variant}_cf.txt").write_text(cf_pure, encoding="utf-8")
        (dataset_dir / f"corpus_tagged_{variant}_cf.txt").write_text(cf_tagged, encoding="utf-8")

    (dataset_dir / f"cf_audit_{variant}.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return audit
