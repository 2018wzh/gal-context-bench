"""High-level orchestration for extracting and building all Gal-Context-Bench corpora."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from gal_bench.config import ROOT_DIR, load_registry
from gal_bench.corpus.builder import build_suite_dataset
from gal_bench.extractors import get_extractor


def build_suites(
    suite_ids: list[str] | None = None,
    datasets_root: Path | None = None,
    config_path: Path | None = None,
) -> dict[str, dict[str, Any]]:
    """Extract and build datasets for specified suites (or all suites if None)."""
    reg = load_registry(config_path)
    out_root = datasets_root or (ROOT_DIR / "datasets")
    targets = suite_ids or list(reg.suites.keys())

    extracted_cache: dict[str, list[Any]] = {}
    results: dict[str, dict[str, Any]] = {}

    for sid in targets:
        if sid not in reg.suites:
            raise KeyError(f"Unknown suite_id: {sid}")
        scfg = reg.suites[sid]
        t0 = time.time()
        scenes_by_work = []
        for wid in scfg.works:
            wcfg = reg.works[wid]
            if wid not in extracted_cache:
                ext = get_extractor(wcfg.engine)
                extracted_cache[wid] = ext.extract(wcfg.game_dir, wcfg.work_code, wcfg.options)
            scenes_by_work.append((wid, wcfg.is_all_ages, extracted_cache[wid]))

        stats = build_suite_dataset(sid, scenes_by_work, out_root / sid)
        stats["build_seconds"] = round(time.time() - t0, 2)
        results[sid] = stats

        sfw_tok = stats["sfw"]["pure_tokens"]
        full_tok = stats["full"]["pure_tokens"]
        tag_tok = stats["sfw"]["tagged_tokens"]
        print(f"=== {sid} ({stats['build_seconds']}s) ===")
        print(
            f"  full: lines={stats['full']['lines']:,} | "
            f"o200k={full_tok['o200k_base']:,} | cl100k={full_tok['cl100k_base']:,}"
        )
        print(
            f"  sfw : lines={stats['sfw']['lines']:,} | "
            f"o200k={sfw_tok['o200k_base']:,} | cl100k={sfw_tok['cl100k_base']:,} | "
            f"tagged_o200k={tag_tok['o200k_base']:,}"
        )
        print(f"  redactions: {stats['redaction_summary']}")
        print(f"  buckets: {stats['sfw']['bucket_line_counts']}")

    return results
