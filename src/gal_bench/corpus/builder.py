"""Dual-mode (Pure-Text & Tagged-Script) corpus builder with [W:R:S:L] anchors & token stats."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import tiktoken

from gal_bench.corpus.r18_filter import build_sfw_scenes
from gal_bench.extractors.base import SceneBlock


def depth_bucket_for(depth_pct: float) -> str:
    if depth_pct < 20.0:
        return "0-20%"
    if depth_pct < 40.0:
        return "20-40%"
    if depth_pct < 60.0:
        return "40-60%"
    if depth_pct < 80.0:
        return "60-80%"
    return "80-100%"


def format_anchor(work_code: str, route_code: str, scene_id: str, line_no: int) -> str:
    return f"[{work_code}:{route_code}:{scene_id}:L{line_no:03d}]"


def _render_corpus_and_index(
    scenes: list[SceneBlock],
    mode: str,  # "pure" or "tagged"
) -> tuple[str, list[dict[str, Any]]]:
    """Assemble scenes into a single anchored UTF-8 document plus exact char-offset index."""
    parts: list[str] = []
    entries: list[dict[str, Any]] = []
    cur_pos = 0

    for sc in scenes:
        header = (
            f"\n{'=' * 72}\n"
            f"[WORK:{sc.work_code}] [ROUTE:{sc.route_code}] [SCENE:{sc.scene_id}] {sc.title}\n"
            f"{'=' * 72}\n"
        )
        parts.append(header)
        cur_pos += len(header)

        if sc.is_r18 and not sc.lines:
            note = f"[REDACTED_H_SCENE:{sc.work_code}:{sc.route_code}:{sc.scene_id}]\n"
            parts.append(note)
            cur_pos += len(note)
            continue

        prev_line_no = 0
        for ln in sc.lines:
            if prev_line_no and ln.line_no > prev_line_no + 1:
                gap_note = f"[REDACTED_H_SEGMENT:{sc.work_code}:{sc.route_code}:{sc.scene_id}:L{prev_line_no + 1:03d}-L{ln.line_no - 1:03d}]\n"
                parts.append(gap_note)
                cur_pos += len(gap_note)
            prev_line_no = ln.line_no

            anchor = format_anchor(sc.work_code, sc.route_code, sc.scene_id, ln.line_no)
            body_text = ln.text_pure if mode == "pure" else ln.text_tagged
            if ln.speaker and ln.speaker != "CHOICE":
                line_str = f"{anchor} {ln.speaker}：{body_text}\n"
            else:
                line_str = f"{anchor} {body_text}\n"

            char_start = cur_pos
            char_end = cur_pos + len(line_str)
            parts.append(line_str)
            cur_pos = char_end

            entries.append(
                {
                    "anchor": anchor,
                    "work_code": sc.work_code,
                    "route_code": sc.route_code,
                    "scene_id": sc.scene_id,
                    "line_no": ln.line_no,
                    "speaker": ln.speaker,
                    "text": ln.text_pure,
                    "text_tagged": ln.text_tagged,
                    "source_file": sc.source_file,
                    "char_start": char_start,
                    "char_end": char_end,
                }
            )

    full_text = "".join(parts).lstrip("\n")
    # Adjust offsets by stripped leading newline if any
    shift = cur_pos - len(full_text)
    total_chars = max(len(full_text), 1)
    for e in entries:
        e["char_start"] = max(0, e["char_start"] - shift)
        e["char_end"] = max(0, e["char_end"] - shift)
        pct = round(e["char_start"] / total_chars * 100.0, 2)
        e["depth_pct"] = pct
        e["depth_bucket"] = depth_bucket_for(pct)

    return full_text, entries


def count_tokens_multi(text: str) -> dict[str, int]:
    """Count tokens using multiple mainstream BPE tokenizers via tiktoken."""
    enc_o200k = tiktoken.get_encoding("o200k_base")
    enc_cl100k = tiktoken.get_encoding("cl100k_base")
    # Chunked encode to keep peak memory small on 4M-token texts
    chunk_sz = 200_000
    n_o200k = 0
    n_cl100k = 0
    for i in range(0, len(text), chunk_sz):
        seg = text[i : i + chunk_sz]
        n_o200k += len(enc_o200k.encode(seg, disallowed_special=()))
        n_cl100k += len(enc_cl100k.encode(seg, disallowed_special=()))
    return {
        "o200k_base": n_o200k,
        "cl100k_base": n_cl100k,
        "max_measured": max(n_o200k, n_cl100k),
        "conservative_inflated_1_15x": int(max(n_o200k, n_cl100k) * 1.15),
    }


def build_suite_dataset(
    suite_id: str,
    scenes_by_work: list[tuple[str, bool, list[SceneBlock]]],
    out_dir: Path,
) -> dict[str, Any]:
    """Build dual-mode (pure & tagged) x dual-safety (full & sfw) corpora for a benchmark suite.

    Args:
        suite_id: Benchmark suite identifier (e.g., "mahoyo", "sakura_duology").
        scenes_by_work: List of (work_id, is_all_ages, scenes) in canonical narrative order.
        out_dir: Destination directory (e.g., datasets/<suite_id>).
    """
    out_dir.mkdir(parents=True, exist_ok=True)

    all_full_scenes: list[SceneBlock] = []
    all_sfw_scenes: list[SceneBlock] = []
    redaction_manifests: dict[str, Any] = {}

    for work_id, is_all_ages, scenes in scenes_by_work:
        all_full_scenes.extend(scenes)
        sfw_scenes, manifest = build_sfw_scenes(scenes, is_all_ages=is_all_ages)
        all_sfw_scenes.extend(sfw_scenes)
        redaction_manifests[work_id] = manifest

    pure_full, idx_full = _render_corpus_and_index(all_full_scenes, mode="pure")
    tagged_full, _ = _render_corpus_and_index(all_full_scenes, mode="tagged")
    pure_sfw, idx_sfw = _render_corpus_and_index(all_sfw_scenes, mode="pure")
    tagged_sfw, _ = _render_corpus_and_index(all_sfw_scenes, mode="tagged")

    (out_dir / "corpus_pure_full.txt").write_text(pure_full, encoding="utf-8")
    (out_dir / "corpus_tagged_full.txt").write_text(tagged_full, encoding="utf-8")
    (out_dir / "corpus_pure_sfw.txt").write_text(pure_sfw, encoding="utf-8")
    (out_dir / "corpus_tagged_sfw.txt").write_text(tagged_sfw, encoding="utf-8")

    with (out_dir / "index_full.jsonl").open("w", encoding="utf-8") as fp:
        for row in idx_full:
            fp.write(json.dumps(row, ensure_ascii=False) + "\n")

    with (out_dir / "index_sfw.jsonl").open("w", encoding="utf-8") as fp:
        for row in idx_sfw:
            fp.write(json.dumps(row, ensure_ascii=False) + "\n")

    (out_dir / "sfw_redactions.json").write_text(
        json.dumps(redaction_manifests, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    bucket_counts: dict[str, int] = {
        "0-20%": 0,
        "20-40%": 0,
        "40-60%": 0,
        "60-80%": 0,
        "80-100%": 0,
    }
    for row in idx_sfw:
        bucket_counts[row["depth_bucket"]] += 1

    stats = {
        "suite_id": suite_id,
        "works": [w for w, _, _ in scenes_by_work],
        "full": {
            "scenes": len(all_full_scenes),
            "lines": len(idx_full),
            "pure_chars": len(pure_full),
            "tagged_chars": len(tagged_full),
            "pure_tokens": count_tokens_multi(pure_full),
            "tagged_tokens": count_tokens_multi(tagged_full),
        },
        "sfw": {
            "scenes": len(all_sfw_scenes),
            "lines": len(idx_sfw),
            "pure_chars": len(pure_sfw),
            "tagged_chars": len(tagged_sfw),
            "pure_tokens": count_tokens_multi(pure_sfw),
            "tagged_tokens": count_tokens_multi(tagged_sfw),
            "bucket_line_counts": bucket_counts,
        },
        "redaction_summary": {
            wid: {
                "redacted_scenes": m["redacted_scenes"],
                "segment_redacted_scenes": m.get("segment_redacted_scenes", 0),
                "redacted_lines": m["redacted_lines"],
                "redacted_pct": m["redacted_pct"],
            }
            for wid, m in redaction_manifests.items()
        },
    }
    (out_dir / "stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return stats
