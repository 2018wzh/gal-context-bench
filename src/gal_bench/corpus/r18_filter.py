"""Auditable R18 / H-scene detection and SFW corpus filtering.

Preserves identical [W:R:S:L] line numbers for all non-redacted lines so every
benchmark question anchor resolves identically across both `full` and `sfw` builds.
"""

from __future__ import annotations

import copy
import re
from dataclasses import dataclass
from typing import Any

from gal_bench.extractors.base import SceneBlock, ScriptLine

# Explicit Japanese R18 vocabulary strictly associated with sexual scenes
# (deliberately excludes mild romance words like キス/抱く/愛する to avoid false positives).
_EXPLICIT_R18_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"ペニス|ちんぽ|ちんちん|チンポ|チンチン|肉棒|陰茎|男根|亀頭"),
    re.compile(r"ヴァギナ|まんこ|マンコ|膣内|膣口|秘裂|秘処|陰唇|クリトリス|陰核"),
    re.compile(r"射精|中出し|精液|白濁液|愛液|潮吹き|絶頂|イッちゃう|イクッ|イっちゃう"),
    re.compile(r"フェラ|パイズリ|手コキ|クンニ|アナル|挿入|ピストン|抽挿|結合部"),
    re.compile(r"乳首.{0,6}(舐|吸|弄|摘|勃)|乳房.{0,6}(揉|弄|吸)"),
    re.compile(r"あっ[、…]*あんっ|んっ[、…]*あっ[、…]*んっ|はぁっ[、…]*んっ"),
]

_FILENAME_H_RE = re.compile(r"(?:^|[_\-])(?:h\d*|ero|r18|sex|ecchi)(?:$|[_\-.])", re.I)


def _is_explicit_line(text: str) -> bool:
    for pat in _EXPLICIT_R18_PATTERNS:
        if pat.search(text):
            return True
    return False


@dataclass
class RedactionRecord:
    scene_id: str
    route_code: str
    source_file: str
    mode: str  # "full_scene" or "segment"
    redacted_lines: int
    total_lines: int
    explicit_hits: int
    line_ranges: list[tuple[int, int]]


def build_sfw_scenes(
    scenes: list[SceneBlock],
    is_all_ages: bool = False,
    window_pad: int = 12,
    cluster_gap: int = 25,
    min_cluster_hits: int = 3,
) -> tuple[list[SceneBlock], dict[str, Any]]:
    """Create a deep-copied SFW list of SceneBlocks plus an audit manifest.

    Non-redacted lines retain their exact original `line_no` so anchors never shift.
    """
    if is_all_ages:
        return copy.deepcopy(scenes), {
            "is_all_ages": True,
            "total_scenes": len(scenes),
            "total_lines": sum(len(s.lines) for s in scenes),
            "redacted_scenes": 0,
            "redacted_lines": 0,
            "redacted_pct": 0.0,
            "records": [],
        }

    sfw_scenes: list[SceneBlock] = []
    records: list[RedactionRecord] = []
    total_lines = 0
    total_redacted = 0

    for sc in scenes:
        sc_copy = copy.deepcopy(sc)
        n = len(sc_copy.lines)
        total_lines += n
        if n == 0:
            sfw_scenes.append(sc_copy)
            continue

        hit_indices = [i for i, ln in enumerate(sc_copy.lines) if _is_explicit_line(ln.text_pure)]
        fn_flag = bool(_FILENAME_H_RE.search(sc_copy.source_file))

        # No explicit cluster -> keep scene untouched
        if len(hit_indices) < min_cluster_hits and not (fn_flag and len(hit_indices) >= 1):
            sfw_scenes.append(sc_copy)
            continue

        # Merge nearby hit indices into contiguous H-segments with padding
        ranges: list[tuple[int, int]] = []
        for idx in hit_indices:
            start = max(0, idx - window_pad)
            end = min(n - 1, idx + window_pad)
            if ranges and start <= ranges[-1][1] + cluster_gap:
                ranges[-1] = (ranges[-1][0], max(ranges[-1][1], end))
            else:
                ranges.append((start, end))

        # Only keep clusters that actually contain >= min_cluster_hits (or filename flagged)
        valid_ranges: list[tuple[int, int]] = []
        for lo, hi in ranges:
            hits_in = sum(1 for h in hit_indices if lo <= h <= hi)
            if hits_in >= min_cluster_hits or (fn_flag and hits_in >= 1):
                valid_ranges.append((lo, hi))

        if not valid_ranges:
            sfw_scenes.append(sc_copy)
            continue

        redacted_idx_set: set[int] = set()
        for lo, hi in valid_ranges:
            redacted_idx_set.update(range(lo, hi + 1))

        # If >70% of the scene is explicit H-content, redact the whole scene cleanly
        if len(redacted_idx_set) / n >= 0.70 or fn_flag:
            sc_copy.is_r18 = True
            sc_copy.r18_reason = f"explicit_hits={len(hit_indices)}/{n}"
            line_ranges = [(sc_copy.lines[0].line_no, sc_copy.lines[-1].line_no)]
            sc_copy.lines = []
            total_redacted += n
            records.append(
                RedactionRecord(
                    scene_id=sc_copy.scene_id,
                    route_code=sc_copy.route_code,
                    source_file=sc_copy.source_file,
                    mode="full_scene",
                    redacted_lines=n,
                    total_lines=n,
                    explicit_hits=len(hit_indices),
                    line_ranges=line_ranges,
                )
            )
            sfw_scenes.append(sc_copy)
        else:
            # Segment-level redaction: preserve surrounding plot lines with original line_no
            new_lines: list[ScriptLine] = []
            line_ranges_out: list[tuple[int, int]] = []
            for lo, hi in valid_ranges:
                line_ranges_out.append((sc_copy.lines[lo].line_no, sc_copy.lines[hi].line_no))
            for i, ln in enumerate(sc_copy.lines):
                if i not in redacted_idx_set:
                    new_lines.append(ln)
            sc_copy.lines = new_lines
            sc_copy.metadata["redacted_line_ranges"] = line_ranges_out
            total_redacted += len(redacted_idx_set)
            records.append(
                RedactionRecord(
                    scene_id=sc_copy.scene_id,
                    route_code=sc_copy.route_code,
                    source_file=sc_copy.source_file,
                    mode="segment",
                    redacted_lines=len(redacted_idx_set),
                    total_lines=n,
                    explicit_hits=len(hit_indices),
                    line_ranges=line_ranges_out,
                )
            )
            sfw_scenes.append(sc_copy)

    manifest = {
        "is_all_ages": False,
        "total_scenes": len(scenes),
        "total_lines": total_lines,
        "redacted_scenes": sum(1 for r in records if r.mode == "full_scene"),
        "segment_redacted_scenes": sum(1 for r in records if r.mode == "segment"),
        "redacted_lines": total_redacted,
        "redacted_pct": round((total_redacted / total_lines * 100.0) if total_lines else 0.0, 2),
        "records": [
            {
                "scene_id": r.scene_id,
                "route_code": r.route_code,
                "source_file": r.source_file,
                "mode": r.mode,
                "redacted_lines": r.redacted_lines,
                "total_lines": r.total_lines,
                "explicit_hits": r.explicit_hits,
                "line_ranges": r.line_ranges,
            }
            for r in records
        ],
    }
    return sfw_scenes, manifest
