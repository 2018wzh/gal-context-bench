"""Integration tests verifying all 4 pure-Python extractors against real read-only game archives."""

from __future__ import annotations

import re

import pytest

from gal_bench.config import load_registry
from gal_bench.extractors import (
    ArtemisPfsExtractor,
    BgiArcExtractor,
    HunexHfaExtractor,
    LeafKcapExtractor,
)

JP_CHAR_RE = re.compile(r"[\u3040-\u309f\u30a0-\u30ff\u4e00-\u9fff]")


def _jp_ratio(text: str) -> float:
    if not text:
        return 0.0
    return len(JP_CHAR_RE.findall(text)) / len(text)


@pytest.fixture(scope="module")
def registry():
    return load_registry()


def test_hunex_mahoyo_extractor(registry) -> None:
    wcfg = registry.works["mahoyo"]
    if not wcfg.game_dir.exists():
        pytest.skip("Mahoyo Steam archive directory not present")
    scenes = HunexHfaExtractor().extract(wcfg.game_dir, wcfg.work_code, wcfg.options)
    assert len(scenes) >= 40, f"Expected >=40 scenes, got {len(scenes)}"
    total_lines = sum(len(sc.lines) for sc in scenes)
    assert total_lines > 20_000
    sample = "".join(ln.text_pure for sc in scenes[:5] for ln in sc.lines[:50])
    assert _jp_ratio(sample) > 0.65
    assert "\ufffd" not in sample
    # Confirm hex chapter sorting places CH10+ after CH09
    route_codes = [sc.route_code for sc in scenes]
    assert "CH01" in route_codes and "CH13" in route_codes
    assert route_codes.index("CH01") < route_codes.index("CH13")


def test_bgi_subahibi_extractor(registry) -> None:
    wcfg = registry.works["subahibi"]
    if not wcfg.game_dir.exists():
        pytest.skip("Subahibi archive directory not present")
    scenes = BgiArcExtractor().extract(wcfg.game_dir, wcfg.work_code, wcfg.options)
    assert len(scenes) >= 90
    total_lines = sum(len(sc.lines) for sc in scenes)
    assert total_lines > 55_000
    sample = "".join(ln.text_pure for sc in scenes[:5] for ln in sc.lines[:50])
    assert _jp_ratio(sample) > 0.60
    assert "\ufffd" not in sample
    # Verify tagged mode preserves BGI ruby / control tags and all core chapters are extracted
    has_tagged_diff = any(ln.text_tagged != ln.text_pure for sc in scenes for ln in sc.lines)
    assert has_tagged_diff
    routes = {sc.route_code for sc in scenes}
    assert "CH1_DTRH1" in routes and "CH4_INSECT" in routes and "CH7_JABBER2" in routes


def test_leaf_wa2_extractor(registry) -> None:
    wcfg = registry.works["wa2"]
    if not wcfg.game_dir.exists():
        pytest.skip("WHITE ALBUM2 archive directory not present")
    scenes = LeafKcapExtractor().extract(wcfg.game_dir, wcfg.work_code, wcfg.options)
    assert len(scenes) >= 150
    total_lines = sum(len(sc.lines) for sc in scenes)
    assert total_lines > 65_000
    routes = {sc.route_code for sc in scenes}
    assert "IC" in routes and "CODA_KAZUSA" in routes and "CODA_SETSUNA" in routes
    sample = "".join(ln.text_pure for sc in scenes[:5] for ln in sc.lines[:50])
    assert _jp_ratio(sample) > 0.65
    assert "\ufffd" not in sample


@pytest.mark.parametrize("work_id,min_lines", [("sakura_no_uta", 48_000), ("sakura_no_toki", 45_000)])
def test_artemis_sakura_extractors(registry, work_id: str, min_lines: int) -> None:
    wcfg = registry.works[work_id]
    if not wcfg.game_dir.exists():
        pytest.skip(f"{work_id} archive directory not present")
    scenes = ArtemisPfsExtractor().extract(wcfg.game_dir, wcfg.work_code, wcfg.options)
    assert len(scenes) >= 80
    total_lines = sum(len(sc.lines) for sc in scenes)
    assert total_lines > min_lines
    sample = "".join(ln.text_pure for sc in scenes[:5] for ln in sc.lines[:50])
    assert _jp_ratio(sample) > 0.65
    assert "\ufffd" not in sample
