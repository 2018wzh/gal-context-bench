"""Extractor factory registry."""

from __future__ import annotations

from gal_bench.extractors.artemis_pfs import ArtemisPfsExtractor
from gal_bench.extractors.base import BaseExtractor, SceneBlock, ScriptLine
from gal_bench.extractors.bgi_arc import BgiArcExtractor
from gal_bench.extractors.hunex_hfa import HunexHfaExtractor
from gal_bench.extractors.leaf_kcap import LeafKcapExtractor

EXTRACTORS: dict[str, type[BaseExtractor]] = {
    "hunex_hfa": HunexHfaExtractor,
    "bgi_arc": BgiArcExtractor,
    "leaf_kcap": LeafKcapExtractor,
    "artemis_pfs": ArtemisPfsExtractor,
}


def get_extractor(engine: str) -> BaseExtractor:
    if engine not in EXTRACTORS:
        raise KeyError(f"Unknown engine {engine!r}. Available: {sorted(EXTRACTORS)}")
    return EXTRACTORS[engine]()


__all__ = [
    "BaseExtractor",
    "SceneBlock",
    "ScriptLine",
    "HunexHfaExtractor",
    "BgiArcExtractor",
    "LeafKcapExtractor",
    "ArtemisPfsExtractor",
    "get_extractor",
]
