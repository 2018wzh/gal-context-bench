"""Unified extractor abstractions for visual novel script engines."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class ScriptLine:
    """A single dialogue or narration unit extracted from a VN script."""

    line_no: int
    speaker: str | None
    text_pure: str
    text_tagged: str
    voice_id: str | None = None
    ruby_pairs: list[tuple[str, str]] = field(default_factory=list)
    raw_tags: list[str] = field(default_factory=list)
    is_choice: bool = False


@dataclass
class SceneBlock:
    """A single scene/script file extracted in original structure."""

    work_code: str
    scene_id: str
    route_code: str
    title: str
    source_file: str
    lines: list[ScriptLine] = field(default_factory=list)
    is_r18: bool = False
    r18_reason: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


class BaseExtractor(ABC):
    """Base interface implemented by all engine-specific script extractors."""

    engine_name: str = "base"

    @abstractmethod
    def extract(
        self,
        game_dir: Path,
        work_code: str,
        options: dict[str, Any] | None = None,
    ) -> list[SceneBlock]:
        """Extract ordered SceneBlocks from a read-only game directory."""
        raise NotImplementedError
