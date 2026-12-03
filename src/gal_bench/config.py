"""Configuration loader for works and benchmark suites."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field

ROOT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_WORKS_CONFIG = ROOT_DIR / "configs" / "works.yaml"


class WorkConfig(BaseModel):
    work_id: str
    title_zh: str
    title_ja: str
    work_code: str
    tier: str
    regime: list[str]
    engine: str
    game_dir: Path
    is_all_ages: bool = False
    expected_tokens_range: tuple[int, int]
    options: dict[str, Any] = Field(default_factory=dict)


class SuiteConfig(BaseModel):
    suite_id: str
    title: str
    works: list[str]
    regime: str
    question_quota: dict[str, int]


class Registry(BaseModel):
    works: dict[str, WorkConfig]
    suites: dict[str, SuiteConfig]


def load_registry(config_path: Path | None = None) -> Registry:
    path = config_path or DEFAULT_WORKS_CONFIG
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    works = {
        wid: WorkConfig(work_id=wid, **wcfg)
        for wid, wcfg in raw["works"].items()
    }
    suites = {
        sid: SuiteConfig(suite_id=sid, **scfg)
        for sid, scfg in raw["suites"].items()
    }
    return Registry(works=works, suites=suites)
