"""Dual-Regime (Regime A <=850K & Regime B 1.5M-4M) context builders including 1M baselines.

Implements:
- native: Full untouched script prefix (Regime A <=850K or Regime B native 4M)
- 1m_tail: Trailing 850K-token truncation baseline
- 1m_rag: Scene-chunked hybrid BM25 + char-trigram retrieval Top-K (64K-128K tokens)
- 1m_summary: Extractive/compressed 50K prefix summary + trailing raw script
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any

import tiktoken


def _split_scenes(corpus_text: str) -> list[str]:
    """Split an anchored corpus back into scene blocks by its '=====' header separator."""
    parts = re.split(r"(?=={40,}\n\[WORK:)", corpus_text)
    return [p for p in parts if p.strip()]


def _char_ngrams(text: str, n: int = 2) -> list[str]:
    cleaned = re.sub(r"\s+", "", text)
    if len(cleaned) < n:
        return [cleaned] if cleaned else []
    return [cleaned[i : i + n] for i in range(len(cleaned) - n + 1)]


@dataclass
class SceneChunk:
    scene_idx: int
    text: str
    char_len: int
    approx_tokens: int
    tf: Counter[str]


class HybridSceneRetriever:
    """Fast local BM25-style character bigram + keyword hybrid retriever over scene chunks."""

    def __init__(self, corpus_text: str) -> None:
        raw_scenes = _split_scenes(corpus_text)
        self.chunks: list[SceneChunk] = []
        df: Counter[str] = Counter()
        for idx, sc in enumerate(raw_scenes):
            grams = _char_ngrams(sc, 2) + re.findall(r"[A-Za-z0-9_\u4e00-\u9fff\u30a0-\u30ff]{2,}", sc)
            tf = Counter(grams)
            for tok in tf:
                df[tok] += 1
            self.chunks.append(
                SceneChunk(
                    scene_idx=idx,
                    text=sc,
                    char_len=len(sc),
                    approx_tokens=max(1, int(len(sc) * 0.72)),
                    tf=tf,
                )
            )
        self.n_docs = max(len(self.chunks), 1)
        self.avgdl = sum(sum(c.tf.values()) for c in self.chunks) / self.n_docs
        self.idf = {
            tok: math.log((self.n_docs - freq + 0.5) / (freq + 0.5) + 1.0)
            for tok, freq in df.items()
        }

    def retrieve(self, query: str, budget_tokens: int = 96_000) -> str:
        q_tokens = _char_ngrams(query, 2) + re.findall(
            r"[A-Za-z0-9_\u4e00-\u9fff\u30a0-\u30ff]{2,}", query
        )
        q_set = set(q_tokens)
        k1, b = 1.5, 0.75

        scored: list[tuple[float, SceneChunk]] = []
        for ch in self.chunks:
            dl = sum(ch.tf.values()) or 1
            score = 0.0
            for tok in q_set:
                f = ch.tf.get(tok, 0)
                if f == 0:
                    continue
                idf = self.idf.get(tok, 0.0)
                score += idf * (f * (k1 + 1.0)) / (f + k1 * (1.0 - b + b * dl / self.avgdl))
            scored.append((score, ch))

        scored.sort(key=lambda x: x[0], reverse=True)
        selected: list[SceneChunk] = []
        used_tokens = 0
        for _, ch in scored:
            if used_tokens + ch.approx_tokens > budget_tokens and selected:
                continue
            selected.append(ch)
            used_tokens += ch.approx_tokens
            if used_tokens >= budget_tokens:
                break

        # Restore original narrative chronological order of retrieved chunks
        selected.sort(key=lambda c: c.scene_idx)
        return "\n".join(c.text for c in selected)


def build_tail_context(corpus_text: str, max_tokens: int = 850_000) -> str:
    """1M-Tail baseline: keep trailing `max_tokens` tokens (measured by o200k_base)."""
    enc = tiktoken.get_encoding("o200k_base")
    # Fast estimate first: if clearly under budget, return verbatim
    if len(corpus_text) * 1.1 < max_tokens:
        return corpus_text
    tokens = enc.encode(corpus_text, disallowed_special=())
    if len(tokens) <= max_tokens:
        return corpus_text
    tail_tokens = tokens[-max_tokens:]
    return enc.decode(tail_tokens)


def build_summary_context(
    corpus_text: str,
    summary_budget_tokens: int = 50_000,
    tail_budget_tokens: int = 780_000,
) -> str:
    """1M-Summary baseline: extractive 50K-token compressed prefix + trailing raw script."""
    scenes = _split_scenes(corpus_text)
    if len(scenes) <= 2:
        return build_tail_context(corpus_text, max_tokens=summary_budget_tokens + tail_budget_tokens)

    # Reserve tail scenes up to tail_budget_tokens
    tail_scenes: list[str] = []
    tail_est = 0
    split_idx = len(scenes)
    for i in range(len(scenes) - 1, -1, -1):
        est = int(len(scenes[i]) * 0.72)
        if tail_est + est > tail_budget_tokens and tail_scenes:
            break
        tail_scenes.append(scenes[i])
        tail_est += est
        split_idx = i
    tail_scenes.reverse()

    prefix_scenes = scenes[:split_idx]
    if not prefix_scenes:
        return "".join(tail_scenes)

    # Compress prefix scenes into ~summary_budget_tokens keeping scene headers + evenly sampled key lines
    char_budget = int(summary_budget_tokens / 0.72)
    per_scene_chars = max(250, char_budget // len(prefix_scenes))
    summary_parts = ["=== [COMPRESSED PRIOR SUMMARY (~50K TOKENS)] ===\n"]
    for sc in prefix_scenes:
        sc_lines = [l for l in sc.splitlines() if l.strip()]
        if not sc_lines:
            continue
        header_lines = sc_lines[:3]
        body_lines = sc_lines[3:]
        picked = list(header_lines)
        cur_len = sum(len(x) for x in picked)
        if body_lines:
            step = max(1, len(body_lines) // max(1, (per_scene_chars // 45)))
            for ln in body_lines[::step]:
                if cur_len + len(ln) > per_scene_chars:
                    break
                picked.append(ln)
                cur_len += len(ln)
        summary_parts.append("\n".join(picked) + "\n")

    return "\n".join(summary_parts) + "\n=== [RAW TRAILING SCRIPT] ===\n" + "".join(tail_scenes)


def prepare_regime_context(
    corpus_text: str,
    mode: str,
    question_text: str = "",
    retriever: HybridSceneRetriever | None = None,
    max_tokens: int = 850_000,
    rag_budget_tokens: int = 96_000,
) -> tuple[str, dict[str, Any]]:
    """Return (context_prefix, meta) according to regime mode: native | 1m_tail | 1m_rag | 1m_summary."""
    if mode == "native":
        return corpus_text, {"mode": "native"}
    if mode == "1m_tail":
        return build_tail_context(corpus_text, max_tokens=max_tokens), {
            "mode": "1m_tail",
            "max_tokens": max_tokens,
        }
    if mode == "1m_rag":
        ret = retriever or HybridSceneRetriever(corpus_text)
        return ret.retrieve(question_text, budget_tokens=rag_budget_tokens), {
            "mode": "1m_rag",
            "rag_budget_tokens": rag_budget_tokens,
        }
    if mode == "1m_summary":
        return build_summary_context(corpus_text), {"mode": "1m_summary"}
    raise ValueError(f"Unsupported regime mode: {mode!r}")
