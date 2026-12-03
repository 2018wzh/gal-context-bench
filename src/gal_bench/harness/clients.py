"""Tool-Free Isolation API clients with strict temperature=0, top_p=1, KV Cache hints, and TTFT telemetry."""

from __future__ import annotations

import json
import os
import re
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass
class PricingConfig:
    """USD per 1M tokens pricing (defaults to SubQ Savant spec from benchmark doc)."""

    input_per_1m: float = 0.10
    cached_input_per_1m: float = 0.01
    output_per_1m: float = 0.50

    def compute_cost(self, prompt_tokens: int, cached_tokens: int, completion_tokens: int) -> float:
        uncached = max(0, prompt_tokens - cached_tokens)
        return (
            uncached / 1_000_000 * self.input_per_1m
            + cached_tokens / 1_000_000 * self.cached_input_per_1m
            + completion_tokens / 1_000_000 * self.output_per_1m
        )


@dataclass
class ModelResponse:
    text: str
    prompt_tokens: int = 0
    cached_tokens: int = 0
    completion_tokens: int = 0
    ttft_ms: float = 0.0
    total_latency_ms: float = 0.0
    usd_cost: float = 0.0
    model: str = ""
    raw_meta: dict[str, Any] = field(default_factory=dict)


class BaseEvalClient(ABC):
    """Abstract tool-free single-turn client enforcing deterministic generation."""

    def __init__(self, model: str, pricing: PricingConfig | None = None) -> None:
        self.model = model
        self.pricing = pricing or PricingConfig()

    @abstractmethod
    def generate(
        self,
        system_prompt: str,
        static_prefix: str,
        question_prompt: str,
        max_output_tokens: int = 4096,
    ) -> ModelResponse:
        """Issue ONE stateless single-turn tool-free request with temperature=0, top_p=1."""
        raise NotImplementedError


class OpenAICompatClient(BaseEvalClient):
    """OpenAI / OpenAI-compatible API adapter with strict tool-free isolation and streaming TTFT."""

    def __init__(
        self,
        model: str,
        api_key: str | None = None,
        base_url: str | None = None,
        pricing: PricingConfig | None = None,
    ) -> None:
        super().__init__(model=model, pricing=pricing)
        from openai import OpenAI

        self._client = OpenAI(
            api_key=api_key or os.environ.get("OPENAI_API_KEY", ""),
            base_url=base_url or os.environ.get("OPENAI_BASE_URL"),
        )

    def generate(
        self,
        system_prompt: str,
        static_prefix: str,
        question_prompt: str,
        max_output_tokens: int = 4096,
    ) -> ModelResponse:
        user_content = (
            f"{static_prefix}\n\n--- QUESTION ---\n\n{question_prompt}"
            if static_prefix
            else question_prompt
        )
        t0 = time.perf_counter()
        ttft_ms = 0.0
        chunks: list[str] = []
        prompt_tokens = 0
        cached_tokens = 0
        completion_tokens = 0

        # Strict Tool-Free: NO tools, NO tool_choice, NO web search, temperature=0, top_p=1
        stream = self._client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
            temperature=0.0,
            top_p=1.0,
            max_tokens=max_output_tokens,
            stream=True,
            stream_options={"include_usage": True},
        )
        for event in stream:
            if event.choices and event.choices[0].delta and event.choices[0].delta.content:
                if ttft_ms == 0.0:
                    ttft_ms = (time.perf_counter() - t0) * 1000.0
                chunks.append(event.choices[0].delta.content)
            if getattr(event, "usage", None) is not None:
                usage = event.usage
                prompt_tokens = getattr(usage, "prompt_tokens", 0) or 0
                completion_tokens = getattr(usage, "completion_tokens", 0) or 0
                details = getattr(usage, "prompt_tokens_details", None)
                if details is not None:
                    cached_tokens = getattr(details, "cached_tokens", 0) or 0

        total_ms = (time.perf_counter() - t0) * 1000.0
        if ttft_ms == 0.0:
            ttft_ms = total_ms
        cost = self.pricing.compute_cost(prompt_tokens, cached_tokens, completion_tokens)
        return ModelResponse(
            text="".join(chunks),
            prompt_tokens=prompt_tokens,
            cached_tokens=cached_tokens,
            completion_tokens=completion_tokens,
            ttft_ms=round(ttft_ms, 2),
            total_latency_ms=round(total_ms, 2),
            usd_cost=round(cost, 6),
            model=self.model,
        )


class AnthropicEvalClient(BaseEvalClient):
    """Anthropic Messages API adapter with explicit ephemeral prompt caching on the static script prefix."""

    def __init__(
        self,
        model: str,
        api_key: str | None = None,
        pricing: PricingConfig | None = None,
    ) -> None:
        super().__init__(model=model, pricing=pricing)
        from anthropic import Anthropic

        self._client = Anthropic(api_key=api_key or os.environ.get("ANTHROPIC_API_KEY", ""))

    def generate(
        self,
        system_prompt: str,
        static_prefix: str,
        question_prompt: str,
        max_output_tokens: int = 4096,
    ) -> ModelResponse:
        user_blocks: list[dict[str, Any]] = []
        if static_prefix:
            user_blocks.append(
                {
                    "type": "text",
                    "text": static_prefix,
                    "cache_control": {"type": "ephemeral"},
                }
            )
            user_blocks.append(
                {
                    "type": "text",
                    "text": f"\n\n--- QUESTION ---\n\n{question_prompt}",
                }
            )
        else:
            user_blocks.append({"type": "text", "text": question_prompt})

        t0 = time.perf_counter()
        ttft_ms = 0.0
        chunks: list[str] = []

        with self._client.messages.stream(
            model=self.model,
            system=system_prompt,
            messages=[{"role": "user", "content": user_blocks}],
            temperature=0.0,
            top_p=1.0,
            max_tokens=max_output_tokens,
        ) as stream:
            for text in stream.text_stream:
                if ttft_ms == 0.0:
                    ttft_ms = (time.perf_counter() - t0) * 1000.0
                chunks.append(text)
            final = stream.get_final_message()

        total_ms = (time.perf_counter() - t0) * 1000.0
        if ttft_ms == 0.0:
            ttft_ms = total_ms
        usage = final.usage
        cache_read = getattr(usage, "cache_read_input_tokens", 0) or 0
        cache_create = getattr(usage, "cache_creation_input_tokens", 0) or 0
        input_tok = (getattr(usage, "input_tokens", 0) or 0) + cache_read + cache_create
        output_tok = getattr(usage, "output_tokens", 0) or 0
        cost = self.pricing.compute_cost(input_tok, cache_read, output_tok)
        return ModelResponse(
            text="".join(chunks),
            prompt_tokens=input_tok,
            cached_tokens=cache_read,
            completion_tokens=output_tok,
            ttft_ms=round(ttft_ms, 2),
            total_latency_ms=round(total_ms, 2),
            usd_cost=round(cost, 6),
            model=self.model,
        )


class GeminiEvalClient(BaseEvalClient):
    """Google GenAI (Gemini) tool-free adapter with temperature=0, top_p=1, and streaming TTFT."""

    def __init__(
        self,
        model: str,
        api_key: str | None = None,
        pricing: PricingConfig | None = None,
    ) -> None:
        super().__init__(model=model, pricing=pricing)
        from google import genai

        self._client = genai.Client(api_key=api_key or os.environ.get("GEMINI_API_KEY", ""))

    def generate(
        self,
        system_prompt: str,
        static_prefix: str,
        question_prompt: str,
        max_output_tokens: int = 4096,
    ) -> ModelResponse:
        from google.genai import types

        user_content = (
            f"{static_prefix}\n\n--- QUESTION ---\n\n{question_prompt}"
            if static_prefix
            else question_prompt
        )
        cfg = types.GenerateContentConfig(
            system_instruction=system_prompt,
            temperature=0.0,
            top_p=1.0,
            max_output_tokens=max_output_tokens,
        )
        t0 = time.perf_counter()
        ttft_ms = 0.0
        chunks: list[str] = []
        prompt_tokens = 0
        cached_tokens = 0
        completion_tokens = 0

        for resp in self._client.models.generate_content_stream(
            model=self.model,
            contents=user_content,
            config=cfg,
        ):
            if resp.text:
                if ttft_ms == 0.0:
                    ttft_ms = (time.perf_counter() - t0) * 1000.0
                chunks.append(resp.text)
            um = getattr(resp, "usage_metadata", None)
            if um is not None:
                prompt_tokens = getattr(um, "prompt_token_count", 0) or 0
                cached_tokens = getattr(um, "cached_content_token_count", 0) or 0
                completion_tokens = getattr(um, "candidates_token_count", 0) or 0

        total_ms = (time.perf_counter() - t0) * 1000.0
        if ttft_ms == 0.0:
            ttft_ms = total_ms
        cost = self.pricing.compute_cost(prompt_tokens, cached_tokens, completion_tokens)
        return ModelResponse(
            text="".join(chunks),
            prompt_tokens=prompt_tokens,
            cached_tokens=cached_tokens,
            completion_tokens=completion_tokens,
            ttft_ms=round(ttft_ms, 2),
            total_latency_ms=round(total_ms, 2),
            usd_cost=round(cost, 6),
            model=self.model,
        )


class MockEvalClient(BaseEvalClient):
    """Deterministic local mock client for dry-run verification of harness, caching, and scoring."""

    def __init__(
        self,
        model: str = "mock-4m-savant",
        oracle_answers: dict[str, dict[str, Any]] | None = None,
        pricing: PricingConfig | None = None,
    ) -> None:
        super().__init__(model=model, pricing=pricing)
        self.oracle_answers = oracle_answers or {}
        self._seen_prefixes: set[int] = set()
        self.call_order: list[str] = []

    def generate(
        self,
        system_prompt: str,
        static_prefix: str,
        question_prompt: str,
        max_output_tokens: int = 4096,
    ) -> ModelResponse:
        qid_m = re.search(r"\[QID:([A-Z0-9_]+)\]", question_prompt)
        qid = qid_m.group(1) if qid_m else "UNKNOWN"
        self.call_order.append(qid)

        prefix_hash = hash(static_prefix) if static_prefix else 0
        prompt_tokens = max(50, int((len(system_prompt) + len(static_prefix) + len(question_prompt)) * 0.65))
        if static_prefix and prefix_hash in self._seen_prefixes:
            cached_tokens = int(len(static_prefix) * 0.64)
            ttft_ms = 420.0
        else:
            if static_prefix:
                self._seen_prefixes.add(prefix_hash)
            cached_tokens = 0
            ttft_ms = 2850.0 if static_prefix else 180.0

        if qid in self.oracle_answers:
            payload = self.oracle_answers[qid]
        else:
            payload = {"answer": "UNKNOWN", "anchors": []}

        text = json.dumps(payload, ensure_ascii=False)
        comp_tokens = max(16, len(text) // 2)
        cost = self.pricing.compute_cost(prompt_tokens, cached_tokens, comp_tokens)
        return ModelResponse(
            text=text,
            prompt_tokens=prompt_tokens,
            cached_tokens=cached_tokens,
            completion_tokens=comp_tokens,
            ttft_ms=ttft_ms,
            total_latency_ms=ttft_ms + 120.0,
            usd_cost=round(cost, 6),
            model=self.model,
        )
