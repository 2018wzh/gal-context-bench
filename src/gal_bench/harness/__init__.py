"""Execution harness package."""

from gal_bench.harness.clients import (
    AnthropicEvalClient,
    BaseEvalClient,
    GeminiEvalClient,
    MockEvalClient,
    ModelResponse,
    OpenAICompatClient,
    PricingConfig,
)
from gal_bench.harness.regimes import (
    HybridSceneRetriever,
    build_summary_context,
    build_tail_context,
    prepare_regime_context,
)
from gal_bench.harness.runner import SYSTEM_PROMPT, build_question_prompt, run_evaluation_arm, run_suite_3arm

__all__ = [
    "PricingConfig",
    "ModelResponse",
    "BaseEvalClient",
    "OpenAICompatClient",
    "AnthropicEvalClient",
    "GeminiEvalClient",
    "MockEvalClient",
    "HybridSceneRetriever",
    "build_tail_context",
    "build_summary_context",
    "prepare_regime_context",
    "SYSTEM_PROMPT",
    "build_question_prompt",
    "run_evaluation_arm",
    "run_suite_3arm",
]
