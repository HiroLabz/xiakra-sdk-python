"""Optional instrumentors for the agent frameworks an app may already use.

Each runs only when its instrumentor is installed, through the matching extra
(``pip install "hiro-ai[anthropic]"``). A package that is absent is skipped quietly; one
that fails to start logs a warning and never stops the others or the app.

LangGraph needs no entry of its own: it runs on LangChain's callbacks, which the LangChain
instrumentor hooks. Pydantic AI emits ``gen_ai.*`` spans natively, so it is switched on
through its own instrumentation setting instead of an OpenInference package.
"""

from __future__ import annotations

import importlib
import logging
from dataclasses import dataclass
from typing import Any, Final

from hiro_ai.observe._config import SCOPE_NAME

LOGGER = logging.getLogger(SCOPE_NAME)
START_FAILED_WARNING: Final[str] = "hiro_ai.observe could not instrument %s (%s)."


@dataclass(frozen=True)
class Integration:
    name: str
    module: str
    attribute: str


INTEGRATIONS: Final[tuple[Integration, ...]] = (
    Integration("anthropic", "openinference.instrumentation.anthropic", "AnthropicInstrumentor"),
    Integration("langchain", "openinference.instrumentation.langchain", "LangChainInstrumentor"),
    Integration(
        "openai-agents",
        "openinference.instrumentation.openai_agents",
        "OpenAIAgentsInstrumentor",
    ),
    Integration("litellm", "openinference.instrumentation.litellm", "LiteLLMInstrumentor"),
    Integration(
        "llama-index", "openinference.instrumentation.llama_index", "LlamaIndexInstrumentor"
    ),
    Integration("crewai", "openinference.instrumentation.crewai", "CrewAIInstrumentor"),
)


def trace_config(capture_content: bool) -> Any:
    """The OpenInference setting that keeps content inside the process when capture is off."""
    from openinference.instrumentation import TraceConfig

    if capture_content:
        return TraceConfig()
    return TraceConfig(
        hide_inputs=True,
        hide_outputs=True,
        hide_input_messages=True,
        hide_output_messages=True,
        hide_input_images=True,
        hide_input_text=True,
        hide_output_text=True,
        hide_prompts=True,
        hide_choices=True,
        hide_embeddings_text=True,
    )


def _instrumentor(integration: Integration) -> Any | None:
    try:
        module = importlib.import_module(integration.module)
    except ImportError:
        return None
    return getattr(module, integration.attribute)()


def _instrument_pydantic_ai(provider: Any, capture_content: bool) -> str | None:
    try:
        from pydantic_ai import Agent
        from pydantic_ai.models.instrumented import InstrumentationSettings
    except ImportError:
        return None
    Agent.instrument_all(
        InstrumentationSettings(tracer_provider=provider, include_content=capture_content)
    )
    return "pydantic-ai"


def instrument_frameworks(provider: Any, capture_content: bool) -> list[str]:
    """Instrument every installed framework and return the names that are now on."""
    active: list[str] = []
    for integration in INTEGRATIONS:
        try:
            instrumentor = _instrumentor(integration)
            if instrumentor is None:
                continue
            if not instrumentor.is_instrumented_by_opentelemetry:
                instrumentor.instrument(
                    tracer_provider=provider, config=trace_config(capture_content)
                )
            active.append(integration.name)
        except Exception as error:
            LOGGER.warning(START_FAILED_WARNING, integration.name, type(error).__name__)
    try:
        native = _instrument_pydantic_ai(provider, capture_content)
        if native is not None:
            active.append(native)
    except Exception as error:
        LOGGER.warning(START_FAILED_WARNING, "pydantic-ai", type(error).__name__)
    return active


def uninstrument_frameworks() -> None:
    for integration in INTEGRATIONS:
        try:
            instrumentor = _instrumentor(integration)
            if instrumentor is not None and instrumentor.is_instrumented_by_opentelemetry:
                instrumentor.uninstrument()
        except Exception as error:
            LOGGER.warning(START_FAILED_WARNING, integration.name, type(error).__name__)
