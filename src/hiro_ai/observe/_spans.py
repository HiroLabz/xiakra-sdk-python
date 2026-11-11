"""The span plumbing the public calls share: which tracer, which run, how fields are set.

Attribute names are the ones the API reads (``S/domain/otlp.py``). A step's kind travels
as ``openinference.span.kind``, because the server maps that family onto its step kinds.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Final

from hiro_ai.observe._config import (
    ATTR_COST_USD,
    ATTR_INPUT,
    ATTR_METADATA,
    ATTR_OUTPUT,
    ATTR_SESSION_ID,
    ATTR_SPAN_KIND,
    ATTR_TAGS,
    ATTR_USER_ID,
    HIRO_TRACE_ATTR,
    SCOPE_NAME,
)
from hiro_ai.observe._cost import valid_cost
from hiro_ai.observe._state import is_enabled, runtime

LOGGER = logging.getLogger(SCOPE_NAME)

KIND_WORKFLOW: Final[str] = "CHAIN"
KINDS: Final[dict[str, str]] = {
    "model": "LLM",
    "llm": "LLM",
    "embedding": "EMBEDDING",
    "tool": "TOOL",
    "subagent": "AGENT",
    "agent": "AGENT",
    "workflow": KIND_WORKFLOW,
    "chain": KIND_WORKFLOW,
    "retrieval": "RETRIEVER",
    "retriever": "RETRIEVER",
    "reranker": "RERANKER",
    "guardrail": "GUARDRAIL",
}
UNKNOWN_KIND_WARNING: Final[str] = "hiro_ai.observe ignored the unknown step kind %r."
UNSERIALIZABLE: Final[str] = "<unserializable>"

RUN_SPAN: ContextVar[Any] = ContextVar("hiro_observe_run_span", default=None)


def tracer() -> Any | None:
    """The tracer to open spans with, or ``None`` while tracing is off."""
    if runtime.provider is None or not is_enabled():
        return None
    return runtime.provider.get_tracer(SCOPE_NAME)


def current_run() -> Any | None:
    """The span standing for this run, unless it has already ended."""
    span = RUN_SPAN.get()
    return span if span is not None and span.is_recording() else None


def text_of(value: Any) -> str:
    """``value`` as the text a span attribute can hold."""
    if isinstance(value, str):
        return value
    try:
        return json.dumps(value, default=str, ensure_ascii=False)
    except (TypeError, ValueError, RecursionError):
        return UNSERIALIZABLE


def _existing_metadata(span: Any) -> dict[str, Any]:
    raw = (getattr(span, "attributes", None) or {}).get(ATTR_METADATA)
    if not isinstance(raw, str):
        return {}
    try:
        decoded = json.loads(raw)
    except ValueError:
        return {}
    return decoded if isinstance(decoded, dict) else {}


def _merged_tags(span: Any, tags: Sequence[str]) -> list[str]:
    existing = (getattr(span, "attributes", None) or {}).get(ATTR_TAGS) or ()
    return list(dict.fromkeys([*existing, *tags]))


def apply(
    span: Any,
    *,
    kind: str | None = None,
    input: Any = None,
    output: Any = None,
    metadata: Mapping[str, Any] | None = None,
    tags: Sequence[str] | None = None,
    cost_usd: float | None = None,
    name: str | None = None,
    session_id: str | None = None,
    user_id: str | None = None,
) -> None:
    """Set these fields on ``span``, keeping tags and metadata it already has."""
    if span is None or not span.is_recording():
        return
    if name:
        span.update_name(name)
    if kind is not None:
        declared = KINDS.get(kind.lower())
        if declared is None:
            LOGGER.warning(UNKNOWN_KIND_WARNING, kind)
        else:
            span.set_attribute(ATTR_SPAN_KIND, declared)
    if input is not None:
        span.set_attribute(ATTR_INPUT, text_of(input))
    if output is not None:
        span.set_attribute(ATTR_OUTPUT, text_of(output))
    if metadata:
        merged = {**_existing_metadata(span), **metadata}
        span.set_attribute(ATTR_METADATA, text_of(merged))
    if tags:
        span.set_attribute(ATTR_TAGS, _merged_tags(span, tags))
    cost = valid_cost(cost_usd)
    if cost is not None:
        span.set_attribute(ATTR_COST_USD, cost)
    if session_id:
        span.set_attribute(ATTR_SESSION_ID, session_id)
    if user_id:
        span.set_attribute(ATTR_USER_ID, user_id)


def begin(
    name: str,
    *,
    kind: str | None,
    input: Any = None,
    output: Any = None,
    metadata: Mapping[str, Any] | None = None,
    tags: Sequence[str] | None = None,
    cost_usd: float | None = None,
) -> tuple[Any, bool] | None:
    source = tracer()
    if source is None:
        return None
    is_run = current_run() is None
    span = source.start_span(name)
    if is_run and kind is None:
        span.set_attribute(HIRO_TRACE_ATTR, True)
    apply(
        span,
        kind=kind or (None if is_run else "workflow"),
        input=input,
        output=output,
        metadata=metadata,
        tags=tags,
        cost_usd=cost_usd,
    )
    return span, is_run


@contextmanager
def activated(span: Any, is_run: bool) -> Iterator[None]:
    from opentelemetry import trace as otel_trace

    token = RUN_SPAN.set(span) if is_run else None
    try:
        with otel_trace.use_span(span, end_on_exit=False):
            yield
    finally:
        if token is not None:
            RUN_SPAN.reset(token)
