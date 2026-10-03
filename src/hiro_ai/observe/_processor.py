"""Export only the spans Hiro reads: GenAI calls and observe's own turn spans (spec D12).

With content capture off, the processor also strips every attribute that can carry prompt,
message, reply, tool argument or tool result text before a span reaches the exporter. The
instrumentors are told to hide the same content; this is the second line of defence for
spans from an instrumentor Hiro did not configure. It also marks each such span's resource
with ``hiro.capture_content`` = false, a fact rather than content, so the server can tell a
deliberate choice from content that never arrived. Marking here rather than on the
provider covers an app whose own provider observe joined.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Final

from opentelemetry.context import Context
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import Event, ReadableSpan, Span, SpanProcessor
from opentelemetry.util.types import Attributes

from hiro_ai.observe._config import CAPTURE_CONTENT_ATTR, HIRO_TRACE_ATTR

GENAI_PREFIXES: Final[tuple[str, ...]] = ("gen_ai.", "llm.", "openinference.")
SCOPE_PREFIXES: Final[tuple[str, ...]] = ("openinference.", "hiro_ai.observe")
CONTENT_ATTRIBUTES: Final[tuple[str, ...]] = (
    "input.value",
    "output.value",
    "input.images",
    "output.images",
    "llm.input_messages",
    "llm.output_messages",
    "llm.prompts",
    "llm.choices",
    "llm.function_call",
    "llm.prompt_template.template",
    "llm.prompt_template.variables",
    "embedding.embeddings",
    "retrieval.documents",
    "gen_ai.prompt",
    "gen_ai.completion",
    "gen_ai.input.messages",
    "gen_ai.output.messages",
    "gen_ai.system_instructions",
    "gen_ai.tool.call.arguments",
    "gen_ai.tool.call.result",
)


def is_hiro_span(span: ReadableSpan) -> bool:
    scope = span.instrumentation_scope
    if scope is not None and scope.name.startswith(SCOPE_PREFIXES):
        return True
    attributes = span.attributes or {}
    return attributes.get(HIRO_TRACE_ATTR) is True or any(
        key.startswith(GENAI_PREFIXES) for key in attributes
    )


def is_content_attribute(key: str) -> bool:
    return any(key == name or key.startswith(f"{name}.") for name in CONTENT_ATTRIBUTES)


def _without_content(attributes: Attributes) -> dict[str, Any]:
    source: Mapping[str, Any] = attributes or {}
    return {key: value for key, value in source.items() if not is_content_attribute(key)}


def redact_content(span: ReadableSpan) -> ReadableSpan:
    """A copy of ``span`` with no content attributes, marked as captured without content."""
    events = [
        Event(event.name, _without_content(event.attributes), event.timestamp)
        for event in span.events
    ]
    return ReadableSpan(
        name=span.name,
        context=span.context,
        parent=span.parent,
        resource=span.resource.merge(Resource({CAPTURE_CONTENT_ATTR: False})),
        attributes=_without_content(span.attributes),
        events=events,
        links=span.links,
        kind=span.kind,
        status=span.status,
        start_time=span.start_time,
        end_time=span.end_time,
        instrumentation_scope=span.instrumentation_scope,
    )


class HiroSpanProcessor(SpanProcessor):
    """Wrap an exporting processor so an app's HTTP and database spans stay out of Hiro."""

    def __init__(self, inner: SpanProcessor, *, capture_content: bool = True) -> None:
        self._inner = inner
        self._capture_content = capture_content
        self._stopped = False

    def on_start(self, span: Span, parent_context: Context | None = None) -> None:
        if not self._stopped:
            self._inner.on_start(span, parent_context)

    def on_end(self, span: ReadableSpan) -> None:
        if self._stopped or not is_hiro_span(span):
            return
        self._inner.on_end(span if self._capture_content else redact_content(span))

    def shutdown(self) -> None:
        if not self._stopped:
            self._stopped = True
            self._inner.shutdown()

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        return True if self._stopped else self._inner.force_flush(timeout_millis)
