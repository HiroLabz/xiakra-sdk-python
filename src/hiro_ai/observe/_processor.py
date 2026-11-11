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

import json
import logging
from collections.abc import Mapping, Sequence
from typing import Any, Final

from opentelemetry.context import Context
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import Event, ReadableSpan, Span, SpanProcessor
from opentelemetry.sdk.trace.export import SpanExporter, SpanExportResult
from opentelemetry.trace import Status
from opentelemetry.util.types import Attributes

from hiro_ai.observe._config import (
    ATTR_ENVIRONMENT,
    CAPTURE_CONTENT_ATTR,
    HIRO_TRACE_ATTR,
    SCOPE_NAME,
    AnonymizerHook,
    AnonymizerRules,
)
from hiro_ai.observe._state import ExportCounts, is_enabled, runtime

LOGGER = logging.getLogger(SCOPE_NAME)
REDACTED: Final[str] = "[redacted]"
HOOK_FAILED_WARNING: Final[str] = "hiro_ai.observe anonymizer hook failed (%s); value redacted."
PREPARE_FAILED_WARNING: Final[str] = "hiro_ai.observe dropped a span it could not prepare (%s)."
REJECTED_WARNING: Final[str] = "Hiro refused %d span(s): %s"
PARTIAL_UNREADABLE: Final[str] = "hiro_ai.observe cannot read export responses (%s)."
KEY_PARTIAL_SUCCESS: Final[str] = "partialSuccess"
KEY_REJECTED_SPANS: Final[str] = "rejectedSpans"
KEY_ERROR_MESSAGE: Final[str] = "errorMessage"
STATUS_DESCRIPTION_KEY: Final[str] = "status.description"
JSON_OPENERS: Final[tuple[str, ...]] = ("{", "[")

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
    "exception.message",
    "exception.stacktrace",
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


def _copy(span: ReadableSpan, **changes: Any) -> ReadableSpan:
    fields: dict[str, Any] = {
        "name": span.name,
        "context": span.context,
        "parent": span.parent,
        "resource": span.resource,
        "attributes": span.attributes,
        "events": span.events,
        "links": span.links,
        "kind": span.kind,
        "status": span.status,
        "start_time": span.start_time,
        "end_time": span.end_time,
        "instrumentation_scope": span.instrumentation_scope,
    }
    return ReadableSpan(**{**fields, **changes})


def redact_content(span: ReadableSpan) -> ReadableSpan:
    """A copy of ``span`` with no content attributes, marked as captured without content.

    A failed span's status text is dropped too: it repeats the exception message, which can
    quote a prompt. The exception type stays, because a type is a fact rather than content.
    """
    events = [
        Event(event.name, _without_content(event.attributes), event.timestamp)
        for event in span.events
    ]
    return _copy(
        span,
        resource=span.resource.merge(Resource({CAPTURE_CONTENT_ATTR: False})),
        attributes=_without_content(span.attributes),
        events=events,
        status=Status(span.status.status_code),
    )


def _names_field(key: str, fields: frozenset[str]) -> bool:
    lowered = key.lower()
    return lowered in fields or lowered.rsplit(".", 1)[-1] in fields


def _scrubbed(value: Any, fields: frozenset[str]) -> Any:
    if isinstance(value, dict):
        return {
            key: REDACTED if str(key).lower() in fields else _scrubbed(item, fields)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [_scrubbed(item, fields) for item in value]
    return value


def _scrub_json_text(value: str, fields: frozenset[str]) -> str:
    if not fields or not value.lstrip().startswith(JSON_OPENERS):
        return value
    try:
        decoded = json.loads(value)
    except ValueError:
        return value
    scrubbed = _scrubbed(decoded, fields)
    return value if scrubbed == decoded else json.dumps(scrubbed, ensure_ascii=False)


def _hooked(hook: AnonymizerHook, key: str, value: Any) -> Any:
    try:
        return hook(key, value)
    except Exception as error:
        LOGGER.warning(HOOK_FAILED_WARNING, type(error).__name__)
        return REDACTED


def anonymized_attributes(attributes: Attributes, rules: AnonymizerRules) -> dict[str, Any]:
    """``attributes`` with named fields replaced, inside JSON text too, then hooked."""
    kept: dict[str, Any] = {}
    for key, value in (attributes or {}).items():
        current: Any = value
        if _names_field(key, rules.fields):
            current = REDACTED
        elif isinstance(value, str):
            current = _scrub_json_text(value, rules.fields)
        if rules.hook is not None:
            current = _hooked(rules.hook, key, current)
        if current is not None:
            kept[key] = current
    return kept


def anonymize_span(span: ReadableSpan, rules: AnonymizerRules) -> ReadableSpan:
    """A copy of ``span`` the anonymizer rules have been applied to."""
    events = [
        Event(event.name, anonymized_attributes(event.attributes, rules), event.timestamp)
        for event in span.events
    ]
    status = span.status
    if rules.hook is not None and status.description:
        described = _hooked(rules.hook, STATUS_DESCRIPTION_KEY, status.description)
        status = Status(status.status_code, str(described) if described is not None else None)
    return _copy(
        span,
        attributes=anonymized_attributes(span.attributes, rules),
        events=events,
        status=status,
    )


def partial_success_of(body: bytes, content_type: str) -> tuple[int, str | None]:
    """How many spans an export response refused, and why."""
    if not body:
        return 0, None
    if "json" in content_type:
        partial = json.loads(body).get(KEY_PARTIAL_SUCCESS) or {}
        return int(partial.get(KEY_REJECTED_SPANS) or 0), partial.get(KEY_ERROR_MESSAGE)
    from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import (
        ExportTraceServiceResponse,
    )

    reply = ExportTraceServiceResponse.FromString(body)
    return reply.partial_success.rejected_spans, reply.partial_success.error_message or None


class _ReportingTransport:
    """Delegate to the exporter's transport, reading ``partialSuccess`` off each response."""

    def __init__(self, inner: Any, counts: ExportCounts) -> None:
        self._inner = inner
        self._counts = counts

    def request(self, *args: Any, **kwargs: Any) -> Any:
        result = self._inner.request(*args, **kwargs)
        try:
            if result.status_code is not None and result.status_code < 300:
                rejected, message = partial_success_of(
                    result.content(), result.headers().get("content-type", "")
                )
                if rejected:
                    self._counts.rejected(rejected, message)
                    LOGGER.warning(REJECTED_WARNING, rejected, message or "no reason given")
        except Exception as error:
            LOGGER.debug(PARTIAL_UNREADABLE, type(error).__name__)
        return result

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


def report_partial_success(exporter: Any, counts: ExportCounts) -> bool:
    """Watch ``exporter``'s responses for rejected spans; the SDK exporter ignores them.

    It keeps no public hook for the response body, so this wraps the private transport. An
    exporter version without one still exports and counts failures: the only thing lost
    is the server's rejection count.
    """
    client: Any = getattr(exporter, "_client", None)
    transport = getattr(client, "_transport", None)
    if transport is None:
        LOGGER.debug(PARTIAL_UNREADABLE, "no transport")
        return False
    client._transport = _ReportingTransport(transport, counts)
    return True


class CountingExporter(SpanExporter):
    """Tally what the wrapped exporter delivered and lost, for ``flush()`` to report."""

    def __init__(self, inner: SpanExporter, counts: ExportCounts) -> None:
        self._inner = inner
        self._counts = counts

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        try:
            result = self._inner.export(spans)
        except Exception:
            self._counts.settled(len(spans), ok=False)
            raise
        self._counts.settled(len(spans), ok=result is SpanExportResult.SUCCESS)
        return result

    def shutdown(self) -> None:
        self._inner.shutdown()

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        return self._inner.force_flush(timeout_millis)


class HiroSpanProcessor(SpanProcessor):
    """Wrap an exporting processor so an app's HTTP and database spans stay out of Hiro."""

    def __init__(
        self,
        inner: SpanProcessor,
        *,
        capture_content: bool = True,
        rules: AnonymizerRules | None = None,
        counts: ExportCounts | None = None,
    ) -> None:
        self._inner = inner
        self._capture_content = capture_content
        self._rules = rules
        self._counts = counts if counts is not None else runtime.counts
        self._stopped = False

    def on_start(self, span: Span, parent_context: Context | None = None) -> None:
        if not self._stopped:
            self._inner.on_start(span, parent_context)

    def _prepared(self, span: ReadableSpan) -> ReadableSpan:
        prepared = span if self._capture_content else redact_content(span)
        if self._rules:
            prepared = anonymize_span(prepared, self._rules)
        environment = runtime.environment
        if environment and ATTR_ENVIRONMENT not in (prepared.attributes or {}):
            attributes = {**(prepared.attributes or {}), ATTR_ENVIRONMENT: environment}
            prepared = _copy(prepared, attributes=attributes)
        return prepared

    def on_end(self, span: ReadableSpan) -> None:
        if self._stopped or not is_enabled() or not is_hiro_span(span):
            return
        self._counts.handed_off()
        try:
            prepared = self._prepared(span)
        except Exception as error:
            LOGGER.warning(PREPARE_FAILED_WARNING, type(error).__name__)
            self._counts.settled(1, ok=False)
            return
        self._inner.on_end(prepared)

    def shutdown(self) -> None:
        if not self._stopped:
            self._stopped = True
            self._inner.shutdown()

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        return True if self._stopped else self._inner.force_flush(timeout_millis)
