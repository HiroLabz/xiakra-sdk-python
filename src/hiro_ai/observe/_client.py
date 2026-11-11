"""Manual runs and steps, for code where a decorator or ``with`` block does not fit.

Nothing here touches the current context: a span lives until ``end()``, so a run can start
in one callback and finish in another. With tracing off every handle is inert.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from types import TracebackType
from typing import Any

from hiro_ai.observe._api import attach_to
from hiro_ai.observe._attachments import AttachmentData
from hiro_ai.observe._config import DEFAULT_STEP_NAME, DEFAULT_TRACE_NAME, HIRO_TRACE_ATTR
from hiro_ai.observe._propagation import extract
from hiro_ai.observe._spans import apply, tracer


def _new_context(headers: Mapping[str, str] | None) -> Any:
    from opentelemetry.context import Context

    extracted = extract(headers) if headers else None
    return extracted if extracted is not None else Context()


class Step:
    """One span the caller opens and closes itself."""

    def __init__(self, span: Any = None) -> None:
        self._span = span

    @property
    def trace_id(self) -> str | None:
        return format(self._span.get_span_context().trace_id, "032x") if self._span else None

    @property
    def span_id(self) -> str | None:
        return format(self._span.get_span_context().span_id, "016x") if self._span else None

    def step(
        self,
        name: str = DEFAULT_STEP_NAME,
        *,
        kind: str | None = "workflow",
        input: Any = None,
        output: Any = None,
        metadata: Mapping[str, Any] | None = None,
        tags: Sequence[str] | None = None,
        cost_usd: float | None = None,
    ) -> Step:
        """Open a child of this step."""
        source = tracer()
        if source is None or self._span is None:
            return Step()
        from opentelemetry import trace as otel_trace

        context = otel_trace.set_span_in_context(self._span)
        child = source.start_span(name, context=context)
        apply(
            child,
            kind=kind,
            input=input,
            output=output,
            metadata=metadata,
            tags=tags,
            cost_usd=cost_usd,
        )
        return Step(child)

    def update(self, **fields: Any) -> None:
        """Set any of input, output, metadata, tags, cost_usd or name."""
        apply(self._span, **fields)

    def attach(
        self,
        data: AttachmentData,
        *,
        name: str | None = None,
        mime: str | None = None,
        agent_id: str | None = None,
    ) -> bool:
        return attach_to(self._span, data, name=name, mime=mime, agent_id=agent_id)

    def end(self, *, output: Any = None, error: BaseException | None = None) -> None:
        """Close the span. Calling it twice is harmless."""
        if self._span is None or not self._span.is_recording():
            return
        apply(self._span, output=output)
        if error is not None:
            from opentelemetry.trace import Status, StatusCode

            self._span.record_exception(error)
            self._span.set_status(Status(StatusCode.ERROR, f"{type(error).__name__}: {error}"))
        self._span.end()

    def __enter__(self) -> Step:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.end(error=exc)


class Client:
    """Starts runs by hand; ``run.step(...)`` then builds the tree under them."""

    def run(
        self,
        name: str = DEFAULT_TRACE_NAME,
        *,
        input: Any = None,
        metadata: Mapping[str, Any] | None = None,
        tags: Sequence[str] | None = None,
        session_id: str | None = None,
        user_id: str | None = None,
        headers: Mapping[str, str] | None = None,
    ) -> Step:
        """A new run, or the continuation of the caller's trace when ``headers`` carry one."""
        source = tracer()
        if source is None:
            return Step()
        span = source.start_span(
            name, context=_new_context(headers), attributes={HIRO_TRACE_ATTR: True}
        )
        apply(
            span,
            input=input,
            metadata=metadata,
            tags=tags,
            session_id=session_id,
            user_id=user_id,
        )
        return Step(span)

    def step(
        self,
        parent: Step,
        name: str = DEFAULT_STEP_NAME,
        *,
        kind: str | None = "workflow",
        input: Any = None,
        metadata: Mapping[str, Any] | None = None,
        tags: Sequence[str] | None = None,
        cost_usd: float | None = None,
    ) -> Step:
        """Open a child of ``parent``."""
        return parent.step(
            name, kind=kind, input=input, metadata=metadata, tags=tags, cost_usd=cost_usd
        )
