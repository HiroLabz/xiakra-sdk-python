"""The tracing calls an application makes: the decorator, steps and the update helpers.

Every call here is safe to leave in place: with tracing off (no ``init()``, no extra, a
missing key, ``disable()``, or ``HIRO_OBSERVE_DISABLED``) each one does nothing, and an
attribute that cannot be serialized is skipped rather than raised.
"""

from __future__ import annotations

import inspect
import logging
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from functools import wraps
from typing import Any, Final

from hiro_ai.observe._attachments import AttachmentData, enqueue
from hiro_ai.observe._config import (
    ATTR_FLOW,
    ATTR_SESSION_ID,
    ATTR_USER_ID,
    DEFAULT_STEP_NAME,
    DEFAULT_TRACE_NAME,
    HIRO_TRACE_ATTR,
    SCOPE_NAME,
)
from hiro_ai.observe._spans import (
    RUN_SPAN,
    activated,
    apply,
    begin,
    current_run,
    text_of,
    tracer,
)
from hiro_ai.observe._state import runtime

LOGGER = logging.getLogger(SCOPE_NAME)

NOT_A_FLOW_WARNING: Final[str] = "hiro_ai.observe ignored a flow that is not a mapping."
NO_STEP_WARNING: Final[str] = "hiro_ai.observe skipped an attachment made outside any step."
RECEIVER_NAMES: Final[frozenset[str]] = frozenset({"self", "cls"})


@contextmanager
def trace(
    name: str = DEFAULT_TRACE_NAME,
    *,
    session_id: str | None = None,
    user_id: str | None = None,
) -> Iterator[Any]:
    """One conversation turn: groups every model call inside into a session and end user."""
    source = tracer()
    if source is None:
        yield None
        return
    from openinference.instrumentation import using_attributes

    attributes: dict[str, Any] = {HIRO_TRACE_ATTR: True}
    if session_id:
        attributes[ATTR_SESSION_ID] = session_id
    if user_id:
        attributes[ATTR_USER_ID] = user_id
    with (
        source.start_as_current_span(name, attributes=attributes) as span,
        using_attributes(session_id=session_id or "", user_id=user_id or ""),
    ):
        token = RUN_SPAN.set(span) if current_run() is None else None
        try:
            yield span
        finally:
            if token is not None:
                RUN_SPAN.reset(token)


@contextmanager
def step(
    name: str = DEFAULT_STEP_NAME,
    *,
    kind: str | None = None,
    input: Any = None,
    output: Any = None,
    metadata: Mapping[str, Any] | None = None,
    tags: Sequence[str] | None = None,
    cost_usd: float | None = None,
) -> Iterator[Any]:
    """One step of the run; ``kind`` is model, tool, subagent, workflow, retrieval or guardrail."""
    started = begin(
        name,
        kind=kind,
        input=input,
        output=output,
        metadata=metadata,
        tags=tags,
        cost_usd=cost_usd,
    )
    if started is None:
        yield None
        return
    span, is_run = started
    try:
        with activated(span, is_run):
            yield span
    finally:
        span.end()


def _arguments(fn: Callable[..., Any], args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
    try:
        bound = inspect.signature(fn).bind_partial(*args, **kwargs).arguments
    except (TypeError, ValueError):
        return {"args": list(args), "kwargs": kwargs}
    return {key: value for key, value in bound.items() if key not in RECEIVER_NAMES}


def observe(
    name: str | Callable[..., Any] | None = None,
    *,
    kind: str | None = None,
    capture_input: bool = True,
    capture_output: bool = True,
    metadata: Mapping[str, Any] | None = None,
    tags: Sequence[str] | None = None,
) -> Any:
    """Trace a function, coroutine or generator as a step; the outermost call is the run.

    Nested calls nest. Arguments and the return value are recorded unless turned off here
    or by ``capture_content=False``. A generator's items are not buffered into the output.
    """
    if callable(name):
        return observe()(name)

    def decorate(fn: Callable[..., Any]) -> Any:
        label = name if isinstance(name, str) else fn.__qualname__

        def opened(args: tuple[Any, ...], kwargs: dict[str, Any]) -> tuple[Any, bool] | None:
            if tracer() is None:
                return None
            recorded = _arguments(fn, args, kwargs) if capture_input else None
            return begin(label, kind=kind, input=recorded, metadata=metadata, tags=tags)

        def finished(span: Any, value: Any) -> None:
            if capture_output:
                apply(span, output=value)

        if inspect.isasyncgenfunction(fn):
            return _wrap_async_generator(fn, opened)
        if inspect.isgeneratorfunction(fn):
            return _wrap_generator(fn, opened)
        if inspect.iscoroutinefunction(fn):
            return _wrap_coroutine(fn, opened, finished)
        return _wrap_function(fn, opened, finished)

    return decorate


def _wrap_function(fn: Any, opened: Any, finished: Any) -> Any:
    @wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        started = opened(args, kwargs)
        if started is None:
            return fn(*args, **kwargs)
        span, is_run = started
        try:
            with activated(span, is_run):
                value = fn(*args, **kwargs)
                finished(span, value)
                return value
        finally:
            span.end()

    return wrapper


def _wrap_coroutine(fn: Any, opened: Any, finished: Any) -> Any:
    @wraps(fn)
    async def wrapper(*args: Any, **kwargs: Any) -> Any:
        started = opened(args, kwargs)
        if started is None:
            return await fn(*args, **kwargs)
        span, is_run = started
        try:
            with activated(span, is_run):
                value = await fn(*args, **kwargs)
                finished(span, value)
                return value
        finally:
            span.end()

    return wrapper


def _wrap_generator(fn: Any, opened: Any) -> Any:
    @wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        started = opened(args, kwargs)
        if started is None:
            yield from fn(*args, **kwargs)
            return
        span, is_run = started
        source = fn(*args, **kwargs)
        try:
            while True:
                with activated(span, is_run):
                    try:
                        item = next(source)
                    except StopIteration:
                        return
                yield item
        finally:
            source.close()
            span.end()

    return wrapper


def _wrap_async_generator(fn: Any, opened: Any) -> Any:
    @wraps(fn)
    async def wrapper(*args: Any, **kwargs: Any) -> Any:
        started = opened(args, kwargs)
        if started is None:
            async for item in fn(*args, **kwargs):
                yield item
            return
        span, is_run = started
        source = fn(*args, **kwargs)
        try:
            while True:
                with activated(span, is_run):
                    try:
                        item = await source.__anext__()
                    except StopAsyncIteration:
                        return
                yield item
        finally:
            await source.aclose()
            span.end()

    return wrapper


def _current_step() -> Any | None:
    if tracer() is None:
        return None
    from opentelemetry import trace as otel_trace

    span = otel_trace.get_current_span()
    return span if span.is_recording() else None


def update_current_step(
    *,
    input: Any = None,
    output: Any = None,
    metadata: Mapping[str, Any] | None = None,
    tags: Sequence[str] | None = None,
    cost_usd: float | None = None,
    name: str | None = None,
) -> None:
    """Add to the step in progress; tags and metadata accumulate."""
    apply(
        _current_step(),
        input=input,
        output=output,
        metadata=metadata,
        tags=tags,
        cost_usd=cost_usd,
        name=name,
    )


def _run_target() -> Any | None:
    return current_run() or _current_step()


def update_current_run(
    *,
    input: Any = None,
    output: Any = None,
    metadata: Mapping[str, Any] | None = None,
    tags: Sequence[str] | None = None,
    session_id: str | None = None,
    user_id: str | None = None,
) -> None:
    """Add to the run in progress, whichever step is current."""
    apply(
        _run_target(),
        input=input,
        output=output,
        metadata=metadata,
        tags=tags,
        session_id=session_id,
        user_id=user_id,
    )


def set_environment(environment: str | None) -> None:
    """Name the environment for every span ending from now on; ``None`` clears it."""
    runtime.environment = environment or None


def log_flow(flow: Mapping[str, Any]) -> None:
    """Record the run's agent graph, drawn as its Flow panel."""
    if not isinstance(flow, Mapping):
        LOGGER.warning(NOT_A_FLOW_WARNING)
        return
    target = _run_target()
    if target is not None:
        target.set_attribute(ATTR_FLOW, text_of(dict(flow)))


def attach_to(
    span: Any,
    data: AttachmentData,
    *,
    name: str | None = None,
    mime: str | None = None,
    agent_id: str | None = None,
) -> bool:
    """Upload ``data`` against ``span``. ``False`` when nothing will be sent."""
    settings = runtime.settings
    if span is None or settings is None or tracer() is None or not settings.capture_content:
        return False
    context = span.get_span_context()
    return enqueue(
        settings,
        trace_id=format(context.trace_id, "032x"),
        span_id=format(context.span_id, "016x"),
        data=data,
        name=name,
        mime=mime,
        agent_id=agent_id,
    )


def attach(
    data: AttachmentData,
    *,
    name: str | None = None,
    mime: str | None = None,
    agent_id: str | None = None,
) -> bool:
    """Attach bytes, text or a file to the current step; nothing is sent with capture off."""
    span = _current_step()
    if span is None:
        if tracer() is not None:
            LOGGER.warning(NO_STEP_WARNING)
        return False
    return attach_to(span, data, name=name, mime=mime, agent_id=agent_id)
