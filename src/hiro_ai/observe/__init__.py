"""Send an existing agent's traces to Hiro (ADR-0023).

``init()`` never raises and never blocks the app: with no key, a missing extra or any other
failure it logs one warning, returns ``False``, and every other call becomes a no-op. The
key comes from the argument, then ``HIRO_OBSERVE_KEY`` in the environment, then a ``.env``
file in the working directory, and travels only in the exporter's ``Authorization`` header.
It joins an OpenTelemetry provider the app already has instead of replacing it, and exports
only GenAI spans plus the turn spans ``trace()`` opens. ``capture_content=False`` keeps
prompts, messages, replies and tool payloads inside the process. Requires the ``observe``
extra: ``pip install "hiro-ai[observe]"``.
"""

from __future__ import annotations

import atexit
import logging
import os
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

from hiro_ai.base_url import MissingBaseUrlError
from hiro_ai.observe._config import (
    DEFAULT_TRACE_NAME,
    ENV_FILE_NAME,
    HIRO_TRACE_ATTR,
    MISSING_KEY_WARNING,
    OBSERVE_KEY_ENV,
    OTLP_TRACES_PATH,
    SCOPE_NAME,
    UNSUPPORTED_BASE_WARNING,
    ObserveSettings,
    UnsupportedBaseURLError,
    resolve_settings,
)

if TYPE_CHECKING:
    from opentelemetry.sdk.trace import SpanProcessor, TracerProvider
    from opentelemetry.sdk.trace.export import SpanExporter

    from hiro_ai.observe._processor import HiroSpanProcessor

LOGGER = logging.getLogger("hiro_ai.observe")
MISSING_EXTRA_WARNING: Final[str] = (
    "hiro_ai.observe is off: the observe extra is not installed. "
    'Run `pip install "hiro-ai[observe]"`.'
)
MISSING_BASE_WARNING: Final[str] = "hiro_ai.observe is off: %s"
START_FAILED_WARNING: Final[str] = "hiro_ai.observe is off: tracing could not start (%s)."
INSTRUMENTOR_INACTIVE_WARNING: Final[str] = (
    "hiro_ai.observe could not instrument the OpenAI SDK; model calls will not be traced. "
    "It needs openai 2.8 or newer."
)

_active: HiroSpanProcessor | None = None
_provider_in_use: TracerProvider | None = None
_exit_flush_registered: bool = False


def _exporter(settings: ObserveSettings) -> SpanExporter:
    from opentelemetry.exporter.otlp.proto.http import Compression
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

    return OTLPSpanExporter(
        endpoint=settings.endpoint, headers=settings.headers, compression=Compression.Gzip
    )


def _span_processor(exporter: SpanExporter) -> SpanProcessor:
    from opentelemetry.sdk.trace.export import BatchSpanProcessor

    return BatchSpanProcessor(exporter)


def _provider(settings: ObserveSettings) -> TracerProvider:
    from opentelemetry import trace as otel_trace
    from opentelemetry.sdk.resources import SERVICE_NAME, Resource
    from opentelemetry.sdk.trace import TracerProvider

    current = otel_trace.get_tracer_provider()
    if isinstance(current, TracerProvider):
        return current
    attributes = {SERVICE_NAME: settings.service_name} if settings.service_name else {}
    provider = TracerProvider(resource=Resource.create(attributes))
    otel_trace.set_tracer_provider(provider)
    return provider


def _instrument(provider: TracerProvider, capture_content: bool) -> None:
    from openinference.instrumentation import TraceConfig
    from openinference.instrumentation.openai import OpenAIInstrumentor

    instrumentor = OpenAIInstrumentor()
    if not instrumentor.is_instrumented_by_opentelemetry:
        hidden = not capture_content
        config = (
            TraceConfig(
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
            if hidden
            else TraceConfig()
        )
        instrumentor.instrument(tracer_provider=provider, config=config)
    if not instrumentor.is_instrumented_by_opentelemetry:
        LOGGER.warning(INSTRUMENTOR_INACTIVE_WARNING)


def _start(settings: ObserveSettings) -> None:
    global _active, _provider_in_use
    from hiro_ai.observe._processor import HiroSpanProcessor

    processor = HiroSpanProcessor(
        _span_processor(_exporter(settings)), capture_content=settings.capture_content
    )
    try:
        provider = _provider(settings)
        provider.add_span_processor(processor)
        _instrument(provider, settings.capture_content)
    except BaseException:
        processor.shutdown()
        raise
    _active, _provider_in_use = processor, provider
    _register_exit_flush()


def _register_exit_flush() -> None:
    global _exit_flush_registered
    if not _exit_flush_registered:
        atexit.register(_flush_at_exit)
        _exit_flush_registered = True


def _flush_at_exit() -> None:
    with suppress(Exception):
        flush()


def init(
    api_key: str | None = None,
    base_url: str | None = None,
    service_name: str | None = None,
    capture_content: bool = True,
) -> bool:
    """Start sending traces to Hiro. Returns whether tracing is active."""
    if _active is not None:
        return True
    try:
        folder = Path.cwd()
        settings = resolve_settings(
            os.environ,
            api_key=api_key,
            base_url=base_url,
            service_name=service_name,
            capture_content=capture_content,
            env_file=folder / ENV_FILE_NAME,
        )
        if settings is None:
            LOGGER.warning(MISSING_KEY_WARNING, folder)
            return False
        _start(settings)
    except UnsupportedBaseURLError:
        LOGGER.warning(UNSUPPORTED_BASE_WARNING)
        return False
    except MissingBaseUrlError as error:
        LOGGER.warning(MISSING_BASE_WARNING, error)
        return False
    except ImportError:
        LOGGER.warning(MISSING_EXTRA_WARNING)
        return False
    except Exception as error:
        LOGGER.warning(START_FAILED_WARNING, type(error).__name__)
        return False
    return True


@contextmanager
def trace(
    name: str = DEFAULT_TRACE_NAME,
    *,
    session_id: str | None = None,
    user_id: str | None = None,
) -> Iterator[Any]:
    """One conversation turn: groups every model call inside into a session and end user."""
    if _active is None or _provider_in_use is None:
        yield None
        return
    from openinference.instrumentation import using_attributes

    attributes: dict[str, Any] = {HIRO_TRACE_ATTR: True}
    if session_id:
        attributes["session.id"] = session_id
    if user_id:
        attributes["user.id"] = user_id
    tracer = _provider_in_use.get_tracer(SCOPE_NAME)
    with (
        tracer.start_as_current_span(name, attributes=attributes) as span,
        using_attributes(session_id=session_id or "", user_id=user_id or ""),
    ):
        yield span


def flush(timeout_millis: int = 5000) -> bool:
    """Send buffered spans now; call it before a short-lived process exits."""
    return _active.force_flush(timeout_millis) if _active is not None else True


def _reset_for_tests() -> None:
    global _active, _provider_in_use, _exit_flush_registered
    atexit.unregister(_flush_at_exit)
    _exit_flush_registered = False
    if _active is not None:
        _active.shutdown()
    _active, _provider_in_use = None, None
    try:
        from openinference.instrumentation.openai import OpenAIInstrumentor
    except ImportError:
        return
    instrumentor = OpenAIInstrumentor()
    if instrumentor.is_instrumented_by_opentelemetry:
        instrumentor.uninstrument()


__all__ = ["OBSERVE_KEY_ENV", "OTLP_TRACES_PATH", "flush", "init", "trace"]
