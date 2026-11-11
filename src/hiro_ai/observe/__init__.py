"""Send an existing agent's traces to Hiro (ADR-0023).

``init()`` never raises and never blocks the app: with no key, a missing extra or any other
failure it logs one warning, returns ``False``, and every other call becomes a no-op. The
key comes from the argument, then ``HIRO_OBSERVE_KEY`` in the environment, then a ``.env``
file in the working directory, and travels only in the exporter's ``Authorization`` header.
It joins an OpenTelemetry provider the app already has instead of replacing it, and exports
only GenAI spans plus the spans observe itself opens. ``capture_content=False`` keeps
prompts, messages, replies, tool payloads and attachments inside the process.
``HIRO_OBSERVE_DISABLED=1`` or ``disable()`` turns all of it off. Requires the ``observe``
extra: ``pip install "hiro-ai[observe]"``.
"""

from __future__ import annotations

import atexit
import logging
import os
from collections.abc import Sequence
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING, Final

from hiro_ai.base_url import MissingBaseUrlError
from hiro_ai.observe import _attachments
from hiro_ai.observe._api import (
    attach,
    log_flow,
    observe,
    set_environment,
    step,
    trace,
    update_current_run,
    update_current_step,
)
from hiro_ai.observe._client import Client, Step
from hiro_ai.observe._config import (
    ENV_FILE_NAME,
    MISSING_KEY_WARNING,
    OBSERVE_KEY_ENV,
    OTLP_TRACES_PATH,
    UNSUPPORTED_BASE_WARNING,
    AnonymizerHook,
    AnonymizerRules,
    ObserveSettings,
    UnsupportedBaseURLError,
    resolve_settings,
)
from hiro_ai.observe._integrations import (
    instrument_frameworks,
    trace_config,
    uninstrument_frameworks,
)
from hiro_ai.observe._playground import serve_playground
from hiro_ai.observe._propagation import continue_trace, extract, inject
from hiro_ai.observe._state import ExportCounts, FlushReport, is_enabled, runtime

if TYPE_CHECKING:
    from opentelemetry.sdk.trace import SpanProcessor, TracerProvider
    from opentelemetry.sdk.trace.export import SpanExporter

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

DISABLED_INFO: Final[str] = "hiro_ai.observe is off: it is disabled for this process."

_exit_flush_registered: bool = False


def _exporter(settings: ObserveSettings) -> SpanExporter:
    from opentelemetry.exporter.otlp.proto.http import Compression
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

    from hiro_ai.observe._processor import report_partial_success

    exporter = OTLPSpanExporter(
        endpoint=settings.endpoint, headers=settings.headers, compression=Compression.Gzip
    )
    report_partial_success(exporter, runtime.counts)
    return exporter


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
    from openinference.instrumentation.openai import OpenAIInstrumentor

    instrumentor = OpenAIInstrumentor()
    if not instrumentor.is_instrumented_by_opentelemetry:
        instrumentor.instrument(tracer_provider=provider, config=trace_config(capture_content))
    if not instrumentor.is_instrumented_by_opentelemetry:
        LOGGER.warning(INSTRUMENTOR_INACTIVE_WARNING)


def _start(settings: ObserveSettings, rules: AnonymizerRules) -> None:
    from hiro_ai.observe._processor import CountingExporter, HiroSpanProcessor

    counts = ExportCounts()
    runtime.counts = counts
    processor = HiroSpanProcessor(
        _span_processor(CountingExporter(_exporter(settings), counts)),
        capture_content=settings.capture_content,
        rules=rules,
        counts=counts,
    )
    try:
        provider = _provider(settings)
        provider.add_span_processor(processor)
        _instrument(provider, settings.capture_content)
    except BaseException:
        processor.shutdown()
        raise
    runtime.processor, runtime.provider, runtime.settings = processor, provider, settings
    instrument_frameworks(provider, settings.capture_content)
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
    anonymize_fields: Sequence[str] = (),
    anonymize: AnonymizerHook | None = None,
) -> bool:
    """Start sending traces to Hiro. Returns whether tracing is active.

    ``anonymize_fields`` names attributes to replace before export, also inside JSON
    payloads. ``anonymize(key, value)`` then sees every attribute and returns the value to
    send, or ``None`` to drop it.
    """
    if runtime.processor is not None:
        return True
    if not is_enabled():
        LOGGER.info(DISABLED_INFO)
        return False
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
        fields = frozenset(field.lower() for field in anonymize_fields)
        _start(settings, AnonymizerRules(fields=fields, hook=anonymize))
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


def disable() -> None:
    """Stop exporting from now on; every observe call in this process becomes a no-op."""
    runtime.forced_enabled = False


def enable() -> None:
    """Undo ``disable()`` or ``HIRO_OBSERVE_DISABLED`` for this process."""
    runtime.forced_enabled = True


def flush(timeout_millis: int = 5000) -> FlushReport:
    """Send buffered spans and attachments now and report what happened since the last flush.

    Call it before a short-lived process exits. The report is truthy when nothing was
    dropped and the flush finished in time.
    """
    processor = runtime.processor
    if processor is None:
        return FlushReport()
    handed = runtime.counts.pending()
    uploaded = _attachments.drain(timeout_millis / 1000)
    completed = processor.force_flush(timeout_millis)
    return runtime.counts.report(handed_before_flush=handed, timed_out=not (completed and uploaded))


def _reset_for_tests() -> None:
    global _exit_flush_registered
    atexit.unregister(_flush_at_exit)
    _exit_flush_registered = False
    _attachments.reset()
    if runtime.processor is not None:
        runtime.processor.shutdown()
    runtime.reset()
    uninstrument_frameworks()
    try:
        from openinference.instrumentation.openai import OpenAIInstrumentor
    except ImportError:
        return
    instrumentor = OpenAIInstrumentor()
    if instrumentor.is_instrumented_by_opentelemetry:
        instrumentor.uninstrument()


__all__ = [
    "OBSERVE_KEY_ENV",
    "OTLP_TRACES_PATH",
    "Client",
    "FlushReport",
    "Step",
    "attach",
    "continue_trace",
    "disable",
    "enable",
    "extract",
    "flush",
    "init",
    "inject",
    "log_flow",
    "observe",
    "serve_playground",
    "set_environment",
    "step",
    "trace",
    "update_current_run",
    "update_current_step",
]
