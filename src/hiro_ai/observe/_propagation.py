"""W3C ``traceparent`` across process boundaries, so two agents share one trace.

``inject`` writes the current step's context into outgoing headers; ``continue_trace`` runs
a block as the remote caller's child. On the server, a workspace key then links the runs of
one trace across its agents. Each helper does nothing when OpenTelemetry is not installed.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, MutableMapping
from contextlib import contextmanager
from typing import Any


def _propagator() -> Any | None:
    try:
        from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator
    except ImportError:
        return None
    return TraceContextTextMapPropagator()


def inject(headers: MutableMapping[str, str] | None = None) -> MutableMapping[str, str]:
    """``headers`` with this step's ``traceparent`` added; a new dict when none is given."""
    carrier: MutableMapping[str, str] = {} if headers is None else headers
    propagator = _propagator()
    if propagator is not None:
        propagator.inject(carrier)
    return carrier


def extract(headers: Mapping[str, str]) -> Any | None:
    """The OpenTelemetry context a caller's ``traceparent`` names, or ``None`` without one."""
    propagator = _propagator()
    if propagator is None:
        return None
    lowered = {key.lower(): value for key, value in headers.items()}
    return propagator.extract(lowered)


@contextmanager
def continue_trace(headers: Mapping[str, str]) -> Iterator[None]:
    """Run the block as a continuation of the trace named in ``headers``."""
    context = extract(headers)
    if context is None:
        yield
        return
    from opentelemetry import context as otel_context

    token = otel_context.attach(context)
    try:
        yield
    finally:
        otel_context.detach(token)
