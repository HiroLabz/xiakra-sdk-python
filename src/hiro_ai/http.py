"""The one place a request is made: auth, retries and error mapping.

Every attempt goes over the client's pooled connection (:mod:`hiro_ai.transport`), and
the loop retries both the statuses the API declares transient and the transport failures
that never produced one — but only where :func:`~hiro_ai.headers.is_replayable` says a
replay cannot duplicate a side effect. A connection reset on a ``POST`` is *not* evidence
the request was lost; it may have run and billed before the socket died.

This module re-exports the pieces it is assembled from, so ``from hiro_ai.http import
ClientConfig, RequestSpec, request`` keeps working.
"""

from __future__ import annotations

import asyncio
import time
from typing import Any

import httpx

from hiro_ai.config import ClientConfig, RequestSpec, request_url
from hiro_ai.constants import (
    CODE_FIELD,
    ERROR_FIELD,
    HTTP_CONFLICT,
    IDEMPOTENCY_HEADER,
    IDEMPOTENT_METHODS,
    IN_FLIGHT_CODE,
    MESSAGE_FIELD,
    NO_CONTENT_STATUS,
    NO_STATUS,
    RETRY_AFTER_HEADER,
    TRANSPORT_ERROR_CODE,
)
from hiro_ai.errors import HiroError, error_from_response
from hiro_ai.headers import (
    agent_config,
    auth_headers,
    call_headers,
    honours_idempotency,
    is_replayable,
    merge_headers,
    route_of,
    spec_headers,
)
from hiro_ai.retry import (
    TIMED_OUT_AFTER_SENDING,
    backoff,
    retryable_status,
    retryable_transport,
    status_delay,
)

__all__ = [
    "ClientConfig",
    "RequestSpec",
    "agent_config",
    "arequest",
    "auth_headers",
    "call_headers",
    "honours_idempotency",
    "is_replayable",
    "merge_headers",
    "request",
    "request_url",
    "route_of",
    "spec_headers",
]


def _body(response: httpx.Response) -> Any:
    try:
        return response.json()
    except ValueError:
        return response.text


def _succeeded(response: httpx.Response) -> Any:
    return None if response.status_code == NO_CONTENT_STATUS else _body(response)


def _stamped_key(spec: RequestSpec, headers: dict[str, str]) -> str | None:
    """The key a replayable write carries, or ``None`` for a read or an unkeyed write."""
    if spec.method.upper() in IDEMPOTENT_METHODS:
        return None
    return headers.get(IDEMPOTENCY_HEADER) or None


def _failed(response: httpx.Response, key: str | None = None) -> HiroError:
    body = _body(response)
    error = error_from_response(response.status_code, body, response.headers)
    if response.status_code == HTTP_CONFLICT and error.code == IN_FLIGHT_CODE:
        error.idempotency_key = key
    return error


def _transport_error(error: httpx.HTTPError, key: str | None = None) -> HiroError:
    """Surface a connect/read failure as the SDK's own error type, never httpx's.

    A read or write timeout on a keyed write means the run may still be going, so the key
    travels on the error and the message says how to collect the result.
    """
    message = str(error)
    kept_key = None
    if key is not None and isinstance(error, TIMED_OUT_AFTER_SENDING):
        kept_key = key
        message = (
            f"{message or type(error).__name__}: the run may still be going. Call again with"
            f" idempotency_key={key!r} to collect its result once it has finished, or raise"
            " the client's timeout_s."
        )
    envelope = {ERROR_FIELD: {CODE_FIELD: TRANSPORT_ERROR_CODE, MESSAGE_FIELD: message}}
    return error_from_response(NO_STATUS, envelope, idempotency_key=kept_key)


def _payload(spec: RequestSpec) -> dict[str, Any]:
    """The httpx body keyword for this spec: multipart parts, or a JSON body."""
    if not spec.is_multipart:
        return {"json": spec.json}
    return {"files": dict(spec.files or {}), "data": dict(spec.data or {})}


def _status_pause(response: httpx.Response, attempt: int, config: ClientConfig) -> float:
    return status_delay(
        response.headers.get(RETRY_AFTER_HEADER), attempt, config.retry_delay_s, config.jitter
    )


def request(spec: RequestSpec, config: ClientConfig) -> Any:
    """Issue one request over the pooled connection, retrying only what is safe to."""
    headers = call_headers(spec, config)
    safe = is_replayable(spec.method, spec.path, headers)
    key = _stamped_key(spec, headers)
    client = config.pool.client(config.timeout_s)
    url = request_url(config, spec.path)
    for attempt in range(config.max_retries + 1):
        try:
            response = client.request(spec.method, url, headers=headers, **_payload(spec))
        except httpx.TransportError as error:
            if not retryable_transport(attempt, config.max_retries, safe, error, key is not None):
                raise _transport_error(error, key) from error
            time.sleep(backoff(attempt, config.retry_delay_s, config.jitter))
            continue
        except httpx.HTTPError as error:
            raise _transport_error(error, key) from error
        if response.is_success:
            return _succeeded(response)
        if not retryable_status(response.status_code, attempt, config.max_retries, safe):
            raise _failed(response, key)
        time.sleep(_status_pause(response, attempt, config))
    raise error_from_response(NO_STATUS, None)


async def arequest(spec: RequestSpec, config: ClientConfig) -> Any:
    """The awaitable twin of :func:`request`, with identical retry behaviour."""
    headers = call_headers(spec, config)
    safe = is_replayable(spec.method, spec.path, headers)
    key = _stamped_key(spec, headers)
    client = config.pool.async_client(config.timeout_s)
    url = request_url(config, spec.path)
    for attempt in range(config.max_retries + 1):
        try:
            response = await client.request(spec.method, url, headers=headers, **_payload(spec))
        except httpx.TransportError as error:
            if not retryable_transport(attempt, config.max_retries, safe, error, key is not None):
                raise _transport_error(error, key) from error
            await asyncio.sleep(backoff(attempt, config.retry_delay_s, config.jitter))
            continue
        except httpx.HTTPError as error:
            raise _transport_error(error, key) from error
        if response.is_success:
            return _succeeded(response)
        if not retryable_status(response.status_code, attempt, config.max_retries, safe):
            raise _failed(response, key)
        await asyncio.sleep(_status_pause(response, attempt, config))
    raise error_from_response(NO_STATUS, None)
