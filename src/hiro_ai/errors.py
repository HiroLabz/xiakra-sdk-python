"""Typed errors carrying the API's own message, and everything around it.

The backend returns one ``{"error": {"code", "message", "details"}}`` envelope whose
message is written to say what to do next. That string is preserved verbatim in
:attr:`HiroError.message` rather than replaced with a status text, because it is the
most useful thing a caller — or an AI coding tool reading the traceback — will see.

``details`` and the response's ``x-request-id`` are carried too: without them a 422 is
"Request validation failed." with no field named, and a support ticket has nothing in it
the API's own logs can be searched by. Rendering both into ``str(error)`` is what puts
them in the customer's log without asking anyone to remember to print them.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from hiro_ai.constants import (
    CODE_FIELD,
    DETAILS_FIELD,
    ERROR_FIELD,
    MESSAGE_FIELD,
    REQUEST_ID_HEADERS,
    RETRY_AFTER_DETAIL,
    RETRY_AFTER_HEADER,
)

DEFAULT_ERROR_CODE = "http_error"

type Details = Mapping[str, Any]
type ResponseHeaders = Mapping[str, str]


class HiroError(Exception):
    """Any non-success response from the API."""

    def __init__(
        self,
        status: int,
        code: str,
        message: str,
        *,
        details: Details | None = None,
        request_id: str | None = None,
        retry_after: float | None = None,
        idempotency_key: str | None = None,
    ) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message
        self.details = details
        """The envelope's ``details``: the 422 issue list, ``retry_after_seconds``, and
        whatever else the failing endpoint attached."""
        self.request_id = request_id
        """The API's id for this response, or ``None`` from a server that sends none."""
        self.retry_after = retry_after
        self.idempotency_key = idempotency_key
        """The ``Idempotency-Key`` the failed call sent, set only when the run may still be
        going: the client timed out waiting for it, or the API answered 409
        ``idempotency_key_in_flight``. Call again with this value as ``idempotency_key=``
        once the run has finished to collect its stored result instead of running it twice.
        ``None`` for every other failure."""

    def __str__(self) -> str:
        return (
            f"{self.message} (status={self.status} code={self.code} request_id={self.request_id})"
        )

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self})"


class NotFoundError(HiroError):
    """404 — the resource does not exist for this credential."""


class RateLimitError(HiroError):
    """429 — slow down; honour ``Retry-After``."""


class AuthError(HiroError):
    """401/403 — the credential is missing, wrong, or not permitted."""


class ValidationError(HiroError):
    """422 — the request body does not match the endpoint's schema."""


class PaymentRequiredError(HiroError):
    """402 — the workspace's budget or credit balance is exhausted."""


BAD_REQUEST_STATUS = 422
BAD_REQUEST_CODE = "bad_request"
"""What the API answers for the mistakes the SDK is able to catch first.

Both pre-flight errors below carry it so that code already handling the server's
refusal handles the local one unchanged.
"""


class IsolationError(ValidationError):
    """Raised before the request when an isolated agent was given no end user.

    The API answers 422 for the same mistake, so this carries that status and derives
    from :class:`ValidationError`: code already handling the server's refusal handles
    this one unchanged, and the failure surfaces where the bug is rather than after
    the run has written to the wrong partition.
    """

    def __init__(self, message: str) -> None:
        super().__init__(BAD_REQUEST_STATUS, BAD_REQUEST_CODE, message)


class AgentIdError(ValidationError):
    """Raised before the request when an agent was addressed by something not an id.

    The API refuses the same value, but names ``X-Hiro-Agent-Id`` doing so — a header
    the caller never wrote and has no way to act on. Raising here puts the failure on
    the line that named the agent and lets the message talk about the argument instead.
    """

    def __init__(self, message: str) -> None:
        super().__init__(BAD_REQUEST_STATUS, BAD_REQUEST_CODE, message)


class StreamNotStartedError(ValidationError):
    """Raised by ``stream.stop()`` before the stream's ``status`` frame has been read.

    The run id a stop is addressed by arrives on that frame, so there is nothing to stop
    until at least one event has been pulled from the stream.
    """

    def __init__(self, message: str) -> None:
        super().__init__(BAD_REQUEST_STATUS, BAD_REQUEST_CODE, message)


BY_STATUS: dict[int, type[HiroError]] = {
    401: AuthError,
    402: PaymentRequiredError,
    403: AuthError,
    404: NotFoundError,
    422: ValidationError,
    429: RateLimitError,
}


def _lowercased(headers: ResponseHeaders | None) -> dict[str, str]:
    return {name.lower(): value for name, value in (headers or {}).items()}


def request_id_of(headers: ResponseHeaders | None) -> str | None:
    """The response's own id, under either spelling, or ``None`` when it sent neither."""
    found = _lowercased(headers)
    return next((found[name] for name in REQUEST_ID_HEADERS if name in found), None)


def _float_or_none(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def retry_after_of(headers: ResponseHeaders | None, details: Details | None) -> float | None:
    """How long the API asked the caller to wait, from the header or the envelope.

    ``ConcurrencyLimitError`` reports it both ways; a plan-level 429 may report only one.
    """
    header = _float_or_none(_lowercased(headers).get(RETRY_AFTER_HEADER))
    return header if header is not None else _float_or_none((details or {}).get(RETRY_AFTER_DETAIL))


def error_from_response(
    status: int,
    body: Any,
    headers: ResponseHeaders | None = None,
    idempotency_key: str | None = None,
) -> HiroError:
    """Map a status, body and response headers onto the narrowest error type available."""
    envelope = body.get(ERROR_FIELD) if isinstance(body, dict) else None
    fields: Details = envelope if isinstance(envelope, dict) else {}
    given = fields.get(DETAILS_FIELD)
    details = given if isinstance(given, dict) else None
    return BY_STATUS.get(status, HiroError)(
        status,
        str(fields.get(CODE_FIELD) or DEFAULT_ERROR_CODE),
        str(fields.get(MESSAGE_FIELD) or f"Request failed with status {status}"),
        details=details,
        request_id=request_id_of(headers),
        retry_after=retry_after_of(headers, details),
        idempotency_key=idempotency_key,
    )
