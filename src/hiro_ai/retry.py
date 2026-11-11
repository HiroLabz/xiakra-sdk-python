"""When another attempt is owed, and how long to wait before it.

The wait is *full jitter* — a uniform draw from ``[0, computed backoff]``, per AWS's
"Exponential Backoff and Jitter". A deterministic doubling has every client that saw
the same outage retry in the same millisecond, so a recovering server is knocked over
by the herd it just dropped. A server that sent ``Retry-After`` is obeyed verbatim
instead: it knows when it will be ready and the SDK does not.

The draw is a plain function on :attr:`~hiro_ai.config.ClientConfig.jitter`, so a test
injects :func:`no_jitter` and asserts on the exact ceilings, or seeds the shared
generator with :func:`seed_jitter` and gets a reproducible sequence.
"""

from __future__ import annotations

import random
from collections.abc import Callable

import httpx

from hiro_ai.constants import MAX_RETRY_DELAY_S, RETRYABLE_STATUSES

type Jitter = Callable[[float], float]
"""Turns a computed backoff into the delay actually slept."""

TIMED_OUT_AFTER_SENDING = (httpx.ReadTimeout, httpx.WriteTimeout)
"""Timeouts that fire once the request is on the wire, so the server may still be running it."""

BACKOFF_FACTOR = 2
MIN_DELAY_S = 0.0

_RANDOM = random.Random()


def full_jitter(ceiling: float) -> float:
    """A uniform draw from ``[0, ceiling]`` — the default, and the one that spreads a herd."""
    return _RANDOM.uniform(MIN_DELAY_S, ceiling)


def no_jitter(ceiling: float) -> float:
    """The whole computed backoff, undisturbed; for tests and deterministic callers."""
    return ceiling


def seed_jitter(seed: int) -> None:
    """Make :func:`full_jitter` reproducible for a test or a repro script."""
    _RANDOM.seed(seed)


def _capped(seconds: float) -> float:
    return min(max(seconds, MIN_DELAY_S), MAX_RETRY_DELAY_S)


def backoff(attempt: int, base: float, jitter: Jitter) -> float:
    """The delay before the next attempt: exponential, jittered, then capped."""
    return _capped(jitter(_capped(base * (BACKOFF_FACTOR**attempt))))


def retry_after_seconds(header: str | None) -> float | None:
    """The server's own instruction, or ``None`` when it sent nothing meaningful."""
    if header is None:
        return None
    try:
        return _capped(float(header))
    except ValueError:
        return None


def status_delay(header: str | None, attempt: int, base: float, jitter: Jitter) -> float:
    """How long to wait after a retryable status; ``Retry-After`` wins over backoff."""
    instructed = retry_after_seconds(header)
    return instructed if instructed is not None else backoff(attempt, base, jitter)


def retryable_status(status: int, attempt: int, max_retries: int, safe: bool) -> bool:
    """Whether a failed response earns another attempt."""
    return safe and status in RETRYABLE_STATUSES and attempt < max_retries


def retryable_transport(
    attempt: int,
    max_retries: int,
    safe: bool,
    error: Exception | None = None,
    keyed: bool = False,
) -> bool:
    """Whether a connect reset, DNS blip or connect timeout earns another attempt.

    Gated on the same ``safe`` flag as a status retry, and for a sharper reason: a
    transport error says nothing about whether the request reached the server. A POST
    that was executed and then lost its response looks identical to one that never
    arrived, so replaying a write outside the idempotency allowlist bills it twice.

    A read or write timeout on a keyed write is never replayed either: the run is most
    likely still executing, so the replay could only be refused with a 409. The caller
    gets the key on the error instead and collects the result once the run has finished.
    """
    if keyed and isinstance(error, TIMED_OUT_AFTER_SENDING):
        return False
    return safe and attempt < max_retries
