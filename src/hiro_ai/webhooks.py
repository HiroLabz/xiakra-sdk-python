"""Verify a Hiro webhook delivery.

Ships in the SDK on purpose: signing without shipping verification leaves every
integrator to hand-roll the comparison, and the two mistakes they make — a
non-constant-time compare, and skipping the timestamp check — are the two that
turn a signed webhook back into an unsigned one.
"""

from __future__ import annotations

import hmac
import json
import time
from typing import Any

from hiro_ai.constants import (
    SIGNATURE_ALGORITHM,
    SIGNATURE_PREFIX,
    SIGNED_PAYLOAD_SEPARATOR,
    WEBHOOK_TOLERANCE_S,
)

BLANK_SECRET_MESSAGE = (
    "No webhook signing secret. Verification was asked to trust an empty key, which "
    "every forged delivery would pass — set the endpoint's signing secret in this "
    "environment before verifying."
)
BLANK_SIGNATURE_MESSAGE = (
    "The delivery carries no signature header. An unsigned request is never a Hiro "
    "webhook; reject it with a 400 rather than processing it."
)
MISSING_TIMESTAMP_MESSAGE = (
    "The delivery carries no timestamp header, so its age cannot be checked."
)
NOT_A_NUMBER_MESSAGE = "Webhook timestamp is not a number."
MISMATCH_MESSAGE = (
    "Webhook signature does not match. Check you are using this endpoint's own "
    "signing secret and verifying the raw request body, not a re-serialised object."
)


class SignatureVerificationError(Exception):
    """The delivery is forged, replayed, or was mutated after signing."""


def _assert_verifiable(signature: str, secret: str) -> None:
    """Refuse a blank secret rather than signing with a zero-length key.

    ``HIRO_WEBHOOK_SECRET`` unset in one environment reads as ``""``, and HMAC over an
    empty key is perfectly legal — so every forged delivery would verify, because the
    signing scheme is public and anyone can compute a zero-key digest.
    """
    if not isinstance(secret, str) or not secret.strip():
        raise SignatureVerificationError(BLANK_SECRET_MESSAGE)
    if not isinstance(signature, str) or not signature.strip():
        raise SignatureVerificationError(BLANK_SIGNATURE_MESSAGE)


def _sent_at(timestamp: str) -> int:
    """The delivery's own clock reading, or a refusal a receiver can answer 400 with."""
    if not isinstance(timestamp, str) or not timestamp.strip():
        raise SignatureVerificationError(MISSING_TIMESTAMP_MESSAGE)
    try:
        return int(timestamp)
    except ValueError as exc:
        raise SignatureVerificationError(NOT_A_NUMBER_MESSAGE) from exc


def _matches(expected: str, signature: str) -> bool:
    """Constant-time compare that survives an attacker-chosen signature header.

    ``compare_digest`` raises ``TypeError`` on a non-ASCII string, which a receiver
    catching :class:`SignatureVerificationError` would answer 500 to — on demand.
    """
    try:
        return hmac.compare_digest(expected, signature)
    except TypeError:
        return False


def construct_event(
    payload: str,
    signature: str,
    timestamp: str,
    secret: str,
    tolerance_s: int = WEBHOOK_TOLERANCE_S,
) -> Any:
    """Return the parsed event, or raise if it cannot be trusted."""
    _assert_verifiable(signature, secret)
    sent = _sent_at(timestamp)

    age = abs(int(time.time()) - sent)
    if age > tolerance_s:
        raise SignatureVerificationError(
            f"Webhook timestamp is {age}s old, outside the {tolerance_s}s tolerance. "
            "This is either a replayed delivery or a clock skew problem."
        )

    signed = f"{timestamp}{SIGNED_PAYLOAD_SEPARATOR}{payload}".encode()
    digest = hmac.new(secret.encode(), signed, SIGNATURE_ALGORITHM).hexdigest()
    if not _matches(f"{SIGNATURE_PREFIX}{digest}", signature):
        raise SignatureVerificationError(MISMATCH_MESSAGE)
    return json.loads(payload)
