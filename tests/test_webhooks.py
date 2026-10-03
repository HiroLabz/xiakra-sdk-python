"""Webhook verification: forged, replayed and mutated deliveries must all fail."""

from __future__ import annotations

import hashlib
import hmac
import json
import time

import pytest

from hiro_ai.webhooks import SignatureVerificationError, construct_event

SECRET = "whsec_test"
PAYLOAD = json.dumps({"id": "evt_1", "event_type": "agent.run.completed"})


def sign(timestamp: str, payload: str, secret: str = SECRET) -> str:
    digest = hmac.new(
        secret.encode(), f"{timestamp}.{payload}".encode(), hashlib.sha256
    ).hexdigest()
    return f"sha256={digest}"


def test_returns_the_event_when_the_signature_matches():
    timestamp = str(int(time.time()))
    event = construct_event(PAYLOAD, sign(timestamp, PAYLOAD), timestamp, SECRET)
    assert event["id"] == "evt_1"


def test_rejects_a_forged_signature():
    timestamp = str(int(time.time()))
    with pytest.raises(SignatureVerificationError):
        construct_event(PAYLOAD, sign(timestamp, PAYLOAD, "wrong"), timestamp, SECRET)


def test_rejects_a_replayed_delivery():
    stale = str(int(time.time()) - 3600)
    with pytest.raises(SignatureVerificationError, match="timestamp"):
        construct_event(PAYLOAD, sign(stale, PAYLOAD), stale, SECRET)


def test_rejects_a_mutated_payload():
    timestamp = str(int(time.time()))
    signature = sign(timestamp, PAYLOAD)
    with pytest.raises(SignatureVerificationError):
        construct_event(PAYLOAD.replace("evt_1", "evt_2"), signature, timestamp, SECRET)


def test_rejects_a_non_numeric_timestamp():
    with pytest.raises(SignatureVerificationError, match="number"):
        construct_event(PAYLOAD, sign("x", PAYLOAD), "x", SECRET)


def test_a_custom_tolerance_admits_an_older_delivery():
    stale = str(int(time.time()) - 600)
    event = construct_event(PAYLOAD, sign(stale, PAYLOAD), stale, SECRET, tolerance_s=1200)
    assert event["id"] == "evt_1"


@pytest.mark.parametrize("secret", ["", "   "])
def test_a_blank_secret_never_verifies_a_zero_key_forgery(secret: str):
    """C2: ``HIRO_WEBHOOK_SECRET`` unmapped reads as ``""``, and a zero-key HMAC is legal.

    The signing scheme is public, so anyone can mint the digest below — verification
    has to refuse the blank key rather than compare against it.
    """
    timestamp = str(int(time.time()))
    forged = sign(timestamp, PAYLOAD, "")
    with pytest.raises(SignatureVerificationError, match="secret"):
        construct_event(PAYLOAD, forged, timestamp, secret)


@pytest.mark.parametrize("signature", ["", "   ", None])
def test_a_delivery_with_no_signature_header_is_a_verification_failure(signature: str):
    """I12: a receiver catching only ``SignatureVerificationError`` must not 500."""
    timestamp = str(int(time.time()))
    with pytest.raises(SignatureVerificationError):
        construct_event(PAYLOAD, signature, timestamp, SECRET)


@pytest.mark.parametrize("timestamp", ["", "   ", None])
def test_a_delivery_with_no_timestamp_header_is_a_verification_failure(timestamp: str):
    with pytest.raises(SignatureVerificationError):
        construct_event(PAYLOAD, sign("1", PAYLOAD), timestamp, SECRET)


def test_a_non_ascii_signature_is_refused_rather_than_raising_type_error():
    """``compare_digest`` raises ``TypeError`` on non-ASCII — attacker-controlled input."""
    timestamp = str(int(time.time()))
    with pytest.raises(SignatureVerificationError, match="does not match"):
        construct_event(PAYLOAD, "sha256=café", timestamp, SECRET)
