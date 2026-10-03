"""What a raised error carries: the API's message, its details, and the request id."""

from __future__ import annotations

import httpx
import pytest
import respx

from hiro_ai.errors import RateLimitError, ValidationError, error_from_response, request_id_of
from hiro_ai.http import ClientConfig, RequestSpec, request

BASE_URL = "https://api.test"
AGENTS_URL = f"{BASE_URL}/v1/agents"
AGENTS = RequestSpec("/v1/agents")
CONFIG = ClientConfig(api_key="k", base_url=BASE_URL, retry_delay_s=0)
REQUEST_ID = "req_01HZY"

VALIDATION_BODY = {
    "error": {
        "code": "validation_error",
        "message": "Request validation failed.",
        "details": {"errors": [{"loc": ["body", "message"], "msg": "Field required"}]},
    }
}


@respx.mock
def test_a_422_names_the_field_the_caller_got_wrong() -> None:
    """Without ``details`` the caller sees "Request validation failed." and nothing else."""
    respx.get(AGENTS_URL).mock(return_value=httpx.Response(422, json=VALIDATION_BODY))

    with pytest.raises(ValidationError) as caught:
        request(AGENTS, CONFIG)

    assert caught.value.details is not None
    assert caught.value.details["errors"][0]["loc"] == ["body", "message"]


@respx.mock
def test_the_request_id_travels_from_the_response_header_onto_the_error() -> None:
    respx.get(AGENTS_URL).mock(
        return_value=httpx.Response(
            422, json=VALIDATION_BODY, headers={"x-request-id": REQUEST_ID}
        )
    )

    with pytest.raises(ValidationError) as caught:
        request(AGENTS, CONFIG)

    assert caught.value.request_id == REQUEST_ID


@respx.mock
def test_the_request_id_is_none_when_the_api_sends_no_such_header() -> None:
    """An older API version sends none, and the SDK must degrade rather than raise."""
    respx.get(AGENTS_URL).mock(return_value=httpx.Response(422, json=VALIDATION_BODY))

    with pytest.raises(ValidationError) as caught:
        request(AGENTS, CONFIG)

    assert caught.value.request_id is None


@pytest.mark.parametrize("name", ["x-request-id", "X-Request-Id", "request-id"])
def test_the_request_id_is_read_under_either_spelling_and_any_casing(name: str) -> None:
    assert request_id_of({name: REQUEST_ID}) == REQUEST_ID


def test_no_headers_at_all_yields_no_request_id() -> None:
    assert request_id_of(None) is None


@respx.mock
def test_a_429_carries_the_retry_after_the_server_asked_for() -> None:
    respx.get(AGENTS_URL).mock(
        return_value=httpx.Response(
            429,
            json={"error": {"code": "rate_limit_exceeded", "message": "Slow down."}},
            headers={"retry-after": "12"},
        )
    )

    once = ClientConfig(api_key="k", base_url=BASE_URL, retry_delay_s=0, max_retries=0)
    with pytest.raises(RateLimitError) as caught:
        request(AGENTS, once)

    assert caught.value.retry_after == 12.0


def test_a_concurrency_limit_reports_its_wait_from_the_envelope_alone() -> None:
    """``ConcurrencyLimitError`` puts ``retry_after_seconds`` in ``details`` too."""
    body = {
        "error": {
            "code": "concurrency_limit_exceeded",
            "message": "Too many runs in flight.",
            "details": {"retry_after_seconds": 5},
        }
    }
    assert error_from_response(429, body).retry_after == 5.0


def test_the_printed_error_is_what_the_support_ticket_needs() -> None:
    error = error_from_response(422, VALIDATION_BODY, {"x-request-id": REQUEST_ID})
    printed = str(error)

    assert printed.startswith("Request validation failed.")
    assert "status=422" in printed
    assert "code=validation_error" in printed
    assert REQUEST_ID in printed
    assert repr(error) == f"ValidationError({printed})"


def test_a_body_that_is_not_an_envelope_still_yields_a_usable_error() -> None:
    error = error_from_response(500, "gateway exploded")

    assert error.details is None
    assert error.retry_after is None
    assert error.message == "Request failed with status 500"
