"""The one request path: auth, retries, and errors that keep the API's message."""

from __future__ import annotations

from uuid import UUID

import httpx
import pytest
import respx

from hiro_ai.constants import IDEMPOTENCY_HEADER, INVOKE_PATH, RESUME_PATH, WAND_PATH
from hiro_ai.errors import (
    AuthError,
    HiroError,
    NotFoundError,
    PaymentRequiredError,
    RateLimitError,
    ValidationError,
)
from hiro_ai.http import ClientConfig, RequestSpec, arequest, is_replayable, request

CONFIG = ClientConfig(api_key="k", base_url="https://api.test", retry_delay_s=0)
AGENTS = RequestSpec("/v1/agents")
ROWS_PATH = "/v1/agents/a_1/tables/tbl_1/rows"


@respx.mock
def test_sends_the_bearer_token() -> None:
    route = respx.get("https://api.test/v1/agents").mock(
        return_value=httpx.Response(200, json={"ok": True})
    )
    request(AGENTS, CONFIG)
    assert route.calls[0].request.headers["authorization"] == "Bearer k"


@respx.mock
def test_retries_a_429_then_succeeds() -> None:
    respx.get("https://api.test/v1/agents").mock(
        side_effect=[httpx.Response(429), httpx.Response(200, json={"ok": True})]
    )
    assert request(AGENTS, CONFIG) == {"ok": True}


@respx.mock
def test_keeps_the_apis_teaching_message() -> None:
    respx.get("https://api.test/v1/agents").mock(
        return_value=httpx.Response(
            429, json={"error": {"code": "rate_limited", "message": "Slow down."}}
        )
    )
    with pytest.raises(RateLimitError) as caught:
        request(AGENTS, CONFIG)
    assert caught.value.message == "Slow down."
    assert str(caught.value).startswith("Slow down.")
    assert caught.value.status == 429
    assert caught.value.code == "rate_limited"


@pytest.mark.parametrize(
    ("status", "expected"),
    [
        (401, AuthError),
        (402, PaymentRequiredError),
        (403, AuthError),
        (404, NotFoundError),
        (422, ValidationError),
        (429, RateLimitError),
        (418, HiroError),
    ],
)
@respx.mock
def test_maps_each_status_to_its_narrowest_error(status: int, expected: type[HiroError]) -> None:
    respx.get("https://api.test/v1/agents").mock(return_value=httpx.Response(status))
    with pytest.raises(expected):
        request(AGENTS, ClientConfig(api_key="k", base_url="https://api.test", retry_delay_s=0))


@respx.mock
def test_falls_back_to_a_status_message_when_the_body_is_not_an_envelope() -> None:
    respx.get("https://api.test/v1/agents").mock(return_value=httpx.Response(404, text="nope"))
    with pytest.raises(NotFoundError) as caught:
        request(AGENTS, CONFIG)
    assert caught.value.message == "Request failed with status 404"


@respx.mock
def test_a_204_returns_none_rather_than_parsing_an_empty_body() -> None:
    respx.delete("https://api.test/v1/agents/a").mock(return_value=httpx.Response(204))
    assert request(RequestSpec("/v1/agents/a", method="DELETE"), CONFIG) is None


def test_a_write_with_no_idempotency_key_is_not_replayable() -> None:
    """The guard itself: without a key, re-sending a write duplicates the charge."""
    assert is_replayable("POST", INVOKE_PATH, {}) is False
    assert is_replayable("PATCH", INVOKE_PATH, {}) is False
    assert is_replayable("POST", INVOKE_PATH, {IDEMPOTENCY_HEADER: "key_1"}) is True
    assert is_replayable("get", ROWS_PATH, {}) is True


@pytest.mark.parametrize("path", [RESUME_PATH, ROWS_PATH, WAND_PATH])
def test_a_keyed_write_the_api_does_not_deduplicate_is_still_not_replayable(path: str) -> None:
    """C1: only ``/agent/invoke`` and ``/documents/extract`` read the header at all."""
    assert is_replayable("POST", path, {IDEMPOTENCY_HEADER: "key_1"}) is False


def test_the_allowlist_is_keyed_on_the_route_not_the_query_string() -> None:
    keyed = {IDEMPOTENCY_HEADER: "key_1"}
    assert is_replayable("POST", f"{INVOKE_PATH}?trace=1", keyed) is True


@respx.mock
@pytest.mark.parametrize("path", [RESUME_PATH, ROWS_PATH, WAND_PATH])
def test_a_transient_failure_never_re_runs_a_write_the_api_cannot_deduplicate(path: str) -> None:
    """A 503 then a 200 on ``/resume`` used to bill the HITL turn twice."""
    route = respx.post(f"https://api.test{path}").mock(
        side_effect=[httpx.Response(503), httpx.Response(200, json={"ok": True})]
    )
    with pytest.raises(HiroError):
        request(RequestSpec(path, method="POST", json={}), CONFIG)
    assert route.call_count == 1


@respx.mock
def test_a_write_the_api_discards_the_key_on_is_not_stamped_with_one() -> None:
    route = respx.post(f"https://api.test{RESUME_PATH}").mock(
        return_value=httpx.Response(200, json={"ok": True})
    )
    request(RequestSpec(RESUME_PATH, method="POST", json={}), CONFIG)
    assert IDEMPOTENCY_HEADER.lower() not in route.calls[0].request.headers


@respx.mock
def test_a_caller_supplied_key_in_another_casing_does_not_double_the_header() -> None:
    """M18: two spellings are joined on the wire, so neither matches on replay."""
    route = respx.post(f"https://api.test{INVOKE_PATH}").mock(
        return_value=httpx.Response(200, json={"ok": True})
    )
    spec = RequestSpec(
        INVOKE_PATH, method="POST", json={}, headers={IDEMPOTENCY_HEADER.lower(): "mine"}
    )
    request(spec, CONFIG)
    sent = route.calls[0].request.headers
    assert sent[IDEMPOTENCY_HEADER] == "mine"
    assert len(sent.get_list(IDEMPOTENCY_HEADER.lower())) == 1


@respx.mock
def test_a_post_carrying_an_idempotency_key_is_retried() -> None:
    respx.post("https://api.test/v1/agent/invoke").mock(
        side_effect=[httpx.Response(429), httpx.Response(200, json={"ok": True})]
    )
    spec = RequestSpec(
        "/v1/agent/invoke", method="POST", json={}, headers={IDEMPOTENCY_HEADER: "key_1"}
    )
    assert request(spec, CONFIG) == {"ok": True}


@respx.mock
def test_a_write_is_stamped_with_a_generated_key() -> None:
    route = respx.post("https://api.test/v1/agent/invoke").mock(
        return_value=httpx.Response(200, json={"ok": True})
    )
    request(RequestSpec("/v1/agent/invoke", method="POST", json={}), CONFIG)
    assert UUID(route.calls[0].request.headers[IDEMPOTENCY_HEADER])


@respx.mock
def test_a_read_carries_no_idempotency_key() -> None:
    route = respx.get("https://api.test/v1/agents").mock(
        return_value=httpx.Response(200, json={"ok": True})
    )
    request(AGENTS, CONFIG)
    assert IDEMPOTENCY_HEADER.lower() not in route.calls[0].request.headers


@respx.mock
def test_every_retry_of_one_call_carries_the_same_key() -> None:
    """A fresh key per attempt would make each retry a new logical request."""
    route = respx.post("https://api.test/v1/agent/invoke").mock(
        side_effect=[
            httpx.Response(503),
            httpx.Response(503),
            httpx.Response(200, json={"ok": True}),
        ]
    )
    request(RequestSpec("/v1/agent/invoke", method="POST", json={}), CONFIG)
    keys = {call.request.headers[IDEMPOTENCY_HEADER] for call in route.calls}
    assert route.call_count == 3
    assert len(keys) == 1


@respx.mock
def test_a_caller_supplied_key_is_preserved() -> None:
    route = respx.post("https://api.test/v1/agent/invoke").mock(
        return_value=httpx.Response(200, json={"ok": True})
    )
    spec = RequestSpec(
        "/v1/agent/invoke", method="POST", json={}, headers={IDEMPOTENCY_HEADER: "mine"}
    )
    request(spec, CONFIG)
    assert route.calls[0].request.headers[IDEMPOTENCY_HEADER] == "mine"


@respx.mock
async def test_the_async_path_stamps_the_same_key_on_every_retry() -> None:
    route = respx.post("https://api.test/v1/agent/invoke").mock(
        side_effect=[httpx.Response(503), httpx.Response(200, json={"ok": True})]
    )
    await arequest(RequestSpec("/v1/agent/invoke", method="POST", json={}), CONFIG)
    assert len({call.request.headers[IDEMPOTENCY_HEADER] for call in route.calls}) == 1


@respx.mock
def test_gives_up_after_the_retry_budget() -> None:
    route = respx.get("https://api.test/v1/agents").mock(return_value=httpx.Response(503))
    with pytest.raises(HiroError):
        request(AGENTS, ClientConfig(api_key="k", base_url="https://api.test", retry_delay_s=0))
    assert route.call_count == 4


@respx.mock
def test_trims_a_trailing_slash_from_the_base_url() -> None:
    route = respx.get("https://api.test/v1/agents").mock(return_value=httpx.Response(200, json={}))
    request(AGENTS, ClientConfig(api_key="k", base_url="https://api.test/", retry_delay_s=0))
    assert route.called


@respx.mock
async def test_the_async_path_behaves_the_same() -> None:
    respx.get("https://api.test/v1/agents").mock(
        side_effect=[httpx.Response(429), httpx.Response(200, json={"ok": True})]
    )
    assert await arequest(AGENTS, CONFIG) == {"ok": True}


@respx.mock
async def test_the_async_path_raises_the_same_typed_error() -> None:
    respx.get("https://api.test/v1/agents").mock(
        return_value=httpx.Response(404, json={"error": {"code": "not_found", "message": "Gone."}})
    )
    with pytest.raises(NotFoundError) as caught:
        await arequest(AGENTS, CONFIG)
    assert caught.value.message == "Gone."
