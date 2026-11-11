"""A run that outlives the client timeout is not replayed into a 409; the caller gets its key."""

from __future__ import annotations

from typing import Any

import httpx
import pytest
import respx

from hiro_ai.agent import Agent, AgentIdentity, AsyncAgent
from hiro_ai.constants import IDEMPOTENCY_HEADER
from hiro_ai.errors import HiroError
from hiro_ai.http import ClientConfig, RequestSpec, request

AGENT_ID = "3f1a6c22-0000-4000-8000-000000000001"
BASE_URL = "https://api.test"
CONFIG = ClientConfig(api_key="k", base_url=BASE_URL, product="hiro-console", retry_delay_s=0)
IDENTITY = AgentIdentity(id=AGENT_ID, slug="support-bot", name="Support Agent")
INVOKE_URL = f"{BASE_URL}/v1/agent/invoke"
KEY = IDEMPOTENCY_HEADER.lower()
IN_FLIGHT = {
    "error": {"code": "idempotency_key_in_flight", "message": "Still running.", "details": None}
}


def agent() -> Agent[Any]:
    return Agent(IDENTITY, CONFIG)


@respx.mock
def test_a_read_timeout_is_not_retried_and_carries_the_key() -> None:
    route = respx.post(INVOKE_URL).mock(side_effect=httpx.ReadTimeout("slow"))
    with pytest.raises(HiroError) as caught:
        agent().ask("hi")
    assert route.call_count == 1
    sent_key = route.calls[0].request.headers[KEY]
    assert caught.value.idempotency_key == sent_key
    assert sent_key in str(caught.value)


@respx.mock
def test_calling_again_with_the_key_sends_the_same_header() -> None:
    route = respx.post(INVOKE_URL).mock(
        side_effect=[httpx.ReadTimeout("slow"), httpx.Response(200, json={"output": "done"})]
    )
    with pytest.raises(HiroError) as caught:
        agent().ask("hi")
    agent().ask("hi", idempotency_key=caught.value.idempotency_key)
    assert route.calls[1].request.headers[KEY] == route.calls[0].request.headers[KEY]


@respx.mock
def test_a_connect_timeout_is_still_retried_with_one_key() -> None:
    route = respx.post(INVOKE_URL).mock(
        side_effect=[httpx.ConnectTimeout("no"), httpx.Response(200, json={})]
    )
    agent().ask("hi")
    assert route.call_count == 2
    assert route.calls[0].request.headers[KEY] == route.calls[1].request.headers[KEY]


@respx.mock
def test_an_in_flight_409_carries_the_key_that_was_sent() -> None:
    route = respx.post(INVOKE_URL).mock(return_value=httpx.Response(409, json=IN_FLIGHT))
    with pytest.raises(HiroError) as caught:
        agent().ask("hi", idempotency_key="mine")
    assert route.call_count == 1
    assert (caught.value.status, caught.value.idempotency_key) == (409, "mine")


@respx.mock
def test_other_failures_carry_no_key() -> None:
    respx.post(INVOKE_URL).mock(return_value=httpx.Response(422, json={"error": {"code": "x"}}))
    with pytest.raises(HiroError) as caught:
        agent().ask("hi")
    assert caught.value.idempotency_key is None


@respx.mock
def test_a_read_timeout_on_a_get_is_still_retried() -> None:
    route = respx.get(f"{BASE_URL}/v1/agents").mock(
        side_effect=[httpx.ReadTimeout("slow"), httpx.Response(200, json={"data": []})]
    )
    request(RequestSpec("/v1/agents"), CONFIG)
    assert route.call_count == 2


@respx.mock
async def test_async_read_timeout_is_not_retried_and_carries_the_key() -> None:
    route = respx.post(INVOKE_URL).mock(side_effect=httpx.ReadTimeout("slow"))
    with pytest.raises(HiroError) as caught:
        await AsyncAgent(IDENTITY, CONFIG).ask("hi")
    assert route.call_count == 1
    assert caught.value.idempotency_key == route.calls[0].request.headers[KEY]
