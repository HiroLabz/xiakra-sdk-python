"""The API key is held, sent and never printed."""

from __future__ import annotations

from dataclasses import replace

import httpx
import pytest
import respx

from hiro_ai.client import AsyncClient, Client
from hiro_ai.errors import NotFoundError

SENTINEL = "sk_test_SENTINEL_12345"
BASE_URL = "https://api.test"
AGENT_ID = "3f1a6c22-0000-4000-8000-000000000001"


def _client() -> Client:
    return Client(api_key=SENTINEL, base_url=BASE_URL, retry_delay_s=0, max_retries=0)


def test_the_key_is_in_no_printed_form_of_the_client() -> None:
    client = _client()
    handle = client.agent(AGENT_ID)
    for subject in (client, client.config, vars(client), handle):
        assert SENTINEL not in repr(subject)
        assert SENTINEL not in str(subject)
    assert SENTINEL not in repr(vars(client.config))


def test_the_key_is_in_no_printed_form_of_the_async_client() -> None:
    client = AsyncClient(api_key=SENTINEL, base_url=BASE_URL)
    assert SENTINEL not in repr(client)
    assert SENTINEL not in repr(client.config)
    assert SENTINEL not in repr(vars(client))


def test_the_config_still_holds_the_key_and_can_be_copied() -> None:
    config = _client().config
    assert config.api_key == SENTINEL
    copied = replace(config, product="acme")
    assert copied.api_key == SENTINEL
    assert SENTINEL not in repr(copied)


@respx.mock
def test_a_request_still_sends_the_key_as_a_bearer_token() -> None:
    route = respx.get(f"{BASE_URL}/v1/agents").mock(return_value=httpx.Response(200, json={}))
    _client().raw.get("/v1/agents")
    assert route.calls.last.request.headers["authorization"] == f"Bearer {SENTINEL}"


@respx.mock
def test_a_failed_call_keeps_the_key_out_of_its_error() -> None:
    respx.get(f"{BASE_URL}/v1/agents").mock(
        return_value=httpx.Response(404, json={"error": {"code": "not_found", "message": "Gone."}})
    )
    with pytest.raises(NotFoundError) as caught:
        _client().raw.get("/v1/agents")
    assert SENTINEL not in str(caught.value)
    assert SENTINEL not in repr(caught.value)
