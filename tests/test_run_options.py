"""What a handle says about which agent it is, and which conversation a turn joins.

Both contracts were invisible to the rest of this package: the agent selector is a
header, so a test that only reads request *bodies* cannot see it, and
``new_conversation`` had no SDK surface at all — omitting a conversation id rejoined one
immortal thread forever.
"""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest
import respx

from hiro_ai.agent import Agent, AgentIdentity, AsyncAgent
from hiro_ai.client import AsyncClient, Client
from hiro_ai.constants import AGENT_SELECTOR_HEADER, IDEMPOTENCY_HEADER
from hiro_ai.http import ClientConfig

AGENT_ID = "3f1a6c22-0000-4000-8000-000000000001"
BASE_URL = "https://api.test"
CONFIG = ClientConfig(api_key="k", base_url=BASE_URL, product="hiro-console", retry_delay_s=0)
IDENTITY = AgentIdentity(id=AGENT_ID, slug="support-bot", name="Support Agent")
SELECTOR = AGENT_SELECTOR_HEADER.lower()

INVOKE_URL = f"{BASE_URL}/v1/agent/invoke"
STREAM_URL = f"{BASE_URL}/v1/agent/stream"
WAND_URL = f"{BASE_URL}/v1/wand/generate"
EXTRACT_URL = f"{BASE_URL}/v1/documents/extract"


def agent() -> Agent[Any]:
    return Agent(IDENTITY, CONFIG)


def client() -> Client:
    return Client(api_key="k", base_url=BASE_URL)


def ok(url: str, payload: Any = None) -> respx.Route:
    return respx.post(url).mock(return_value=httpx.Response(200, json=payload or {}))


def sent(route: respx.Route) -> httpx.Request:
    return route.calls[0].request


def body_of(route: respx.Route) -> dict[str, Any]:
    payload: dict[str, Any] = json.loads(sent(route).content.decode())
    return payload


@respx.mock
@pytest.mark.parametrize(
    ("url", "call"),
    [
        (INVOKE_URL, lambda: agent().run("hi")),
        (WAND_URL, lambda: agent().fill("description", "a support agent")),
        (EXTRACT_URL, lambda: agent().knowledge.extract("total: 42", "invoice")),
    ],
)
def test_every_charged_call_through_a_handle_names_its_agent(url: str, call: Any) -> None:
    """The three allowlisted paths, one of which cannot carry a body selector at all."""
    route = ok(url, {"content": "x"})
    call()
    assert sent(route).headers[SELECTOR] == AGENT_ID


@respx.mock
def test_the_control_plane_names_it_too_even_though_the_url_already_does() -> None:
    route = respx.get(f"{BASE_URL}/v1/agents/{AGENT_ID}").mock(
        return_value=httpx.Response(200, json={"id": AGENT_ID})
    )
    agent().config()
    assert route.calls[0].request.headers[SELECTOR] == AGENT_ID


@respx.mock
def test_a_stream_carries_the_selector_the_body_already_agrees_with() -> None:
    route = respx.post(STREAM_URL).mock(
        return_value=httpx.Response(200, content=b"event: done\r\ndata: {}\r\n\r\n")
    )
    list(agent().stream("hi"))
    assert sent(route).headers[SELECTOR] == AGENT_ID


@respx.mock
@pytest.mark.parametrize(
    ("url", "call"),
    [
        (EXTRACT_URL, lambda: client().documents.extract("total: 42", "invoice")),
        (f"{BASE_URL}/v1/ingest", lambda: client().memory.ingest({"items": []})),
    ],
)
def test_a_workspace_call_names_no_agent_because_it_has_none(url: str, call: Any) -> None:
    """The same extract route, reached without a handle, must stay unattributed."""
    route = ok(url)
    call()
    assert SELECTOR not in sent(route).headers


@respx.mock
def test_a_caller_supplied_header_survives_beside_the_selector() -> None:
    route = ok(INVOKE_URL)
    Client(api_key="k", base_url=BASE_URL, headers={"X-Trace": "t_1"}).agent(AGENT_ID).run("hi")
    assert sent(route).headers["x-trace"] == "t_1"
    assert sent(route).headers[SELECTOR] == AGENT_ID


@respx.mock
def test_a_new_conversation_is_asked_for_on_the_body() -> None:
    route = ok(INVOKE_URL)
    agent().run("hi", new_conversation=True)
    assert body_of(route)["new_conversation"] is True


@respx.mock
def test_an_ordinary_turn_asks_for_nothing_so_an_older_api_still_answers() -> None:
    route = ok(INVOKE_URL)
    agent().run("hi")
    assert "new_conversation" not in body_of(route)


@respx.mock
def test_a_run_that_must_not_be_kept_says_so_on_the_body() -> None:
    route = ok(INVOKE_URL)
    agent().run("hi", store=False)
    assert body_of(route)["store"] is False


@respx.mock
def test_a_run_that_must_not_be_kept_sends_no_automatic_idempotency_key() -> None:
    """ClickUp 14ze67xd8mh: the API refuses a key beside ``store: false`` with a 422."""
    route = ok(INVOKE_URL)
    agent().run("hi", store=False)
    assert IDEMPOTENCY_HEADER.lower() not in route.calls[0].request.headers


@respx.mock
def test_an_ordinary_turn_still_gets_an_automatic_idempotency_key() -> None:
    route = ok(INVOKE_URL)
    agent().run("hi")
    assert route.calls[0].request.headers[IDEMPOTENCY_HEADER]


@respx.mock
def test_a_key_the_caller_passes_with_store_false_is_still_sent_for_the_api_to_refuse() -> None:
    route = ok(INVOKE_URL)
    agent().run("hi", store=False, idempotency_key="mine")
    assert route.calls[0].request.headers[IDEMPOTENCY_HEADER] == "mine"


@respx.mock
def test_an_ordinary_turn_leaves_store_to_the_api_default() -> None:
    route = ok(INVOKE_URL)
    agent().run("hi")
    assert "store" not in body_of(route)


@respx.mock
def test_the_session_reaches_the_field_conversation_resolution_reads() -> None:
    route = ok(INVOKE_URL)
    agent().run("hi", session="sess_1")
    assert body_of(route)["session_id"] == "sess_1"


@respx.mock
async def test_the_async_handle_sends_the_same_selector_and_option() -> None:
    route = ok(INVOKE_URL)
    await AsyncAgent(IDENTITY, CONFIG).run("hi", new_conversation=True)
    assert sent(route).headers[SELECTOR] == AGENT_ID
    assert body_of(route)["new_conversation"] is True


@respx.mock
async def test_the_async_workspace_stays_agentless() -> None:
    route = ok(f"{BASE_URL}/v1/ingest")
    async with AsyncClient(api_key="k", base_url=BASE_URL) as workspace:
        await workspace.memory.ingest({"items": []})
    assert SELECTOR not in sent(route).headers
