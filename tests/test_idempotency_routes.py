"""Which routes carry ``Idempotency-Key``, and which of them the SDK retries.

The API reads the header on invoke, stream, resume, workflow execute, document extract
and ``/v1/chat/completions``. A repeat on the non-streaming routes replays the stored
result (409 while the first is still running), so those are stamped and retried; a stream
is one attempt, so a caller's key is forwarded and nothing is stamped or retried.
"""

from __future__ import annotations

from typing import Any

import httpx
import pytest
import respx

from hiro_ai.agent import Agent, AgentIdentity, AsyncAgent
from hiro_ai.constants import IDEMPOTENCY_HEADER
from hiro_ai.errors import HiroError
from hiro_ai.headers import honours_idempotency, is_replayable
from hiro_ai.http import ClientConfig
from hiro_ai.run import ResumeTarget

AGENT_ID = "3f1a6c22-0000-4000-8000-000000000001"
BASE_URL = "https://api.test"
CONFIG = ClientConfig(api_key="k", base_url=BASE_URL, product="hiro-console", retry_delay_s=0)
IDENTITY = AgentIdentity(id=AGENT_ID, slug="support-bot", name="Support Agent")
KEY = IDEMPOTENCY_HEADER.lower()

RESUME_URL = f"{BASE_URL}/v1/agent/resume"
STREAM_URL = f"{BASE_URL}/v1/agent/stream"
EXECUTE_URL = f"{BASE_URL}/v1/agents/{AGENT_ID}/workflow/execute"
TARGET = ResumeTarget(conversation="c_1", thread="t_1")
FRAMES = b'event: result\r\ndata: {"status":"completed"}\r\n\r\nevent: done\r\ndata: {}\r\n\r\n'


def agent() -> Agent[Any]:
    return Agent(IDENTITY, CONFIG)


def ok(url: str) -> respx.Route:
    return respx.post(url).mock(return_value=httpx.Response(200, json={}))


def sent(route: respx.Route, index: int = 0) -> httpx.Request:
    request: httpx.Request = route.calls[index].request
    return request


@respx.mock
def test_resume_forwards_the_callers_key() -> None:
    route = ok(RESUME_URL)
    agent().resume(TARGET, "yes", idempotency_key="mine")
    assert sent(route).headers[KEY] == "mine"


@respx.mock
def test_resume_is_stamped_and_keeps_one_key_across_a_retry() -> None:
    route = respx.post(RESUME_URL).mock(
        side_effect=[httpx.Response(503), httpx.Response(200, json={})]
    )
    agent().resume(TARGET, "yes")
    assert route.call_count == 2
    assert sent(route, 0).headers[KEY] == sent(route, 1).headers[KEY]


@respx.mock
async def test_the_async_resume_retries_under_one_key() -> None:
    route = respx.post(RESUME_URL).mock(
        side_effect=[httpx.Response(503), httpx.Response(200, json={})]
    )
    await AsyncAgent(IDENTITY, CONFIG).resume(TARGET, "yes")
    assert route.call_count == 2
    assert sent(route, 0).headers[KEY] == sent(route, 1).headers[KEY]


@respx.mock
def test_workflow_execute_forwards_the_callers_key() -> None:
    route = ok(EXECUTE_URL)
    agent().workflow.execute({"message": "go"}, idempotency_key="mine")
    assert sent(route).headers[KEY] == "mine"


@respx.mock
def test_workflow_execute_is_stamped_and_retried_under_one_key() -> None:
    route = respx.post(EXECUTE_URL).mock(
        side_effect=[httpx.Response(503), httpx.Response(200, json={})]
    )
    agent().workflow.execute({"message": "go"})
    assert route.call_count == 2
    assert sent(route, 0).headers[KEY] == sent(route, 1).headers[KEY]


@respx.mock
def test_workflow_execute_with_store_false_gets_no_automatic_key() -> None:
    route = ok(EXECUTE_URL)
    agent().workflow.execute({"store": False})
    assert KEY not in sent(route).headers


@respx.mock
def test_a_workflow_call_that_is_not_execute_is_not_stamped() -> None:
    route = ok(f"{BASE_URL}/v1/agents/{AGENT_ID}/workflow/validate")
    agent().workflow.validate()
    assert KEY not in sent(route).headers


@respx.mock
def test_stream_forwards_the_callers_key() -> None:
    route = respx.post(STREAM_URL).mock(return_value=httpx.Response(200, content=FRAMES))
    assert [f.event for f in agent().stream("hi", idempotency_key="mine")] == ["result", "done"]
    assert sent(route).headers[KEY] == "mine"


@respx.mock
async def test_the_async_stream_forwards_the_callers_key() -> None:
    route = respx.post(STREAM_URL).mock(return_value=httpx.Response(200, content=FRAMES))
    frames = [f async for f in AsyncAgent(IDENTITY, CONFIG).stream("hi", idempotency_key="mine")]
    assert [f.event for f in frames] == ["result", "done"]
    assert sent(route).headers[KEY] == "mine"


@respx.mock
def test_stream_with_no_key_sends_none_of_its_own() -> None:
    route = respx.post(STREAM_URL).mock(return_value=httpx.Response(200, content=FRAMES))
    list(agent().stream("hi"))
    assert KEY not in sent(route).headers


@respx.mock
def test_a_stream_that_fails_to_open_is_not_retried() -> None:
    route = respx.post(STREAM_URL).mock(return_value=httpx.Response(503, json={}))
    with pytest.raises(HiroError):
        list(agent().stream("hi", idempotency_key="mine"))
    assert route.call_count == 1


@respx.mock
def test_a_key_the_caller_passes_with_store_false_on_a_stream_is_still_sent() -> None:
    route = respx.post(STREAM_URL).mock(return_value=httpx.Response(422, json={}))
    with pytest.raises(HiroError):
        list(agent().stream("hi", store=False, idempotency_key="mine"))
    assert sent(route).headers[KEY] == "mine"


def test_the_route_lists_agree_with_the_api() -> None:
    keyed = {IDEMPOTENCY_HEADER: "k"}
    for path in (
        "/v1/agent/invoke",
        "/v1/agent/resume",
        "/v1/documents/extract",
        f"/v1/agents/{AGENT_ID}/workflow/execute?x=1",
    ):
        assert honours_idempotency(path)
        assert is_replayable("POST", path, keyed)
    for path in (
        "/v1/agent/stream",
        "/v1/agents/a/workflow/executions",
        "/v1/agents/a/b/workflow/execute",
    ):
        assert not honours_idempotency(path)
        assert not is_replayable("POST", path, keyed)
