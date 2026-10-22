"""Stop a stream, regenerate, edit and switch branches: request shapes and ordering."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest
import respx

from hiro_ai import Client
from hiro_ai.agent import Agent, AgentIdentity, AsyncAgent, IsolatedAgent
from hiro_ai.agent_stream import AgentStream
from hiro_ai.errors import HiroError, IsolationError, NotFoundError, StreamNotStartedError
from hiro_ai.http import ClientConfig

AGENT_ID = "3f1a6c22-0000-4000-8000-000000000001"
RUN_ID = "9b2d4e10-0000-4000-8000-0000000000aa"
BASE = "https://api.test"
CONFIG = ClientConfig(api_key="k", base_url=BASE, product="hiro-console", retry_delay_s=0)
IDENTITY = AgentIdentity(id=AGENT_ID, slug="support-bot", name="Support Agent")
CONVERSATION = "c_1"
REPLY = "m_reply"
QUESTION = "m_question"
FORK = {
    "conversation_id": CONVERSATION,
    "message": "Where is order 4471?",
    "user_message_id": QUESTION,
    "messages": [{"id": QUESTION, "role": "user", "sibling_ids": [QUESTION]}],
}
BRANCH = {"conversation_id": CONVERSATION, "messages": [{"id": REPLY, "sibling_index": 0}]}
STOPPED = {"run_id": RUN_ID, "stopping": True}
STREAM_FRAMES = (
    f'event: status\r\ndata: {{"status":"running","run_id":"{RUN_ID}"}}\r\n\r\n'
    'event: token\r\ndata: {"text":"Your order"}\r\n\r\n'
    'event: result\r\ndata: {"status":"stopped","message":"Your order"}\r\n\r\n'
    "event: done\r\ndata: {}\r\n\r\n"
).encode()


def agent() -> Agent[Any]:
    return Agent(IDENTITY, CONFIG)


def body_of(call: Any) -> dict[str, Any]:
    payload: dict[str, Any] = json.loads(call.request.content.decode())
    return payload


def conversation_url(action: str) -> str:
    return f"{BASE}/v1/conversations/{CONVERSATION}/{action}"


def mock_fork(action: str, payload: dict[str, Any] = FORK) -> respx.Route:
    return respx.post(conversation_url(action)).mock(return_value=httpx.Response(200, json=payload))


def mock_stream() -> respx.Route:
    return respx.post(f"{BASE}/v1/agent/stream").mock(
        return_value=httpx.Response(200, content=STREAM_FRAMES)
    )


def mock_stop(status: int = 202) -> respx.Route:
    payload: dict[str, Any] = STOPPED
    if status == 404:
        payload = {"error": {"code": "not_found", "message": "No running stream."}}
    return respx.post(f"{BASE}/v1/agent/stream/{RUN_ID}/stop").mock(
        return_value=httpx.Response(status, json=payload)
    )


@respx.mock
def test_regenerate_posts_the_message_and_maps_user_to_a_principal() -> None:
    route = mock_fork("regenerate")
    fork = agent().conversations.regenerate(CONVERSATION, REPLY, user="u_123")
    assert body_of(route.calls[0]) == {
        "message_id": REPLY,
        "principal": {"kind": "user", "id": "u_123"},
    }
    assert fork["message"] == "Where is order 4471?"


@respx.mock
def test_a_fork_with_no_end_user_sends_no_principal() -> None:
    route = mock_fork("regenerate")
    agent().conversations.regenerate(CONVERSATION, REPLY)
    assert body_of(route.calls[0]) == {"message_id": REPLY}


@respx.mock
def test_an_explicit_principal_wins_over_user() -> None:
    route = mock_fork("edit")
    principal: Any = {"kind": "visitor", "id": "v_9"}
    agent().conversations.edit(CONVERSATION, QUESTION, "new text", user="u", principal=principal)
    assert body_of(route.calls[0]) == {
        "message_id": QUESTION,
        "content": "new text",
        "principal": principal,
    }


@respx.mock
def test_switch_posts_to_the_branch_route_and_returns_the_new_branch() -> None:
    route = mock_fork("branch", BRANCH)
    result = agent().conversations.switch(CONVERSATION, REPLY, user="u_123")
    assert body_of(route.calls[0])["message_id"] == REPLY
    assert result == BRANCH


@respx.mock
def test_messages_reads_the_active_branch_from_the_agent_handle() -> None:
    route = respx.get(conversation_url("messages")).mock(
        return_value=httpx.Response(200, json=[{"id": REPLY, "sibling_count": 2}])
    )
    messages = agent().conversations.messages(CONVERSATION, limit=10)
    assert route.calls[0].request.url.params["limit"] == "10"
    assert messages[0]["sibling_count"] == 2


@respx.mock
def test_the_workspace_namespace_carries_the_same_branch_calls() -> None:
    route = mock_fork("regenerate")
    with Client(api_key="k", base_url=BASE, retry_delay_s=0) as client:
        client.conversations.regenerate(CONVERSATION, REPLY, user="u_123")
    assert body_of(route.calls[0])["principal"] == {"kind": "user", "id": "u_123"}


@respx.mock
def test_regenerate_forks_then_runs_the_returned_message() -> None:
    fork = mock_fork("regenerate")
    invoke = respx.post(f"{BASE}/v1/agent/invoke").mock(
        return_value=httpx.Response(200, json={"status": "completed", "message": "Shipped."})
    )
    result = agent().regenerate(CONVERSATION, REPLY, user="u_123", model="fast")
    assert [call.request.url.path for call in respx.calls] == [
        f"/v1/conversations/{CONVERSATION}/regenerate",
        "/v1/agent/invoke",
    ]
    run = body_of(invoke.calls[0])
    assert run["message"] == FORK["message"]
    assert run["conversation_id"] == CONVERSATION
    assert run["principal"] == {"kind": "user", "id": "u_123"}
    assert run["model"] == "fast"
    assert body_of(fork.calls[0])["principal"] == run["principal"]
    assert result["message"] == "Shipped."


@respx.mock
def test_edit_forks_with_the_new_content_then_runs() -> None:
    fork = mock_fork("edit")
    respx.post(f"{BASE}/v1/agent/invoke").mock(
        return_value=httpx.Response(200, json={"status": "completed"})
    )
    agent().edit(CONVERSATION, QUESTION, "Where is order 4472?")
    assert body_of(fork.calls[0]) == {"message_id": QUESTION, "content": "Where is order 4472?"}
    assert [call.request.url.path for call in respx.calls][1] == "/v1/agent/invoke"


@respx.mock
def test_edit_stream_forks_before_streaming_the_answer() -> None:
    mock_fork("edit")
    stream = mock_stream()
    frames = list(agent().edit_stream(CONVERSATION, QUESTION, "new", user="u_1"))
    assert [call.request.url.path for call in respx.calls] == [
        f"/v1/conversations/{CONVERSATION}/edit",
        "/v1/agent/stream",
    ]
    assert body_of(stream.calls[0])["conversation_id"] == CONVERSATION
    assert frames[-1].event == "done"


@respx.mock
def test_regenerate_stream_forks_before_streaming_the_answer() -> None:
    mock_fork("regenerate")
    stream = mock_stream()
    list(agent().regenerate_stream(CONVERSATION, REPLY))
    assert body_of(stream.calls[0])["message"] == FORK["message"]


@respx.mock
def test_an_isolated_agent_refuses_to_fork_without_an_end_user() -> None:
    route = mock_fork("regenerate")
    isolated: IsolatedAgent[Any] = IsolatedAgent(
        AgentIdentity(id=AGENT_ID, slug="isolated", name="Isolated", isolated=True), CONFIG
    )
    with pytest.raises(IsolationError):
        isolated.regenerate(CONVERSATION, REPLY)
    assert not route.called


@respx.mock
def test_the_stream_records_the_run_id_and_stops_it_after_the_status_frame() -> None:
    mock_stream()
    stop = mock_stop()
    stream = agent().stream("where is my order?")
    assert isinstance(stream, AgentStream)
    first = next(stream)
    assert first.event == "status"
    assert stream.run_id == RUN_ID
    assert stream.stop() == STOPPED
    assert stop.calls[0].request.url.path == f"/v1/agent/stream/{RUN_ID}/stop"
    rest = list(stream)
    assert [frame.event for frame in rest] == ["token", "result", "done"]
    assert stream.result is not None
    assert stream.result["status"] == "stopped"
    assert stream.result["message"] == "Your order"


def test_stopping_before_the_status_frame_is_refused_without_a_request() -> None:
    stream = agent().stream("hi")
    with pytest.raises(StreamNotStartedError):
        stream.stop()


@respx.mock
def test_stop_stream_by_run_id_and_a_finished_run_is_not_found() -> None:
    stop = mock_stop()
    assert agent().stop_stream(RUN_ID) == STOPPED
    assert stop.calls[0].request.method == "POST"
    mock_stop(404)
    with pytest.raises(NotFoundError):
        agent().stop_stream(RUN_ID)


@respx.mock
def test_a_plain_for_loop_over_stream_is_unchanged() -> None:
    mock_stream()
    events = [frame.event for frame in agent().stream("hi")]
    assert events == ["status", "token", "result", "done"]


@respx.mock
async def test_async_stream_stops_after_the_status_frame() -> None:
    mock_stream()
    stop = mock_stop()
    stream = AsyncAgent[Any](IDENTITY, CONFIG).stream("hi")
    first = await anext(stream)
    assert first.event == "status"
    assert await stream.stop() == STOPPED
    assert [frame.event async for frame in stream] == ["token", "result", "done"]
    assert stop.called
    assert stream.result is not None and stream.result["status"] == "stopped"


@respx.mock
async def test_async_regenerate_forks_then_runs() -> None:
    mock_fork("regenerate")
    invoke = respx.post(f"{BASE}/v1/agent/invoke").mock(
        return_value=httpx.Response(200, json={"status": "completed"})
    )
    await AsyncAgent[Any](IDENTITY, CONFIG).regenerate(CONVERSATION, REPLY, user="u_1")
    assert [call.request.url.path for call in respx.calls] == [
        f"/v1/conversations/{CONVERSATION}/regenerate",
        "/v1/agent/invoke",
    ]
    assert body_of(invoke.calls[0])["conversation_id"] == CONVERSATION


@respx.mock
async def test_async_edit_stream_and_switch() -> None:
    mock_fork("edit")
    mock_fork("branch", BRANCH)
    mock_stream()
    mock_stop()
    handle = AsyncAgent[Any](IDENTITY, CONFIG)
    stream = await handle.edit_stream(CONVERSATION, QUESTION, "new")
    assert [frame.event async for frame in stream][-1] == "done"
    assert await handle.conversations.switch(CONVERSATION, REPLY) == BRANCH
    assert await handle.stop_stream(RUN_ID) == STOPPED


STEER_URL = f"{BASE}/v1/agent/steer"


@respx.mock
def test_steer_posts_the_message_with_the_user_as_a_principal() -> None:
    route = respx.post(STEER_URL).mock(return_value=httpx.Response(202, json={"queued": True}))
    assert agent().steer(CONVERSATION, "also check order 4472", user="u_123") == {"queued": True}
    assert route.calls[0].request.method == "POST"
    assert body_of(route.calls[0]) == {
        "conversation_id": CONVERSATION,
        "message": "also check order 4472",
        "principal": {"kind": "user", "id": "u_123"},
    }


@respx.mock
def test_steer_sends_no_principal_when_no_end_user_is_named() -> None:
    route = respx.post(STEER_URL).mock(return_value=httpx.Response(200, json={"queued": True}))
    agent().steer(CONVERSATION, "and the refund?")
    assert body_of(route.calls[0]) == {
        "conversation_id": CONVERSATION,
        "message": "and the refund?",
    }


@respx.mock
def test_steer_surfaces_no_run_so_the_caller_can_send_it_normally() -> None:
    error = {"error": {"code": "no_run", "message": "Nothing is running."}}
    route = respx.post(STEER_URL).mock(return_value=httpx.Response(409, json=error))
    with pytest.raises(HiroError) as caught:
        agent().steer(CONVERSATION, "hi")
    assert (caught.value.status, caught.value.code) == (409, "no_run")
    assert route.call_count == 1


@respx.mock
def test_an_isolated_agent_refuses_to_steer_without_an_end_user() -> None:
    route = respx.post(STEER_URL).mock(return_value=httpx.Response(200, json={"queued": True}))
    isolated: IsolatedAgent[Any] = IsolatedAgent(
        AgentIdentity(id=AGENT_ID, slug="isolated", name="Isolated", isolated=True), CONFIG
    )
    with pytest.raises(IsolationError):
        isolated.steer(CONVERSATION, "hi")
    assert not route.called


@respx.mock
async def test_async_steer_posts_the_same_request() -> None:
    route = respx.post(STEER_URL).mock(return_value=httpx.Response(202, json={"queued": True}))
    handle = AsyncAgent[Any](IDENTITY, CONFIG)
    assert await handle.steer(CONVERSATION, "one more thing", user="u_1") == {"queued": True}
    assert body_of(route.calls[0])["principal"] == {"kind": "user", "id": "u_1"}
