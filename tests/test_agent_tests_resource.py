"""``agent.agent_tests``: every route, its method and body, sync and async, and the
external-run loop, over a recording transport."""

from __future__ import annotations

import json
from typing import Any

import httpx
import respx

from hiro_ai import AgentTestNextTurn, AgentTestReply
from hiro_ai.client import AsyncClient, Client

BASE_URL = "https://api.test"
AGENT = "00000000-0000-4000-8000-000000000001"
TEST = "00000000-0000-4000-8000-000000000002"
RUN = "00000000-0000-4000-8000-000000000003"
BASE = f"{BASE_URL}/v1/agents/{AGENT}"
SOURCE = "test: Greets\nsteps:\n  - say: hi\n"


def _client() -> Client:
    return Client(api_key="hiro_sk_test", base_url=BASE_URL)


def _calls() -> list[tuple[str, str, Any]]:
    return [
        (
            c.request.method,
            str(c.request.url),
            json.loads(c.request.content) if c.request.content else None,
        )
        for c in respx.calls
    ]


def _turn(trial: int, turn: int, message: str) -> dict[str, Any]:
    return {
        "trial": trial,
        "attempt": 0,
        "chat": 0,
        "turn": turn,
        "message": message,
        "messages": [{"role": "user", "content": message}],
        "conversation_id": f"{RUN}:{trial}:0:0",
    }


def _external(next_turn: dict[str, Any] | None) -> dict[str, Any]:
    return {"run": {"id": RUN, "status": "running"}, "next": next_turn}


@respx.mock
def test_every_method_reaches_its_route_with_its_body() -> None:
    respx.route().mock(return_value=httpx.Response(200, json={}))
    respx.delete(f"{BASE}/agent-tests/{TEST}").mock(return_value=httpx.Response(204))
    tests = _client().agent(AGENT).agent_tests

    tests.list()
    tests.create(SOURCE)
    tests.validate(SOURCE)
    tests.get(TEST)
    tests.update(TEST, SOURCE)
    assert tests.delete(TEST) is None
    tests.run(TEST)
    tests.run(TEST, trials=1)
    tests.run_all()
    tests.run_all(tag="smoke")
    tests.runs(TEST)
    tests.runs(TEST, limit=3)
    tests.get_run(RUN)
    tests.start_external_run(TEST)
    tests.answer_turn(RUN, {"trial": 1, "attempt": 0, "turn": 0, "reply": "hello"})
    tests.draft({"from": "describe", "text": "Greets people"})
    tests.draft({"from": "conversation", "conversation_id": RUN})
    tests.draft({"from": "suggest"})
    tests.publish_check()
    tests.tools()
    tests.reviewer()
    tests.overrule(RUN, {"trial": 1, "check": 2, "right": True})

    source = {"source": SOURCE}
    assert _calls() == [
        ("GET", f"{BASE}/agent-tests", None),
        ("POST", f"{BASE}/agent-tests", source),
        ("POST", f"{BASE}/agent-tests:validate", source),
        ("GET", f"{BASE}/agent-tests/{TEST}", None),
        ("PUT", f"{BASE}/agent-tests/{TEST}", source),
        ("DELETE", f"{BASE}/agent-tests/{TEST}", None),
        ("POST", f"{BASE}/agent-tests/{TEST}/runs", None),
        ("POST", f"{BASE}/agent-tests/{TEST}/runs", {"trials": 1}),
        ("POST", f"{BASE}/agent-tests:run-all", {"tag": None}),
        ("POST", f"{BASE}/agent-tests:run-all", {"tag": "smoke"}),
        ("GET", f"{BASE}/agent-tests/{TEST}/runs", None),
        ("GET", f"{BASE}/agent-tests/{TEST}/runs?limit=3", None),
        ("GET", f"{BASE}/agent-test-runs/{RUN}", None),
        ("POST", f"{BASE}/agent-tests/{TEST}/runs:external", None),
        (
            "POST",
            f"{BASE}/agent-test-runs/{RUN}/turns",
            {"trial": 1, "attempt": 0, "turn": 0, "reply": "hello"},
        ),
        ("POST", f"{BASE}/agent-tests:draft", {"from": "describe", "text": "Greets people"}),
        ("POST", f"{BASE}/agent-tests:draft", {"from": "conversation", "conversation_id": RUN}),
        ("POST", f"{BASE}/agent-tests:draft", {"from": "suggest"}),
        ("GET", f"{BASE}/agent-tests:publish-check", None),
        ("GET", f"{BASE}/agent-tests:tools", None),
        ("GET", f"{BASE}/agent-tests:reviewer", None),
        (
            "POST",
            f"{BASE}/agent-test-runs/{RUN}/checks:overrule",
            {"trial": 1, "check": 2, "right": True},
        ),
    ]


@respx.mock
def test_ids_are_escaped_so_they_cannot_address_another_route() -> None:
    respx.route().mock(return_value=httpx.Response(200, json={}))
    _client().agent(AGENT).agent_tests.get("../agent-tests:tools")

    assert str(respx.calls[0].request.url) == f"{BASE}/agent-tests/..%2Fagent-tests%3Atools"


@respx.mock
def test_run_external_plays_every_turn_and_returns_the_finished_run() -> None:
    respx.post(f"{BASE}/agent-tests/{TEST}/runs:external").mock(
        return_value=httpx.Response(201, json=_external(_turn(1, 0, "hi")))
    )
    turns = respx.post(f"{BASE}/agent-test-runs/{RUN}/turns").mock(
        side_effect=[
            httpx.Response(200, json=_external(_turn(1, 1, "and then?"))),
            httpx.Response(200, json=_external(None)),
        ]
    )
    respx.get(f"{BASE}/agent-test-runs/{RUN}").mock(
        return_value=httpx.Response(200, json={"id": RUN, "status": "pass", "trials": []})
    )
    asked: list[str] = []

    def answer(turn: AgentTestNextTurn) -> AgentTestReply:
        asked.append(turn["message"])
        return {"reply": f"echo {turn['message']}", "tool_calls": None}

    detail = _client().agent(AGENT).agent_tests.run_external(TEST, answer)

    assert detail["status"] == "pass"
    assert asked == ["hi", "and then?"]
    assert [json.loads(call.request.content) for call in turns.calls] == [
        {"trial": 1, "attempt": 0, "turn": 0, "reply": "echo hi", "tool_calls": None},
        {"trial": 1, "attempt": 0, "turn": 1, "reply": "echo and then?", "tool_calls": None},
    ]


@respx.mock
def test_run_external_on_a_run_that_is_already_over_asks_nothing() -> None:
    respx.post(f"{BASE}/agent-tests/{TEST}/runs:external").mock(
        return_value=httpx.Response(201, json=_external(None))
    )
    turns = respx.post(f"{BASE}/agent-test-runs/{RUN}/turns")
    respx.get(f"{BASE}/agent-test-runs/{RUN}").mock(
        return_value=httpx.Response(200, json={"id": RUN, "status": "error"})
    )

    def answer(turn: AgentTestNextTurn) -> AgentTestReply:
        raise AssertionError("no turn should be asked")

    assert _client().agent(AGENT).agent_tests.run_external(TEST, answer)["status"] == "error"
    assert not turns.called


@respx.mock
async def test_the_async_twin_awaits_the_same_routes() -> None:
    respx.route().mock(return_value=httpx.Response(200, json=[{"id": TEST, "name": "Greets"}]))
    tests = AsyncClient(api_key="hiro_sk_test", base_url=BASE_URL).agent(AGENT).agent_tests

    listed = await tests.list()
    await tests.overrule(RUN, {"trial": 1, "check": 0, "right": False})

    assert listed[0]["name"] == "Greets"
    assert _calls() == [
        ("GET", f"{BASE}/agent-tests", None),
        (
            "POST",
            f"{BASE}/agent-test-runs/{RUN}/checks:overrule",
            {"trial": 1, "check": 0, "right": False},
        ),
    ]


@respx.mock
async def test_async_run_external_takes_an_async_answer() -> None:
    respx.post(f"{BASE}/agent-tests/{TEST}/runs:external").mock(
        return_value=httpx.Response(201, json=_external(_turn(2, 0, "hi")))
    )
    turns = respx.post(f"{BASE}/agent-test-runs/{RUN}/turns").mock(
        return_value=httpx.Response(200, json=_external(None))
    )
    respx.get(f"{BASE}/agent-test-runs/{RUN}").mock(
        return_value=httpx.Response(200, json={"id": RUN, "status": "fail"})
    )

    async def answer(turn: AgentTestNextTurn) -> AgentTestReply:
        return {"error": "the agent timed out"}

    tests = AsyncClient(api_key="hiro_sk_test", base_url=BASE_URL).agent(AGENT).agent_tests
    detail = await tests.run_external(TEST, answer)

    assert detail["status"] == "fail"
    assert json.loads(turns.calls[0].request.content) == {
        "trial": 2,
        "attempt": 0,
        "turn": 0,
        "error": "the agent timed out",
    }
