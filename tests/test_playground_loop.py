"""The Playground loop: agent.playground, ``hiro test run --playground`` and serve_playground."""

from __future__ import annotations

import itertools
import json
from typing import Any

import httpx
import respx

from hiro_ai.client import Client
from hiro_ai.observe import serve_playground
from hiro_ai.test_cli.args import parse_args
from hiro_ai.test_cli.protocol import HttpReply
from hiro_ai.test_cli.run import EXIT_OK, EXIT_USAGE, run_test_cli
from tools_cli_support import API, FakeIo

AGENT = "11111111-0000-4000-8000-000000000001"
TURNS = f"{API}/v1/agents/{AGENT}/playground-runs"
TURN_ID = "44444444-0000-4000-8000-000000000004"
TRACEPARENT = "00-" + "ab" * 16 + "-" + "cd" * 8 + "-01"


def _turn(message: str = "Where is my order?") -> dict[str, Any]:
    return {
        "turn_id": TURN_ID,
        "conversation_id": "55555555-0000-4000-8000-000000000005",
        "message": message,
        "messages": [{"role": "user", "content": message}],
        "trace_id": "ab" * 16,
        "traceparent": TRACEPARENT,
        "answer_by": "2026-11-12T00:10:00Z",
    }


class LoopIo(FakeIo):
    def __init__(self, replies: list[HttpReply]) -> None:
        super().__init__()
        self.replies = replies
        self.posts: list[tuple[str, dict[str, str], Any]] = []
        self.clock = 100.0

    def post_json(self, url: str, headers: dict[str, str], body: Any, timeout: float) -> HttpReply:
        self.posts.append((url, headers, body))
        return self.replies.pop(0)

    def sleep(self, seconds: float) -> None:
        self.clock += seconds

    def now(self) -> float:
        return self.clock


def _poll(*bodies: dict[str, Any] | None) -> respx.Route:
    answers = (httpx.Response(200, json=body) if body else httpx.Response(204) for body in bodies)
    return respx.get(f"{TURNS}/next").mock(
        side_effect=itertools.chain(answers, itertools.repeat(httpx.Response(204)))
    )


@respx.mock
def test_next_is_none_when_nothing_waits_and_answer_sends_only_what_is_given() -> None:
    _poll(None, _turn())
    answer = respx.post(f"{TURNS}/{TURN_ID}/answer").mock(
        return_value=httpx.Response(200, json={"status": "answered"})
    )
    playground = Client(api_key="hiro_sk_test", base_url=API).agent(AGENT).playground

    assert playground.next() is None
    assert playground.next()["turn_id"] == TURN_ID
    playground.answer(TURN_ID, reply="Shipped", latency_ms=12, tool_calls=None)

    assert json.loads(answer.calls[0].request.content) == {"reply": "Shipped", "latency_ms": 12}


@respx.mock
def test_the_cli_answers_each_message_through_the_driver_with_the_handed_traceparent() -> None:
    _poll(None, _turn())
    answer = respx.post(f"{TURNS}/{TURN_ID}/answer").mock(
        return_value=httpx.Response(200, json={"status": "answered"})
    )
    openai = HttpReply(
        200,
        {
            "choices": [{"message": {"content": "On its way", "tool_calls": [{"name": "track"}]}}],
            "usage": {"total_tokens": 9},
        },
    )
    io = LoopIo([openai])

    code = run_test_cli(
        ["test", "run", "--playground", "--driver", "openai", "--url", "http://agent.test/v1"]
        + ["--agent", AGENT, "--max-turns", "1"],
        io,
    )

    assert code == EXIT_OK, io.output
    assert io.posts[0][1]["traceparent"] == TRACEPARENT
    body = json.loads(answer.calls[0].request.content)
    assert body["reply"] == "On its way"
    assert body["total_tokens"] == 9 and body["tool_calls"] == 1
    assert "Answered 1 message(s)." in io.output


@respx.mock
def test_a_failing_agent_answers_with_the_error_and_a_settled_turn_is_skipped() -> None:
    _poll(_turn(), _turn("again"))
    respx.post(f"{TURNS}/{TURN_ID}/answer").mock(
        side_effect=[
            httpx.Response(200, json={}),
            httpx.Response(
                409, json={"error": {"code": "playground_turn_settled", "message": "x"}}
            ),
        ]
    )
    io = LoopIo([HttpReply(500, "boom"), HttpReply(200, {"reply": "late"})])

    code = run_test_cli(
        ["test", "run", "--playground", "--driver", "http", "--url", "http://agent.test/chat"]
        + ["--agent", AGENT, "--max-turns", "5", "--timeout", "3"],
        io,
    )

    assert code == EXIT_OK, io.output
    sent = json.loads(respx.calls[1].request.content)
    assert "HTTP 500" in sent["error"] and "reply" not in sent
    assert "expired before the agent replied" in io.output
    assert "Answered 1 message(s)." in io.output


def test_playground_needs_an_outside_driver_and_no_files() -> None:
    args = parse_args(["test", "run", "--playground", "--driver", "http", "--url", "u"])
    assert args.playground and args.paths == []
    io = LoopIo([])
    assert run_test_cli(["test", "run", "--playground", "--agent", AGENT], io) == EXIT_USAGE
    assert "--driver" in io.output


@respx.mock
def test_serve_playground_runs_the_handler_and_survives_its_failure(monkeypatch) -> None:
    monkeypatch.setenv("HIRO_API_KEY", "hiro_sk_test")
    monkeypatch.setenv("HIRO_API_BASE", API)
    _poll(_turn("one"), _turn("two"))
    respx.post(f"{TURNS}/{TURN_ID}/answer").mock(return_value=httpx.Response(200, json={}))
    seen: list[tuple[str, str]] = []

    def handler(message: str, conversation_id: str) -> Any:
        seen.append((message, conversation_id))
        if message == "two":
            raise RuntimeError("model down")
        return {"reply": f"echo {message}", "tokens": 3}

    answered = serve_playground(handler, agent_id=AGENT, max_turns=2, poll_seconds=0)

    assert answered == 2
    assert [m for m, _ in seen] == ["one", "two"]
    first, second = (
        json.loads(c.request.content) for c in respx.calls if c.request.method == "POST"
    )
    assert first == {"reply": "echo one", "total_tokens": 3, "latency_ms": first["latency_ms"]}
    assert second["error"] == "RuntimeError: model down"
