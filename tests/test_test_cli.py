"""``hiro test run | validate`` against a fake filesystem, a fake agent and a mocked API."""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from typing import Any

import httpx
import pytest
import respx

from hiro_ai.cli import main
from hiro_ai.test_cli.args import parse_args
from hiro_ai.test_cli.drivers import build_driver
from hiro_ai.test_cli.protocol import CommandResult, HttpReply
from hiro_ai.test_cli.run import EXIT_FAILED, EXIT_OK, EXIT_USAGE, run_test_cli
from tools_cli_support import API, FakeIo

AGENT = "11111111-0000-4000-8000-000000000001"
BASE = f"{API}/v1/agents/{AGENT}"
TEST_ID = "22222222-0000-4000-8000-000000000002"
RUN_ID = "33333333-0000-4000-8000-000000000003"
SOURCE = "test: Greets\ntags: [smoke]\nsteps:\n  - say: hi\n"
AGENT_URL = "http://agent.test/v1"


class AgentIoFake(FakeIo):
    """The tools fake plus an agent endpoint, a program runner and a clock."""

    def __init__(self, files: dict[str, str] | None = None, env: dict[str, str] | None = None):
        super().__init__(files, env)
        self.posts: list[tuple[str, dict[str, str], Any]] = []
        self.replies: list[HttpReply] = []
        self.commands: list[tuple[list[str], str, dict[str, str]]] = []
        self.command_results: list[CommandResult] = []
        self.clock = 1000.0
        self.slept: list[float] = []

    def is_dir(self, path: str) -> bool:
        prefix = path.rstrip("/") + "/"
        return any(key.startswith(prefix) for key in self.files)

    def post_json(self, url: str, headers: dict[str, str], body: Any, timeout: float) -> HttpReply:
        self.posts.append((url, headers, body))
        return self.replies.pop(0)

    def run_command(
        self, argv: list[str], stdin: str, env: dict[str, str], timeout: float
    ) -> CommandResult:
        self.commands.append((argv, stdin, env))
        return self.command_results.pop(0)

    def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        self.clock += seconds

    def now(self) -> float:
        return self.clock


def _turn(n: int = 1, turn: int = 0, message: str = "hi") -> dict[str, Any]:
    return {
        "trial": n,
        "attempt": 0,
        "chat": 0,
        "turn": turn,
        "message": message,
        "messages": [{"role": "user", "content": message}],
        "conversation_id": f"{RUN_ID}:{n}:0:0",
    }


def _run(status: str = "running", **extra: Any) -> dict[str, Any]:
    return {"id": RUN_ID, "status": status, "total": 1, "passed": 0, **extra}


def _detail(status: str, trials: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    passed = 1 if status in {"pass", "flaky"} else 0
    return {**_run(status, passed=passed, duration_ms=1500), "trials": trials or []}


def _mock_sync(existing: list[dict[str, Any]] | None = None) -> respx.Route:
    respx.post(f"{BASE}/agent-tests:validate").mock(
        return_value=httpx.Response(
            200, json={"valid": True, "errors": [], "spec": {"test": "Greets", "tags": ["smoke"]}}
        )
    )
    respx.get(f"{BASE}/agent-tests").mock(return_value=httpx.Response(200, json=existing or []))
    return respx.post(f"{BASE}/agent-tests").mock(
        return_value=httpx.Response(201, json={"id": TEST_ID})
    )


def _openai(content: str, **message: Any) -> HttpReply:
    body = {
        "choices": [{"message": {"role": "assistant", "content": content, **message}}],
        "usage": {"total_tokens": 7},
    }
    return HttpReply(200, body)


@pytest.mark.parametrize(
    "argv",
    [
        ["test"],
        ["test", "explode", "a.agenttest.yaml"],
        ["test", "run"],
        ["test", "run", "a.agenttest.yaml", "--driver", "grpc"],
        ["test", "run", "a.agenttest.yaml", "--driver", "openai"],
        ["test", "run", "a.agenttest.yaml", "--driver", "command"],
        ["test", "run", "a.agenttest.yaml", "--header", "no-colon"],
        ["test", "run", "a.agenttest.yaml", "--timeout", "soon"],
        ["test", "validate", "a.agenttest.yaml", "--driver", "openai"],
    ],
)
def test_bad_command_lines_print_usage(argv: list[str]) -> None:
    io = AgentIoFake()
    assert run_test_cli([*argv, "--agent", AGENT], io) == EXIT_USAGE
    assert "hiro test" in io.output


def test_the_agent_and_the_key_are_asked_for() -> None:
    io = AgentIoFake()
    assert run_test_cli(["test", "run", "a.agenttest.yaml"], io) == EXIT_USAGE
    assert "--agent" in io.output
    io = AgentIoFake(env={})
    assert run_test_cli(["test", "run", "a.agenttest.yaml", "--agent", AGENT], io) == EXIT_USAGE
    assert "HIRO_API_KEY" in io.output


@respx.mock
def test_validate_lists_every_problem_with_its_line() -> None:
    respx.post(f"{BASE}/agent-tests:validate").mock(
        return_value=httpx.Response(
            200,
            json={
                "valid": False,
                "errors": [{"path": "steps", "message": "Add at least one step.", "line": 2}],
                "spec": None,
            },
        )
    )
    io = AgentIoFake({"tests/a.agenttest.yaml": "test: x\n", "tests/notes.md": "no"})
    assert run_test_cli(["test", "validate", "tests", "--agent", AGENT], io) == EXIT_USAGE
    assert io.lines == [
        "tests/a.agenttest.yaml is not a valid test:",
        "  steps (line 2): Add at least one step.",
    ]


@respx.mock
def test_an_outside_agent_is_driven_turn_by_turn_and_hiro_judges_it() -> None:
    create = _mock_sync()
    respx.post(f"{BASE}/agent-tests/{TEST_ID}/runs:external").mock(
        return_value=httpx.Response(201, json={"run": _run(), "next": _turn()})
    )
    turns = respx.post(f"{BASE}/agent-test-runs/{RUN_ID}/turns").mock(
        return_value=httpx.Response(200, json={"run": _run("pass"), "next": None})
    )
    respx.get(f"{BASE}/agent-test-runs/{RUN_ID}").mock(
        return_value=httpx.Response(200, json=_detail("pass", [{"n": 1, "status": "pass"}]))
    )
    io = AgentIoFake({"a.agenttest.yaml": SOURCE})
    io.env["AGENT_KEY"] = "sk-agent"
    io.replies = [
        _openai(
            "Hello!",
            tool_calls=[{"function": {"name": "lookup", "arguments": '{"id": "A1"}'}}],
        )
    ]
    argv = ["test", "run", "a.agenttest.yaml", "--agent", AGENT, "--driver", "openai"]
    argv += ["--url", AGENT_URL, "--model", "m1", "--api-key-env", "AGENT_KEY"]
    argv += ["--header", "X-Env: test", "--junit", "out/junit.xml", "--ctrf", "out/ctrf.json"]

    assert run_test_cli(argv, io) == EXIT_OK

    assert json.loads(create.calls[0].request.content) == {"source": SOURCE}
    [(url, headers, body)] = io.posts
    assert url == f"{AGENT_URL}/chat/completions"
    assert body == {"messages": [{"role": "user", "content": "hi"}], "model": "m1"}
    assert headers["Authorization"] == "Bearer sk-agent"
    assert headers["X-Env"] == "test" and headers["OATP-Test-Run"] == RUN_ID
    assert headers["traceparent"].startswith("00-") and len(headers["traceparent"]) == 55
    assert json.loads(turns.calls[0].request.content) == {
        "trial": 1,
        "attempt": 0,
        "turn": 0,
        "reply": "Hello!",
        "tool_calls": [{"name": "lookup", "arguments": {"id": "A1"}}],
        "tokens": 7,
    }
    assert "PASS  Greets  1/1 runs passed" in io.lines
    assert "1 of 1 tests passed." in io.lines
    suite = ET.fromstring(io.files["out/junit.xml"])
    assert (suite.get("tests"), suite.get("failures"), suite.get("errors")) == ("1", "0", "0")
    ctrf = json.loads(io.files["out/ctrf.json"])
    assert ctrf["results"]["summary"]["passed"] == 1
    assert ctrf["results"]["tests"][0]["status"] == "passed"


@respx.mock
def test_a_failed_test_exits_one_and_says_which_checks_failed() -> None:
    _mock_sync([{"id": TEST_ID, "name": "Greets"}])
    update = respx.put(f"{BASE}/agent-tests/{TEST_ID}").mock(
        return_value=httpx.Response(200, json={"id": TEST_ID})
    )
    respx.post(f"{BASE}/agent-tests/{TEST_ID}/runs:external").mock(
        return_value=httpx.Response(201, json={"run": _run(), "next": _turn()})
    )
    respx.post(f"{BASE}/agent-test-runs/{RUN_ID}/turns").mock(
        return_value=httpx.Response(200, json={"run": _run("fail"), "next": None})
    )
    unseen = "This agent doesn't report which tools it used, so this wasn't checked."
    failed = {
        "n": 1,
        "status": "fail",
        "checks": [
            {"kind": "mentions", "status": "fail", "reason": "Did not mention order."},
            {"kind": "used", "status": "skip", "reason": unseen},
        ],
    }
    respx.get(f"{BASE}/agent-test-runs/{RUN_ID}").mock(
        return_value=httpx.Response(200, json=_detail("fail", [failed]))
    )
    io = AgentIoFake({"a.agenttest.yaml": SOURCE})
    io.command_results = [CommandResult(0, "Plain text answer\n", "")]
    argv = ["test", "run", "a.agenttest.yaml", "--agent", AGENT, "--driver", "command"]
    argv += ["--command", "python agent.py --test", "--junit", "j.xml"]

    assert run_test_cli(argv, io) == EXIT_FAILED

    assert update.called
    [(program, stdin, env)] = io.commands
    assert program == ["python", "agent.py", "--test"]
    assert json.loads(stdin)["conversation_id"] == f"{RUN_ID}:1:0:0"
    assert env == {"HIRO_TEST_RUN": RUN_ID, "HIRO_TEST_CONVERSATION": f"{RUN_ID}:1:0:0"}
    assert "      x mentions: Did not mention order." in io.lines
    assert f"    - used not checked: {unseen}" in io.lines
    assert ET.fromstring(io.files["j.xml"]).get("failures") == "1"


@respx.mock
def test_a_hosted_agent_runs_on_hiro_and_the_cli_waits_for_it() -> None:
    _mock_sync()
    respx.post(f"{BASE}/agent-tests/{TEST_ID}/runs").mock(
        return_value=httpx.Response(202, json=_run("queued"))
    )
    respx.get(f"{BASE}/agent-test-runs/{RUN_ID}").mock(
        side_effect=[
            httpx.Response(200, json=_detail("queued")),
            httpx.Response(200, json=_detail("running")),
            httpx.Response(200, json=_detail("flaky")),
        ]
    )
    io = AgentIoFake({"a.agenttest.yaml": SOURCE})

    assert run_test_cli(["test", "run", "a.agenttest.yaml", "--agent", AGENT], io) == EXIT_OK
    assert io.slept == [2.0, 2.0]
    assert io.lines[1].startswith("FLAKY Greets")


@respx.mock
def test_a_run_that_could_not_start_is_an_error_and_a_tag_picks_tests() -> None:
    _mock_sync()
    respx.post(f"{BASE}/agent-tests/{TEST_ID}/runs").mock(
        return_value=httpx.Response(
            422,
            json={"error": {"code": "agent_test_needs_cli", "message": "Run it from the CLI."}},
        )
    )
    io = AgentIoFake({"a.agenttest.yaml": SOURCE})
    argv = ["test", "run", "a.agenttest.yaml", "--agent", AGENT]
    assert run_test_cli([*argv, "--tag", "smoke"], io) == EXIT_FAILED
    assert "    Run it from the CLI." in io.lines

    io = AgentIoFake({"a.agenttest.yaml": SOURCE})
    assert run_test_cli([*argv, "--tag", "nightly"], io) == EXIT_USAGE
    assert io.lines[-1] == "No test file has the tag 'nightly'."


def test_the_http_driver_reads_the_reply_and_calls_where_it_is_told() -> None:
    io = AgentIoFake()
    args = parse_args(
        ["test", "run", "x", "--driver", "http", "--url", "http://a.test/chat"]
        + ["--reply-field", "data.answer", "--tool-calls-field", "data.calls"]
    )
    io.replies = [
        HttpReply(200, {"data": {"answer": "ok", "calls": [{"name": "t", "arguments": {}}]}}),
        HttpReply(503, "busy"),
        HttpReply(200, {"data": {}}),
    ]
    driver = build_driver(args, io)

    assert driver.answer(_turn(), RUN_ID) == {
        "reply": "ok",
        "tool_calls": [{"name": "t", "arguments": {}}],
        "tokens": 0,
    }
    assert io.posts[0][2]["message"] == "hi" and io.posts[0][2]["test_run"] == RUN_ID
    assert driver.answer(_turn(), RUN_ID) == {"error": "The agent answered HTTP 503: busy"}
    assert "no text at 'data.answer'" in driver.answer(_turn(), RUN_ID)["error"]


def test_an_unseen_tool_list_is_reported_as_unseen_not_empty() -> None:
    io = AgentIoFake()
    args = parse_args(["test", "run", "x", "--driver", "openai", "--url", AGENT_URL])
    io.replies = [_openai("hi")]
    assert build_driver(args, io).answer(_turn(), RUN_ID)["tool_calls"] is None


def test_a_missing_agent_key_variable_is_a_usage_error() -> None:
    io = AgentIoFake({"a.agenttest.yaml": SOURCE})
    argv = ["test", "run", "a.agenttest.yaml", "--agent", AGENT, "--driver", "openai"]
    argv += ["--url", AGENT_URL, "--api-key-env", "NOPE"]
    assert run_test_cli(argv, io) == EXIT_USAGE
    assert io.lines == ["NOPE is not set; it should hold the agent's API key."]


def test_the_console_script_routes_test(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HIRO_AGENT_ID", raising=False)
    assert main(["test", "run", "a.agenttest.yaml"]) == EXIT_USAGE
