"""``hiro agents publish | deploy`` against a fake filesystem and a mocked API."""

from __future__ import annotations

import json

import httpx
import pytest
import respx

from hiro_ai.agents_cli import publish as publish_module
from hiro_ai.agents_cli.run import EXIT_FAILED, EXIT_OK, EXIT_USAGE, run_agents
from tools_cli_support import API, FakeIo

AGENT = "11111111-0000-4000-8000-000000000001"
CHECK = "22222222-0000-4000-8000-000000000002"
BASE = f"{API}/v1/agents/{AGENT}"
VERSION = {"version": 3, "override_reason": None}
RULE = "33333333-0000-4000-8000-000000000003"


@pytest.fixture(autouse=True)
def no_waiting(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(publish_module, "_sleep", lambda _seconds: None)


def _latest(rules: int, check: dict | None = None) -> httpx.Response:
    return httpx.Response(200, json={"draft_hash": "h", "active_rules": rules, "check": check})


def _check(status: str, *, passed: bool | None = None, results: list | None = None) -> dict:
    return {
        "id": CHECK,
        "status": status,
        "is_current": True,
        "passed": passed,
        "total": 1,
        "done": 0 if status != "completed" else 1,
        "results": results or [],
        "error": None,
    }


def _bodies(route: respx.Route) -> list[dict]:
    return [json.loads(call.request.content) for call in route.calls]


@pytest.mark.parametrize(
    "argv",
    [
        ["agents", "publish"],
        ["agents", "publish", AGENT, "--format", "json"],
        ["agents", "publish", AGENT, "--override-reason"],
        ["agents", "publish", AGENT, "--override-reason", "  "],
        ["agents", "deploy"],
        ["agents", "deploy", "a.yaml", "--bogus"],
    ],
)
def test_bad_command_lines_print_usage(argv: list[str]) -> None:
    io = FakeIo()
    assert run_agents(argv, io) == EXIT_USAGE
    assert "hiro agents" in io.lines[-1]


@respx.mock
def test_publish_without_rules_publishes_straight_away() -> None:
    respx.get(f"{BASE}/release-checks/latest").mock(return_value=_latest(0))
    publish = respx.post(f"{BASE}/publish").mock(return_value=httpx.Response(200, json=VERSION))
    io = FakeIo()

    assert run_agents(["agents", "publish", AGENT], io) == EXIT_OK

    assert _bodies(publish) == [{}]
    assert "Published v3." in io.lines
    assert io.lines[-1] == f"Open it: http://console.test/agents/{AGENT}"


@respx.mock
def test_publish_starts_and_polls_a_check_then_publishes() -> None:
    respx.get(f"{BASE}/release-checks/latest").mock(return_value=_latest(1))
    start = respx.post(f"{BASE}/release-checks").mock(
        return_value=httpx.Response(202, json=_check("queued"))
    )
    poll = respx.get(f"{BASE}/release-checks/{CHECK}").mock(
        side_effect=[
            httpx.Response(200, json=_check("running")),
            httpx.Response(200, json=_check("completed", passed=True)),
        ]
    )
    publish = respx.post(f"{BASE}/publish").mock(return_value=httpx.Response(200, json=VERSION))
    io = FakeIo()

    assert run_agents(["agents", "publish", AGENT], io) == EXIT_OK

    assert _bodies(start) == [{"rerun": False}]
    assert poll.call_count == 2
    assert publish.call_count == 1


@respx.mock
def test_publish_reuses_a_finished_check_of_this_draft() -> None:
    respx.get(f"{BASE}/release-checks/latest").mock(
        return_value=_latest(1, _check("completed", passed=True))
    )
    start = respx.post(f"{BASE}/release-checks").mock(return_value=httpx.Response(202, json={}))
    respx.post(f"{BASE}/publish").mock(return_value=httpx.Response(200, json=VERSION))

    assert run_agents(["agents", "publish", AGENT], FakeIo()) == EXIT_OK
    assert start.call_count == 0


@respx.mock
def test_a_failed_block_rule_refuses_without_an_override() -> None:
    failed = _check(
        "completed",
        passed=False,
        results=[
            {"rule_id": RULE, "kind": "pass_rate", "on_fail": "block", "passed": False},
            {"rule_id": "warn", "kind": "pass_rate", "on_fail": "warn", "passed": False},
        ],
    )
    respx.get(f"{BASE}/release-checks/latest").mock(return_value=_latest(1, failed))
    publish = respx.post(f"{BASE}/publish").mock(return_value=httpx.Response(200, json=VERSION))
    io = FakeIo()

    assert run_agents(["agents", "publish", AGENT], io) == EXIT_FAILED

    assert publish.call_count == 0
    assert any(RULE in line for line in io.lines)
    assert not any("warn" in line for line in io.lines if line.startswith("- "))
    assert "--override-reason" in io.lines[-1]


@respx.mock
def test_the_override_reason_is_sent_and_published() -> None:
    failed = _check("completed", passed=False)
    respx.get(f"{BASE}/release-checks/latest").mock(return_value=_latest(1, failed))
    publish = respx.post(f"{BASE}/publish").mock(
        return_value=httpx.Response(200, json={"version": 4, "override_reason": "urgent fix"})
    )
    io = FakeIo()
    argv = ["agents", "publish", AGENT, "--override-reason", "urgent fix"]

    assert run_agents(argv, io) == EXIT_OK

    assert _bodies(publish) == [{"override_reason": "urgent fix"}]
    assert "Published v4 with an override." in io.lines


@respx.mock
def test_a_server_refusal_by_readiness_exits_one_with_its_message() -> None:
    respx.get(f"{BASE}/release-checks/latest").mock(return_value=_latest(0))
    respx.post(f"{BASE}/publish").mock(
        return_value=httpx.Response(
            422,
            json={"error": {"code": "not_ready", "message": "Connect a model provider."}},
        )
    )
    io = FakeIo()

    assert run_agents(["agents", "publish", AGENT], io) == EXIT_FAILED
    assert io.lines[0] == "Connect a model provider."


@respx.mock
def test_a_network_error_exits_two() -> None:
    respx.get(f"{BASE}/release-checks/latest").mock(side_effect=httpx.ConnectError("down"))
    io = FakeIo()

    assert run_agents(["agents", "publish", AGENT], io) == EXIT_USAGE


@respx.mock
def test_deploy_imports_a_new_agent_and_can_publish_it() -> None:
    imported = respx.post(f"{API}/v1/agent-specs/import").mock(
        return_value=httpx.Response(
            200, json={"agent": {"id": AGENT, "name": "Support"}, "warnings": ["Check tools."]}
        )
    )
    respx.get(f"{BASE}/release-checks/latest").mock(return_value=_latest(0))
    publish = respx.post(f"{BASE}/publish").mock(return_value=httpx.Response(200, json=VERSION))
    io = FakeIo(files={"a.agent.yaml": "kind: Agent\n"})

    assert run_agents(["agents", "deploy", "a.agent.yaml", "--publish"], io) == EXIT_OK

    assert _bodies(imported)[0]["document"] == "kind: Agent\n"
    assert f"Imported agent Support ({AGENT})." in io.lines
    assert publish.call_count == 1


@respx.mock
def test_deploy_without_publish_stops_at_the_draft() -> None:
    respx.post(f"{API}/v1/agent-specs/import").mock(
        return_value=httpx.Response(200, json={"agent": {"id": AGENT, "name": "Support"}})
    )
    publish = respx.post(f"{BASE}/publish").mock(return_value=httpx.Response(200, json=VERSION))
    io = FakeIo(files={"a.yaml": "kind: Agent\n"})

    assert run_agents(["agents", "deploy", "a.yaml"], io) == EXIT_OK
    assert publish.call_count == 0


@respx.mock
def test_deploy_updates_a_named_agent_and_publishes_it() -> None:
    saved = respx.put(f"{BASE}/spec/draft").mock(
        return_value=httpx.Response(200, json={"content_hash": "sha256:abc", "warnings": []})
    )
    imported = respx.post(f"{API}/v1/agent-specs/import").mock(return_value=httpx.Response(200))
    respx.get(f"{BASE}/release-checks/latest").mock(return_value=_latest(0))
    respx.post(f"{BASE}/publish").mock(return_value=httpx.Response(200, json=VERSION))
    io = FakeIo(files={"a.yaml": "kind: Agent\n"})
    argv = ["agents", "deploy", "a.yaml", "--agent", AGENT, "--publish"]

    assert run_agents(argv, io) == EXIT_OK

    assert _bodies(saved)[0]["document"] == "kind: Agent\n"
    assert imported.call_count == 0
    assert f"Updated the draft of agent {AGENT} (sha256:abc)." in io.lines


@respx.mock
def test_publishing_a_tool_document_is_a_usage_error() -> None:
    respx.post(f"{API}/v1/agent-specs/import").mock(
        return_value=httpx.Response(200, json={"agent": None, "tools": [{"key": "lookup"}]})
    )
    io = FakeIo(files={"t.yaml": "kind: Tool\n"})

    assert run_agents(["agents", "deploy", "t.yaml", "--publish"], io) == EXIT_USAGE
    assert "Created tool lookup (off until you test it)." in io.lines
