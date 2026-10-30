"""``hiro agents activate | enable-tool`` and ``deploy --tools --activate`` against a mocked API.

ClickUp 14ze67xdcdc: a deploy must finish without the console, in the server's order (tools
tested and on, then publish, then activate), and a tool's identity secret comes from the
environment and is never printed.
"""

from __future__ import annotations

import json

import httpx
import pytest
import respx

from hiro_ai.agents_cli.run import EXIT_FAILED, EXIT_OK, EXIT_USAGE, run_agents
from tools_cli_support import API, ENV, FakeIo

AGENT = "11111111-0000-4000-8000-000000000001"
TOOL = "44444444-0000-4000-8000-000000000004"
SECRET = "s" * 40
SECRET_ENV = "PLANNER_IDENTITY_SECRET"
TOOLS = f"{API}/v1/tools"
CONFIG = {"method": "GET", "url": "https://api.hiro.example/calls/{id}", "identity_secret": None}
ATTESTATION = "attested.config"


def _bodies(route: respx.Route) -> list[dict]:
    return [json.loads(call.request.content) for call in route.calls]


def _tool_routes(*, ok: bool = True) -> tuple[respx.Route, respx.Route]:
    respx.get(TOOLS).mock(
        return_value=httpx.Response(200, json=[{"id": TOOL, "key": "lookup_call"}])
    )
    respx.get(f"{TOOLS}/{TOOL}").mock(
        return_value=httpx.Response(200, json={"id": TOOL, "key": "lookup_call", "config": CONFIG})
    )
    updated = respx.patch(f"{TOOLS}/{TOOL}").mock(
        return_value=httpx.Response(200, json={"id": TOOL, "key": "lookup_call"})
    )
    result = (
        {"ok": True, "output": "200 OK", "test_attestation": ATTESTATION}
        if ok
        else {"ok": False, "output": "401 Unauthorized", "test_attestation": None}
    )
    tested = respx.post(f"{TOOLS}/{TOOL}/test").mock(return_value=httpx.Response(200, json=result))
    return updated, tested


@respx.mock
def test_enable_tool_sets_the_secret_from_the_environment_tests_and_turns_it_on() -> None:
    updated, tested = _tool_routes()
    io = FakeIo(env={**ENV, SECRET_ENV: SECRET})

    argv = ["agents", "enable-tool", "lookup_call", "--args", '{"id": "42"}']
    assert run_agents([*argv, "--secret-env", SECRET_ENV], io) == EXIT_OK

    secret_patch, activate_patch = _bodies(updated)
    assert secret_patch["config"]["identity_secret"] == SECRET
    assert _bodies(tested) == [{"arguments": {"id": "42"}}]
    assert activate_patch == {"is_active": True, "test_attestation": ATTESTATION}
    assert SECRET not in "\n".join(io.lines)


@respx.mock
def test_a_failed_test_leaves_the_tool_off() -> None:
    updated, _ = _tool_routes(ok=False)
    io = FakeIo()

    assert run_agents(["agents", "enable-tool", "lookup_call"], io) == EXIT_FAILED

    assert updated.call_count == 0
    assert any("did not pass" in line for line in io.lines)


@respx.mock
def test_an_unset_secret_variable_changes_nothing() -> None:
    updated, tested = _tool_routes()
    io = FakeIo()

    argv = ["agents", "enable-tool", "lookup_call", "--secret-env", SECRET_ENV]
    assert run_agents(argv, io) == EXIT_FAILED

    assert updated.call_count == 0 and tested.call_count == 0
    assert SECRET_ENV in io.lines[-1]


@respx.mock
def test_activate_sets_the_agent_active() -> None:
    route = respx.patch(f"{API}/v1/agents/{AGENT}").mock(
        return_value=httpx.Response(200, json={"id": AGENT, "name": "Planner"})
    )
    io = FakeIo()

    assert run_agents(["agents", "activate", AGENT], io) == EXIT_OK
    assert _bodies(route) == [{"status": "active"}]
    assert "Activated Planner." in io.lines


@respx.mock
def test_deploy_turns_tools_on_then_publishes_then_activates() -> None:
    order: list[str] = []

    def record(name: str, response: httpx.Response):
        def side_effect(_request: httpx.Request) -> httpx.Response:
            order.append(name)
            return response

        return side_effect

    respx.post(f"{API}/v1/agent-specs/import").mock(
        side_effect=record(
            "import", httpx.Response(200, json={"agent": {"id": AGENT, "name": "Planner"}})
        )
    )
    updated, tested = _tool_routes()
    tested.side_effect = record(
        "test", httpx.Response(200, json={"ok": True, "output": "", "test_attestation": "a"})
    )
    respx.get(f"{API}/v1/agents/{AGENT}/release-checks/latest").mock(
        return_value=httpx.Response(200, json={"active_rules": 0, "check": None})
    )
    respx.post(f"{API}/v1/agents/{AGENT}/publish").mock(
        side_effect=record("publish", httpx.Response(200, json={"version": 1}))
    )
    respx.patch(f"{API}/v1/agents/{AGENT}").mock(
        side_effect=record("activate", httpx.Response(200, json={"id": AGENT}))
    )
    tools_file = json.dumps({"lookup_call": {"args": {"id": "42"}, "secret_env": SECRET_ENV}})
    io = FakeIo(
        files={"a.agent.yaml": "kind: Agent\n", "tools.json": tools_file},
        env={**ENV, SECRET_ENV: SECRET},
    )

    argv = ["agents", "deploy", "a.agent.yaml", "--tools", "tools.json", "--publish", "--activate"]
    assert run_agents(argv, io) == EXIT_OK

    assert order == ["import", "test", "publish", "activate"]
    assert _bodies(updated)[-1]["is_active"] is True
    assert SECRET not in "\n".join(io.lines)


@pytest.mark.parametrize(
    "argv",
    [
        ["agents", "deploy", "a.yaml", "--activate"],
        ["agents", "activate"],
        ["agents", "enable-tool", "lookup_call", "--secret-env"],
    ],
)
def test_bad_headless_command_lines_print_usage(argv: list[str]) -> None:
    io = FakeIo()
    assert run_agents(argv, io) == EXIT_USAGE


def test_enable_tool_refuses_arguments_that_are_not_strings() -> None:
    io = FakeIo()
    argv = ["agents", "enable-tool", "lookup_call", "--args", '{"id": 42}']
    assert run_agents(argv, io) == EXIT_USAGE


@respx.mock
def test_deploy_turns_on_the_renamed_tool_it_created_not_an_older_namesake() -> None:
    renamed = "55555555-0000-4000-8000-000000000005"
    respx.post(f"{API}/v1/agent-specs/import").mock(
        return_value=httpx.Response(
            200,
            json={
                "agent": {"id": AGENT, "name": "Planner"},
                "tools": [{"id": renamed, "key": "lookup_call_2"}],
            },
        )
    )
    respx.get(TOOLS).mock(
        return_value=httpx.Response(
            200, json=[{"id": TOOL, "key": "lookup_call"}, {"id": renamed, "key": "lookup_call_2"}]
        )
    )
    older = respx.patch(f"{TOOLS}/{TOOL}").mock(return_value=httpx.Response(200, json={}))
    ours = respx.patch(f"{TOOLS}/{renamed}").mock(return_value=httpx.Response(200, json={}))
    respx.post(f"{TOOLS}/{renamed}/test").mock(
        return_value=httpx.Response(200, json={"ok": True, "output": "", "test_attestation": "a"})
    )
    io = FakeIo(
        files={"a.agent.yaml": "kind: Agent\n", "tools.json": '{"lookup_call": {}}'},
    )

    assert run_agents(["agents", "deploy", "a.agent.yaml", "--tools", "tools.json"], io) == EXIT_OK

    assert older.call_count == 0
    assert _bodies(ours) == [{"is_active": True, "test_attestation": "a"}]
    assert "Tested lookup_call_2 and turned it on." in io.lines
