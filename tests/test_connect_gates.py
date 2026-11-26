"""``hiro_ai.connect`` phases 2-3: code tools, managed tools, guardrails, approvals, reports."""

from __future__ import annotations

import asyncio
import dataclasses
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
import pytest

from hiro_ai.connect import ToolCallRefused
from hiro_ai.connect._agent import ConnectedAgent
from hiro_ai.connect._cache import cache_path, read_cache
from hiro_ai.connect._tools import describe, describe_all

AGENT = "agent_123"
BASE = "https://api.example.test"
TOOL = {
    "key": "slack_get_message",
    "name": "slack_get_message",
    "description": "Read one Slack message.",
    "input_schema": {"type": "object", "properties": {"channel": {"type": "string"}}},
}

Handler = Callable[[httpx.Request], httpx.Response]


def _config(**overrides: Any) -> dict[str, Any]:
    body: dict[str, Any] = {
        "agent_id": AGENT,
        "version": 3,
        "instructions": "Be kind.",
        "variables": {},
        "tools": [TOOL],
        "guardrails": None,
        "approval_rules": [],
        "approval_timeout_seconds": 600,
        "fail_modes": {"guardrails": "open", "approvals": "closed"},
        "gateway": {"enabled": False},
    }
    body.update(overrides)
    return body


class Server:
    """A fake Xiakra: serves ``config`` and records every other request."""

    def __init__(self, config: dict[str, Any], routes: dict[str, Any] | None = None) -> None:
        self.config = config
        self.routes = routes or {}
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path.endswith("/config"):
            return httpx.Response(200, json=self.config, headers={"ETag": 'W/"c:3"'})
        self.requests.append(request)
        for suffix, answer in self.routes.items():
            if path.endswith(suffix):
                result = answer(request) if callable(answer) else answer
                if isinstance(result, httpx.Response):
                    return result
                return httpx.Response(200, json=result)
        return httpx.Response(200, json={})

    def bodies(self, suffix: str) -> list[dict[str, Any]]:
        return [
            json.loads(request.content or b"{}")
            for request in self.requests
            if request.url.path.endswith(suffix)
        ]


def _agent(tmp_path: Path, server: Server, **kwargs: Any) -> ConnectedAgent:
    agent = ConnectedAgent(
        agent_id=AGENT,
        api_key="sk_test",
        base_url=BASE,
        fallback_instructions="From code.",
        poll_seconds=30,
        cache_dir=tmp_path,
        transport=httpx.MockTransport(server),
        start_polling=False,
        **kwargs,
    )
    agent._sleep = lambda _seconds: None
    return agent


def _down(request: httpx.Request) -> httpx.Response:
    raise httpx.ConnectError("down", request=request)


# --- config, cache ----------------------------------------------------------------------


def test_tools_rules_and_gates_are_served_and_cached(tmp_path: Path) -> None:
    rules = [{"tool_pattern": "refund_*", "outcome": "require_approval"}]
    server = Server(_config(approval_rules=rules, guardrails={"blocked_patterns": ["x"]}))
    agent = _agent(tmp_path, server)

    assert [tool.key for tool in agent.tools] == ["slack_get_message"]
    assert agent.approval_rules == rules
    assert agent.guardrails_configured is True
    cached = read_cache(cache_path(tmp_path, AGENT), AGENT)
    assert cached is not None and cached.approval_rules == rules and cached.tools == [TOOL]


def test_a_phase_one_cache_still_reads(tmp_path: Path) -> None:
    path = cache_path(tmp_path, AGENT)
    path.write_text(
        json.dumps(
            {
                "agent_id": AGENT,
                "version": 1,
                "etag": "e",
                "instructions": "Old.",
                "variables": {},
                "fetched_at": "",
            }
        )
    )
    cached = read_cache(path, AGENT)
    assert cached is not None
    assert (cached.tools, cached.approval_rules, cached.guardrails) == ([], [], None)
    assert cached.fail_modes == {"guardrails": "open", "approvals": "closed"}


# --- phase 2: describing and reporting code tools ---------------------------------------


def lookup_order(order_id: str, include_items: bool = False) -> str:
    """Find an order by id."""
    return order_id


@dataclasses.dataclass
class FakeFunctionTool:
    name: str
    description: str
    params_json_schema: dict[str, Any]
    on_invoke_tool: Callable[[Any, str], Any]


def test_tools_are_described_from_their_schemas() -> None:
    function = describe(lookup_order)
    openai = describe(
        {"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}
    )
    anthropic = describe({"name": "a", "description": "A.", "input_schema": {"type": "object"}})
    agents_sdk = describe(FakeFunctionTool("g", "G.", {"type": "object"}, lambda c, r: None))

    assert function is not None and function.description == "Find an order by id."
    assert function.input_schema == {
        "type": "object",
        "properties": {"order_id": {"type": "string"}, "include_items": {"type": "boolean"}},
        "required": ["order_id"],
    }
    assert (openai and openai.framework, anthropic and anthropic.framework) == (
        "openai",
        "anthropic",
    )
    assert agents_sdk is not None and agents_sdk.framework == "openai-agents"
    assert describe(42) is None
    assert [spec.name for spec in describe_all([lookup_order, lookup_order, 42])] == [
        "lookup_order"
    ]


def test_register_tools_sends_schemas_only(tmp_path: Path) -> None:
    server = Server(_config())
    agent = _agent(tmp_path, server)

    assert agent.register_tools([lookup_order]) == 1

    (body,) = server.bodies("/code-tools")
    assert body == {
        "tools": [
            {
                "name": "lookup_order",
                "description": "Find an order by id.",
                "input_schema": describe(lookup_order).input_schema,  # type: ignore[union-attr]
                "framework": "python",
            }
        ]
    }


def test_register_tools_never_raises(tmp_path: Path) -> None:
    server = Server(_config(), {"/code-tools": httpx.Response(403, json={"error": {}})})
    agent = _agent(tmp_path, server)
    assert agent.register_tools([lookup_order]) == 0


# --- phase 3: guardrails ----------------------------------------------------------------


def test_without_guardrails_a_check_allows_without_calling_xiakra(tmp_path: Path) -> None:
    server = Server(_config())
    verdict = _agent(tmp_path, server).check_input("hello")
    assert verdict.allowed and verdict.decision == "allow"
    assert server.bodies("/guardrails/check") == []


def test_a_guardrail_verdict_and_redaction_come_back(tmp_path: Path) -> None:
    server = Server(
        _config(guardrails={"pii_action": "redact"}),
        {"/guardrails/check": {"decision": "redact", "reasons": ["pii"], "redacted_text": "[x]"}},
    )
    agent = _agent(tmp_path, server, capture_content=False)

    verdict = agent.check_output("my card is 4242")

    assert verdict.allowed and verdict.text("my card is 4242") == "[x]"
    assert server.bodies("/guardrails/check") == [
        {"stage": "output", "text": "my card is 4242", "capture_content": False}
    ]


@pytest.mark.parametrize(("mode", "decision"), [("open", "allow"), ("closed", "block")])
def test_an_unreachable_guardrail_follows_its_fail_mode(
    tmp_path: Path, mode: str, decision: str
) -> None:
    server = Server(
        _config(guardrails={}, fail_modes={"guardrails": mode, "approvals": "closed"}),
        {"/guardrails/check": _down},
    )
    verdict = _agent(tmp_path, server).check_input("hi")
    assert (verdict.decision, verdict.skipped) == (decision, True)


# --- phase 3: approvals -----------------------------------------------------------------

HELD = [{"tool_pattern": "issue_*", "outcome": "require_approval"}]


def test_a_call_no_rule_names_runs_without_a_network_call(tmp_path: Path) -> None:
    server = Server(_config(approval_rules=HELD))
    decision = _agent(tmp_path, server).guard_tool_call("lookup_order", {"id": 1})
    assert decision.allowed and decision.decision == "allow"
    assert server.bodies("/tool-calls/check") == []


def test_a_held_call_waits_for_the_approval(tmp_path: Path) -> None:
    statuses = iter(["pending", "pending", "approved"])
    server = Server(
        _config(approval_rules=HELD),
        {
            "/tool-calls/check": {"decision": "pending", "approval_id": "ap_1"},
            "/approvals/ap_1": lambda request: {"status": next(statuses)},
        },
    )
    decision = _agent(tmp_path, server).guard_tool_call("issue_refund", {"amount": 5})

    assert (decision.allowed, decision.decision, decision.approval_id) == (
        True,
        "approved",
        "ap_1",
    )
    assert server.bodies("/tool-calls/check")[0]["arguments"] == {"amount": 5}


@pytest.mark.parametrize(("status", "decision"), [("denied", "rejected"), ("expired", "expired")])
def test_a_rejected_or_expired_approval_refuses(tmp_path: Path, status: str, decision: str) -> None:
    server = Server(
        _config(approval_rules=HELD),
        {
            "/tool-calls/check": {"decision": "pending", "approval_id": "ap_1"},
            "/approvals/ap_1": {"status": status},
        },
    )
    result = _agent(tmp_path, server).guard_tool_call("issue_refund")
    assert (result.allowed, result.decision) == (False, decision)


def test_an_unanswered_approval_times_out_and_refuses(tmp_path: Path) -> None:
    server = Server(
        _config(approval_rules=HELD),
        {
            "/tool-calls/check": {"decision": "pending", "approval_id": "ap_1"},
            "/approvals/ap_1": {"status": "pending"},
        },
    )
    result = _agent(tmp_path, server).guard_tool_call("issue_refund", timeout=0)
    assert (result.allowed, result.decision) == (False, "timeout")


@pytest.mark.parametrize(("mode", "allowed"), [("closed", False), ("open", True)])
def test_an_unreachable_approval_follows_its_fail_mode(
    tmp_path: Path, mode: str, allowed: bool
) -> None:
    server = Server(
        _config(approval_rules=HELD, fail_modes={"guardrails": "open", "approvals": mode}),
        {"/tool-calls/check": _down},
    )
    assert _agent(tmp_path, server).guard_tool_call("issue_refund").allowed is allowed


def test_a_denied_call_carries_the_rule_reason(tmp_path: Path) -> None:
    server = Server(
        _config(approval_rules=HELD),
        {"/tool-calls/check": {"decision": "deny", "reason": "Refunds are off."}},
    )
    result = _agent(tmp_path, server).guard_tool_call("issue_refund")
    assert (result.allowed, result.reason) == (False, "Refunds are off.")


# --- phase 3: gated tools ---------------------------------------------------------------


def _denying(tmp_path: Path) -> tuple[ConnectedAgent, Server]:
    server = Server(
        _config(approval_rules=HELD), {"/tool-calls/check": {"decision": "deny", "reason": "No."}}
    )
    return _agent(tmp_path, server), server


def test_a_gated_function_is_not_run_when_refused(tmp_path: Path) -> None:
    agent, server = _denying(tmp_path)
    ran: list[int] = []

    def issue_refund(amount: int) -> str:
        ran.append(amount)
        return "done"

    gated = agent.gate(issue_refund)

    assert gated(5) == "Tool call refused: No."
    assert ran == []
    assert server.bodies("/tool-calls/check")[0]["arguments"] == {"amount": 5}


def test_a_gated_function_can_raise_instead(tmp_path: Path) -> None:
    agent, _ = _denying(tmp_path)

    def issue_refund() -> str:
        return "done"

    with pytest.raises(ToolCallRefused):
        agent.gate(issue_refund, on_refuse="raise")()


def test_an_allowed_async_function_runs(tmp_path: Path) -> None:
    agent = _agent(tmp_path, Server(_config(approval_rules=HELD)))

    async def lookup(order_id: str) -> str:
        return f"order {order_id}"

    assert asyncio.run(agent.gate(lookup)("7")) == "order 7"


def test_an_openai_agents_tool_is_gated_on_invoke(tmp_path: Path) -> None:
    agent, _ = _denying(tmp_path)
    ran: list[str] = []

    async def original(_context: Any, raw: str) -> str:
        ran.append(raw)
        return "ran"

    gated = agent.gate(FakeFunctionTool("issue_refund", "Refund.", {}, original))

    assert asyncio.run(gated.on_invoke_tool(None, '{"amount": 5}')) == "Tool call refused: No."
    assert ran == []


def test_an_unknown_tool_shape_cannot_be_gated_silently(tmp_path: Path) -> None:
    agent = _agent(tmp_path, Server(_config()))
    with pytest.raises(TypeError):
        agent.gate(object())


# --- phase 3: managed tools -------------------------------------------------------------


def test_a_managed_tool_runs_in_xiakra(tmp_path: Path) -> None:
    server = Server(_config(), {"/tools/slack_get_message/invoke": {"output": "hello"}})
    agent = _agent(tmp_path, server)

    assert agent.tool("slack_get_message")(channel="C1") == "hello"
    assert server.bodies("/invoke") == [{"arguments": {"channel": "C1"}, "approval_id": None}]
    assert agent.tools[0].openai_schema()["function"]["parameters"] == TOOL["input_schema"]


def test_a_held_managed_tool_passes_its_approval(tmp_path: Path) -> None:
    server = Server(
        _config(approval_rules=[{"tool_pattern": "slack_*", "outcome": "require_approval"}]),
        {
            "/tool-calls/check": {"decision": "pending", "approval_id": "ap_9"},
            "/approvals/ap_9": {"status": "approved"},
            "/invoke": {"output": "ok"},
        },
    )
    agent = _agent(tmp_path, server)

    assert agent.tool("slack_get_message")(channel="C1") == "ok"
    assert server.bodies("/invoke")[0]["approval_id"] == "ap_9"


def test_a_managed_tool_failure_is_readable(tmp_path: Path) -> None:
    server = Server(
        _config(),
        {"/invoke": httpx.Response(409, json={"error": {"message": "Slack is not connected."}})},
    )
    output = _agent(tmp_path, server).tool("slack_get_message")(channel="C1")
    assert output == "Tool call failed: Slack is not connected."


def test_an_unserved_managed_tool_is_refused_locally(tmp_path: Path) -> None:
    server = Server(_config(tools=[]))
    agent = _agent(tmp_path, server)
    with pytest.raises(KeyError):
        agent.tool("slack_get_message")
    assert agent._invoke_managed("slack_get_message", {}).startswith("Tool call refused")


# --- phase 3: instance report -----------------------------------------------------------


def test_the_instance_report_lists_only_the_gates_this_process_applies(tmp_path: Path) -> None:
    server = Server(_config(approval_rules=HELD))
    agent = _agent(tmp_path, server)
    agent.register_tools([lookup_order])

    assert agent.report_instance() is True
    agent.gate(lookup_order)
    agent.check_input("hi")
    assert agent.report_instance() is True

    first, second = server.bodies("/instance")
    assert first["enforced_gates"] == []
    assert first["frameworks"] == ["python"]
    assert first["sdk_language"] == "python"
    assert second["enforced_gates"] == ["approvals", "guardrails"]


def test_concurrent_reports_end_with_the_latest_state(tmp_path: Path) -> None:
    import threading
    import time as clock

    order: list[list[str]] = []

    def slow_first(request: httpx.Request) -> dict[str, Any]:
        body = json.loads(request.content)
        if body["enforced_gates"] == ["approvals"]:
            clock.sleep(0.05)
        order.append(body["enforced_gates"])
        return {}

    server = Server(_config(), {"/instance": slow_first})
    agent = _agent(tmp_path, server)
    agent._enforcing.add("approvals")
    first = threading.Thread(target=agent.report_instance)
    first.start()
    clock.sleep(0.01)
    agent._enforcing.add("guardrails")
    agent.report_instance()
    first.join()

    assert order[-1] == ["approvals", "guardrails"]
