"""Receipts, incidents, policy, approvals inbox and bulk agents, over a recording transport."""

from __future__ import annotations

import json

import httpx
import respx

from hiro_ai.client import AsyncClient, Client

BASE_URL = "https://api.test"
AGENT = "00000000-0000-4000-8000-000000000001"
TEAM = "00000000-0000-4000-8000-000000000002"


def _client() -> Client:
    return Client(api_key="hiro_sk_test", base_url=BASE_URL)


def _calls() -> list[tuple[str, str, bytes]]:
    return [(c.request.method, str(c.request.url), c.request.content) for c in respx.calls]


@respx.mock
def test_receipts_export_returns_the_csv_text() -> None:
    respx.get(f"{BASE_URL}/v1/receipts/export").mock(
        return_value=httpx.Response(
            200, text="id,tool\n1,send\n", headers={"content-type": "text/csv"}
        )
    )

    assert _client().receipts.export(outcome="denied", until="2026-02-01") == "id,tool\n1,send\n"
    url = str(respx.calls[0].request.url)
    assert "outcome=denied" in url and "to=2026-02-01" in url


@respx.mock
def test_receipts_urls() -> None:
    respx.route().mock(return_value=httpx.Response(200, json={}))
    client = _client()
    client.receipts.list(limit=5, agent_id=AGENT, since="2026-01-01")
    client.agent(AGENT).runs.receipts("r1")

    first, second = _calls()
    assert first[0] == "GET"
    assert first[1].startswith(f"{BASE_URL}/v1/receipts?")
    assert "from=2026-01-01" in first[1] and "limit=5" in first[1]
    assert second[1] == f"{BASE_URL}/v1/agents/{AGENT}/runs/r1/receipts"


@respx.mock
def test_agents_bulk_sends_ids_or_team() -> None:
    respx.post(f"{BASE_URL}/v1/agents/bulk").mock(return_value=httpx.Response(200, json={}))
    client = _client()
    client.agents.bulk("pause", agent_ids=[AGENT])
    client.agents.bulk("archive", team_id=TEAM)

    bodies = [json.loads(c[2]) for c in _calls()]
    assert bodies == [
        {"action": "pause", "agent_ids": [AGENT]},
        {"action": "archive", "team_id": TEAM},
    ]


@respx.mock
def test_approvals_inbox_list_and_decide_leave_token_routes_alone() -> None:
    respx.route().mock(return_value=httpx.Response(200, json={}))
    client = _client()
    client.approvals.list(status="pending", older_than_minutes=30)
    client.approvals.decide("a1", "edit", edited_action={"name": "send", "args": {}}, note="ok")
    client.approvals.decide("a2", "deny")
    client.approvals.get("tok")

    calls = _calls()
    assert calls[0][1] == f"{BASE_URL}/v1/approvals?status=pending&older_than_minutes=30"
    assert calls[1][:2] == ("POST", f"{BASE_URL}/v1/approvals/a1/decide")
    assert json.loads(calls[1][2]) == {
        "decision": "edit",
        "edited_action": {"name": "send", "args": {}},
        "note": "ok",
    }
    assert json.loads(calls[2][2]) == {"decision": "deny"}
    assert calls[3][1] == f"{BASE_URL}/v1/approvals/tok"


@respx.mock
def test_incidents_crud_notes_and_controls() -> None:
    respx.route().mock(return_value=httpx.Response(200, json={}))
    client = _client()
    client.incidents.list(status="open")
    client.incidents.create("Outage", "high")
    client.incidents.get("i1")
    client.incidents.update("i1", {"status": "resolved"})
    client.incidents.add_note("i1", "rolled back")
    client.incidents.delete("i1")
    client.incidents.controls()
    client.incidents.set_controls({"agents_paused": True, "agents_paused_reason": "drill"})

    got = [(m, u.removeprefix(BASE_URL)) for m, u, _ in _calls()]
    assert got == [
        ("GET", "/v1/incidents?status=open"),
        ("POST", "/v1/incidents"),
        ("GET", "/v1/incidents/i1"),
        ("PATCH", "/v1/incidents/i1"),
        ("POST", "/v1/incidents/i1/notes"),
        ("DELETE", "/v1/incidents/i1"),
        ("GET", "/v1/incidents/controls"),
        ("PUT", "/v1/incidents/controls"),
    ]
    bodies = [json.loads(c[2]) if c[2] else None for c in _calls()]
    assert bodies[1] == {"title": "Outage", "severity": "high"}
    assert bodies[4] == {"body": "rolled back"}
    assert bodies[7] == {"agents_paused": True, "agents_paused_reason": "drill"}


@respx.mock
def test_operations_stop_jobs_and_tool_switches() -> None:
    respx.route().mock(return_value=httpx.Response(200, json={}))
    client = _client()
    client.operations.overview()
    client.operations.stop_jobs()
    client.operations.tool_switches.list()
    client.operations.tool_switches.turn_off("slack_*", reason="drill")
    client.operations.tool_switches.turn_on("s1")

    got = [(m, u.removeprefix(BASE_URL)) for m, u, _ in _calls()]
    assert got == [
        ("GET", "/v1/operations"),
        ("POST", "/v1/operations/stop-jobs"),
        ("GET", "/v1/operations/tool-switches"),
        ("POST", "/v1/operations/tool-switches"),
        ("DELETE", "/v1/operations/tool-switches/s1"),
    ]
    assert json.loads(_calls()[3][2]) == {"tool_pattern": "slack_*", "reason": "drill"}


@respx.mock
def test_plan_and_workflow_estimates() -> None:
    respx.route().mock(return_value=httpx.Response(200, json={}))
    agent = _client().agent(AGENT)
    agent.plans.estimate("p1")
    agent.workflow.estimate()

    got = [(m, u.removeprefix(BASE_URL)) for m, u, _ in _calls()]
    assert got == [
        ("GET", f"/v1/agents/{AGENT}/plans/p1/estimate"),
        ("GET", f"/v1/agents/{AGENT}/workflow/estimate"),
    ]


@respx.mock
def test_policy_rules_agent_rules_and_dry_run() -> None:
    respx.route().mock(return_value=httpx.Response(200, json={}))
    client = _client()
    client.policy.list(scope="agent", agent_id=AGENT)
    client.policy.create({"name": "n", "outcome": "deny", "scope": "workspace"})
    client.policy.update("r1", {"enabled": False})
    client.policy.delete("r1")
    client.policy.agent_rules(AGENT)
    client.policy.dry_run({"against_no_rules": True, "limit": 10})

    got = [(m, u.removeprefix(BASE_URL)) for m, u, _ in _calls()]
    assert got == [
        ("GET", f"/v1/policy/rules?scope=agent&agent_id={AGENT}"),
        ("POST", "/v1/policy/rules"),
        ("PATCH", "/v1/policy/rules/r1"),
        ("DELETE", "/v1/policy/rules/r1"),
        ("GET", f"/v1/policy/agents/{AGENT}/rules"),
        ("POST", "/v1/policy/dry-run"),
    ]


@respx.mock
async def test_async_client_reaches_the_same_governance_routes() -> None:
    respx.route().mock(return_value=httpx.Response(200, json={"ok": True}))
    client = AsyncClient(api_key="hiro_sk_test", base_url=BASE_URL)

    assert await client.incidents.controls() == {"ok": True}
    assert await client.agents.bulk("resume", team_id=TEAM) == {"ok": True}
    assert await client.policy.agent_rules(AGENT) == {"ok": True}
    assert await client.approvals.list() == {"ok": True}
    assert len(respx.calls) == 4
