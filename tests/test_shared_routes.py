"""Shared connections, keys, skill pins, duplicate and templates, over a recording transport."""

from __future__ import annotations

import json
from typing import Any

import httpx
import respx

from hiro_ai.client import Client

BASE_URL = "https://api.test"
AGENT = "00000000-0000-4000-8000-000000000001"
TEAM = "00000000-0000-4000-8000-000000000002"


def _client() -> Client:
    return Client(api_key="hiro_sk_test", base_url=BASE_URL)


def _sent() -> list[tuple[str, str, Any]]:
    return [
        (
            c.request.method,
            str(c.request.url).removeprefix(BASE_URL),
            json.loads(c.request.content) if c.request.content else None,
        )
        for c in respx.calls
    ]


@respx.mock
def test_workspace_team_and_agent_credential_routes() -> None:
    respx.route().mock(return_value=httpx.Response(200, json={}))
    client = _client()
    keys = client.connectors.keys
    keys.all()
    keys.rotate("openai", "k2", expires_at="2027-01-01T00:00:00Z")
    keys.set_expiry("openai", None)
    team = keys.team(TEAM)
    team.list()
    team.set("openai", "k", base_url="https://x.test")
    team.rotate("openai", "k3", api_secret="s")
    team.set_expiry("openai", "2027-02-01T00:00:00Z")
    team.delete("openai")
    agent_keys = client.agent(AGENT).connections.keys
    agent_keys.rotate("openai", "k4")
    agent_keys.set_expiry("openai", None)

    team_path = f"/v1/connectors/teams/{TEAM}/keys"
    agent_path = f"/v1/agents/{AGENT}/integration-keys"
    assert _sent() == [
        ("GET", "/v1/connectors/keys/all", None),
        (
            "POST",
            "/v1/connectors/keys/openai/rotate",
            {"api_key": "k2", "expires_at": "2027-01-01T00:00:00Z"},
        ),
        ("PUT", "/v1/connectors/keys/openai/expiry", {"expires_at": None}),
        ("GET", team_path, None),
        ("PUT", f"{team_path}/openai", {"api_key": "k", "base_url": "https://x.test"}),
        ("POST", f"{team_path}/openai/rotate", {"api_key": "k3", "api_secret": "s"}),
        ("PUT", f"{team_path}/openai/expiry", {"expires_at": "2027-02-01T00:00:00Z"}),
        ("DELETE", f"{team_path}/openai", None),
        ("POST", f"{agent_path}/openai/rotate", {"api_key": "k4"}),
        ("PUT", f"{agent_path}/openai/expiry", {"expires_at": None}),
    ]


@respx.mock
def test_shared_connection_routes() -> None:
    respx.route().mock(return_value=httpx.Response(200, json={}))
    shared = _client().connectors.shared
    shared.create({"provider": "slack", "scope": "workspace", "access_token": "t"})
    shared.authorize("slack", "team", team_id=TEAM)
    shared.update("c1", {"name": "Support"})
    shared.delete("c1")
    assert _sent() == [
        (
            "POST",
            "/v1/connectors/shared",
            {"provider": "slack", "scope": "workspace", "access_token": "t"},
        ),
        ("POST", f"/v1/connectors/shared/slack/authorize?scope=team&team_id={TEAM}", None),
        ("PATCH", "/v1/connectors/shared/c1", {"name": "Support"}),
        ("DELETE", "/v1/connectors/shared/c1", None),
    ]


@respx.mock
def test_skill_versions_pins_duplicate_and_workflow_template() -> None:
    respx.route().mock(return_value=httpx.Response(200, json={}))
    client = _client()
    client.skills.versions("s1")
    agent = client.agent(AGENT)
    agent.skill_pins.list()
    agent.skill_pins.pin("s1", 2)
    agent.skill_pins.unpin("s1")
    agent.duplicate()
    agent.workflow.from_template("t1")
    assert _sent() == [
        ("GET", "/v1/skills/s1/versions", None),
        ("GET", f"/v1/agents/{AGENT}/skill-pins", None),
        ("PUT", f"/v1/agents/{AGENT}/skill-pins/s1", {"version": 2}),
        ("DELETE", f"/v1/agents/{AGENT}/skill-pins/s1", None),
        ("POST", f"/v1/agents/{AGENT}/duplicate", None),
        ("POST", f"/v1/agents/{AGENT}/workflow-from-template/t1", None),
    ]


@respx.mock
def test_template_routes() -> None:
    respx.route().mock(return_value=httpx.Response(200, json={}))
    templates = _client().templates
    templates.list("workflow")
    templates.save(AGENT, "Intake", kind="agent", description="d")
    templates.install("t1", "Mine")
    templates.install("t1")
    templates.delete("t1")
    assert _sent() == [
        ("GET", "/v1/workspace-templates?kind=workflow", None),
        (
            "POST",
            "/v1/workspace-templates",
            {"agent_id": AGENT, "name": "Intake", "kind": "agent", "description": "d"},
        ),
        ("POST", "/v1/workspace-templates/t1/install", {"name": "Mine"}),
        ("POST", "/v1/workspace-templates/t1/install", {}),
        ("DELETE", "/v1/workspace-templates/t1", None),
    ]
