"""Run search, export, import, score and guardrails.check over a recording transport."""

from __future__ import annotations

import json
import pathlib
from urllib.parse import parse_qs, urlsplit

import httpx
import pytest
import respx

from hiro_ai.client import AsyncClient, Client
from hiro_ai.run_filters import FilterError, as_param, decode, encode, where

BASE_URL = "https://api.test"
AGENT = "00000000-0000-4000-8000-000000000001"
FIXTURE = (
    pathlib.Path(__file__).resolve().parents[3]
    / "apps"
    / "api"
    / "tests"
    / "fixtures"
    / "log_filters.json"
)


def _client() -> Client:
    return Client(api_key="hiro_sk_test", base_url=BASE_URL)


def _query(index: int = 0) -> dict[str, list[str]]:
    return parse_qs(urlsplit(str(respx.calls[index].request.url)).query)


@pytest.mark.skipif(not FIXTURE.is_file(), reason="the API repository's fixture is not checked out")
def test_the_filter_text_matches_the_api_fixture() -> None:
    cases = json.loads(FIXTURE.read_text(encoding="utf-8"))["cases"]
    assert cases
    for case in cases:
        assert encode(case["filters"]) == case["url"], case["name"]
        assert encode(decode(case["url"])) == case["url"], case["name"]


def test_filters_have_one_wire_form_whatever_they_were_written_as() -> None:
    conditions = [where("status", "is", "error"), where("tags", "is_empty")]
    text = "status~is~error;tags~is_empty~"
    assert json.loads(as_param(conditions) or "") == conditions
    assert as_param(text) == as_param(conditions)
    assert as_param([]) is None and as_param(None) is None
    assert as_param('[{"field":"status","op":"is","value":"x"}]') == (
        '[{"field":"status","op":"is","value":"x"}]'
    )
    with pytest.raises(FilterError):
        decode("status-is-error")


@respx.mock
def test_search_scopes_to_the_agent_and_sends_the_filter() -> None:
    respx.get(f"{BASE_URL}/v1/observability/runs").mock(
        return_value=httpx.Response(200, json={"items": [], "total": 0})
    )
    _client().agent(AGENT).runs.search(
        "status~is~error;cost_usd~gt~0.02", text="refund", sort="cost_usd", limit=5
    )

    query = _query()
    assert query["agent_id"] == [AGENT]
    assert json.loads(query["filter"][0]) == [
        {"field": "status", "op": "is", "value": "error"},
        {"field": "cost_usd", "op": "gt", "value": "0.02"},
    ]
    assert query["search"] == ["refund"] and query["sort"] == ["cost_usd"]
    assert query["limit"] == ["5"]


@respx.mock
def test_export_asks_for_steps_and_returns_the_document() -> None:
    document = {"runs": [{"id": "r1", "spans": []}], "truncated": False}
    respx.get(f"{BASE_URL}/v1/observability/runs/export").mock(
        return_value=httpx.Response(200, json=document)
    )

    got = (
        _client()
        .agent(AGENT)
        .runs.export([where("tags", "contains", "vip")], run_ids=["a", "b"], steps=True)
    )

    assert got == document
    query = _query()
    assert query["format"] == ["json"] and query["include"] == ["steps"]
    assert query["run_ids"] == ["a,b"]


@respx.mock
def test_export_then_import_round_trips_the_document() -> None:
    document = {"runs": [{"id": "r1", "agent_id": AGENT, "spans": []}], "truncated": False}
    respx.get(f"{BASE_URL}/v1/observability/runs/export").mock(
        return_value=httpx.Response(200, json=document)
    )
    posted = respx.post(f"{BASE_URL}/v1/observability/runs:import").mock(
        return_value=httpx.Response(200, json={"imported": ["r1"], "skipped": [], "failed": []})
    )
    agent = _client().agent(AGENT)

    result = agent.runs.import_(agent.runs.export(steps=True))

    assert result["imported"] == ["r1"]
    assert json.loads(posted.calls[0].request.content) == document


@respx.mock
def test_score_posts_to_the_agent_with_only_the_targets_given() -> None:
    route = respx.post(f"{BASE_URL}/v1/agents/{AGENT}/trace-feedback").mock(
        return_value=httpx.Response(201, json={"id": "f1"})
    )
    _client().agent(AGENT).feedback.score("cfg1", 4, run_id="run1", comment="good")

    assert json.loads(route.calls[0].request.content) == {
        "config_id": "cfg1",
        "value": 4,
        "run_id": "run1",
        "comment": "good",
    }


@respx.mock
def test_guardrails_check_posts_text_and_options() -> None:
    route = respx.post(f"{BASE_URL}/v1/guardrails/check").mock(
        return_value=httpx.Response(200, json={"allowed": True})
    )
    client = _client()
    client.guardrails.check("hello")
    client.guardrails.check("hi", stage="output", policy_id="p1")

    assert [json.loads(call.request.content) for call in route.calls] == [
        {"text": "hello"},
        {"text": "hi", "stage": "output", "policy_id": "p1"},
    ]


@respx.mock
async def test_the_async_client_has_the_same_surface() -> None:
    respx.get(f"{BASE_URL}/v1/observability/runs").mock(
        return_value=httpx.Response(200, json={"items": []})
    )
    respx.post(f"{BASE_URL}/v1/guardrails/check").mock(
        return_value=httpx.Response(200, json={"allowed": True})
    )
    async with AsyncClient(api_key="hiro_sk_test", base_url=BASE_URL) as client:
        assert await client.agent(AGENT).runs.search([where("status", "is", "ok")]) == {"items": []}
        assert (await client.guardrails.check("x"))["allowed"] is True
