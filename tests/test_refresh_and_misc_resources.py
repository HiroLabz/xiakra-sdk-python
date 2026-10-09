"""Methods added when the shared OpenAPI spec was refreshed, driven over a recording transport."""

from __future__ import annotations

import json

import httpx
import respx

from hiro_ai.client import AsyncClient, Client

BASE_URL = "https://api.test"
AGENT = "00000000-0000-4000-8000-000000000001"


def _client() -> Client:
    return Client(api_key="hiro_sk_test", base_url=BASE_URL)


@respx.mock
def test_document_refresh_posts_for_agent_workspace_and_shared_documents() -> None:
    routes = {
        "agent": respx.post(f"{BASE_URL}/v1/agents/{AGENT}/documents/d1/refresh"),
        "docs": respx.post(f"{BASE_URL}/v1/documents/d2/refresh"),
        "shared": respx.post(f"{BASE_URL}/v1/workspace/knowledge/documents/d3/refresh"),
    }
    for route in routes.values():
        route.mock(return_value=httpx.Response(200, json={"ok": True}))
    client = _client()

    assert client.agent(AGENT).knowledge.refresh("d1") == {"ok": True}
    assert client.documents.refresh("d2") == {"ok": True}
    assert client.workspace.knowledge.refresh("d3") == {"ok": True}
    assert all(route.call_count == 1 for route in routes.values())


@respx.mock
def test_risk_summary_providers_status_and_code_exec_requirements() -> None:
    respx.get(f"{BASE_URL}/v1/agents/{AGENT}/risk-summary").mock(
        return_value=httpx.Response(200, json={"level": "low"})
    )
    respx.get(f"{BASE_URL}/v1/tenant/providers/status").mock(
        return_value=httpx.Response(200, json={"ready": True})
    )
    get = respx.get(f"{BASE_URL}/v1/code-exec/requirements").mock(
        return_value=httpx.Response(200, json={"requirements": "pandas"})
    )
    put = respx.put(f"{BASE_URL}/v1/code-exec/requirements").mock(
        return_value=httpx.Response(200, json={"requirements": "numpy"})
    )
    client = _client()

    assert client.agent(AGENT).risk.summary() == {"level": "low"}
    assert client.catalog.providers_status() == {"ready": True}
    assert client.code_exec.requirements() == {"requirements": "pandas"}
    assert client.code_exec.set_requirements({"requirements": "numpy"}) == {"requirements": "numpy"}
    assert get.call_count == 1
    assert json.loads(put.calls[0].request.content) == {"requirements": "numpy"}


@respx.mock
async def test_async_client_awaits_the_same_new_methods() -> None:
    respx.post(f"{BASE_URL}/v1/documents/d2/refresh").mock(
        return_value=httpx.Response(200, json={"ok": True})
    )
    client = AsyncClient(api_key="hiro_sk_test", base_url=BASE_URL)

    assert await client.documents.refresh("d2") == {"ok": True}
