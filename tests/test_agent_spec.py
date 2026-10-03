"""``client.agent_specs``, ``agent.spec`` and the tool spec routes hit the right paths."""

from __future__ import annotations

import json
from typing import Any

import httpx
import respx

from hiro_ai.client import Client

API = "https://api.test"
AGENT = "11111111-0000-4000-8000-000000000001"
TOOL = "33333333-0000-4000-8000-000000000003"
DOCUMENT = "apiVersion: hiro.ai/v1\nkind: Agent\nmetadata: {name: x}\nagent: {}\n"


def _client() -> Client:
    return Client(api_key="hiro_sk_test", base_url=API, max_retries=0)


def _body(route: respx.Route) -> Any:
    return json.loads(route.calls[0].request.content)


def _ok(route: respx.Route) -> respx.Route:
    route.mock(return_value=httpx.Response(200, json={"ok": True}))
    return route


@respx.mock
def test_agent_specs_namespace() -> None:
    schema = _ok(respx.get(f"{API}/v1/agent-specs/schema"))
    validate = _ok(respx.post(f"{API}/v1/agent-specs/validate"))
    imported = _ok(respx.post(f"{API}/v1/agent-specs/import"))
    client = _client()
    client.agent_specs.schema()
    client.agent_specs.validate(DOCUMENT, "yaml")
    client.agent_specs.import_spec(DOCUMENT)
    assert schema.call_count == 1
    assert _body(validate) == {"document": DOCUMENT, "format": "yaml"}
    assert _body(imported) == {
        "document": DOCUMENT,
        "format": None,
        "include_sample_documents": True,
    }


@respx.mock
def test_import_can_skip_sample_documents() -> None:
    imported = _ok(respx.post(f"{API}/v1/agent-specs/import"))
    _client().agent_specs.import_spec(DOCUMENT, format="json", include_sample_documents=False)
    assert _body(imported)["include_sample_documents"] is False
    assert _body(imported)["format"] == "json"


@respx.mock
def test_agent_spec_handle() -> None:
    base = f"{API}/v1/agents/{AGENT}/spec"
    got = _ok(respx.get(base))
    diff = _ok(respx.post(f"{base}/diff"))
    draft = _ok(respx.put(f"{base}/draft"))
    spec = _client().agent(AGENT).spec
    spec.get(format="json", source="version", version=2)
    spec.diff(DOCUMENT)
    spec.save_draft(DOCUMENT)
    params = dict(got.calls[0].request.url.params)
    assert params == {
        "format": "json",
        "source": "version",
        "version": "2",
        "include_sample_documents": "False",
        "licence": "proprietary",
    }
    assert _body(diff) == {"document": DOCUMENT, "format": None}
    assert _body(draft) == {"document": DOCUMENT, "format": None}


@respx.mock
def test_tool_spec_and_saved_test() -> None:
    spec = _ok(respx.get(f"{API}/v1/tools/{TOOL}/spec"))
    tested = _ok(respx.post(f"{API}/v1/tools/{TOOL}/test"))
    client = _client()
    client.tools.spec(TOOL, format="json")
    client.tools.test_saved(TOOL, {"order_id": "7"})
    assert dict(spec.calls[0].request.url.params) == {"format": "json"}
    assert _body(tested) == {"arguments": {"order_id": "7"}}
