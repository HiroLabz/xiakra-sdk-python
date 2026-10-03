"""``client.dev_space``: every Dev space route the SDK names, with the bodies it sends."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest
import respx

from hiro_ai.client import AsyncClient, Client
from hiro_ai.errors import HiroError, NotFoundError

BASE = "https://api.test/v1/dev-space"
PROJECT = "11111111-0000-4000-8000-000000000001"
VERSION = "22222222-0000-4000-8000-000000000002"
TOOL = "33333333-0000-4000-8000-000000000003"


def _client() -> Client:
    return Client(api_key="hiro_sk_test", base_url="https://api.test", max_retries=0)


def _body(route: respx.Route) -> Any:
    return json.loads(route.calls[0].request.content)


@respx.mock
def test_reads_hit_their_routes() -> None:
    client = _client().dev_space
    routes = {
        "status": respx.get(f"{BASE}/status"),
        "templates": respx.get(f"{BASE}/templates"),
        "projects": respx.get(f"{BASE}/projects"),
        "project": respx.get(f"{BASE}/projects/{PROJECT}"),
        "versions": respx.get(f"{BASE}/projects/{PROJECT}/versions"),
        "version": respx.get(f"{BASE}/versions/{VERSION}"),
        "credentials": respx.get(f"{BASE}/projects/{PROJECT}/credentials"),
        "tool": respx.get(f"{BASE}/tools/{TOOL}"),
        "tool_credentials": respx.get(f"{BASE}/tools/{TOOL}/credentials"),
    }
    for route in routes.values():
        route.mock(return_value=httpx.Response(200, json={"ok": True}))

    client.status()
    client.templates()
    client.projects()
    client.project(PROJECT)
    client.versions(PROJECT)
    client.version(VERSION)
    client.credentials(PROJECT)
    client.tool(TOOL)
    client.tool_credentials(TOOL)

    assert {name: route.call_count for name, route in routes.items()} == dict.fromkeys(routes, 1)


@respx.mock
def test_files_file_and_changes_carry_their_query() -> None:
    files = respx.get(f"{BASE}/projects/{PROJECT}/files").mock(
        return_value=httpx.Response(200, json={"revision": 3, "files": []})
    )
    one = respx.get(f"{BASE}/projects/{PROJECT}/file").mock(
        return_value=httpx.Response(200, json={"path": "lib/a b.py"})
    )
    changes = respx.get(f"{BASE}/projects/{PROJECT}/changes").mock(
        return_value=httpx.Response(200, json={"revision": 3, "changes": []})
    )
    client = _client().dev_space

    client.files(PROJECT, include_content=True)
    client.file(PROJECT, "lib/a b.py")
    client.changes(PROJECT, since=7)

    assert files.calls[0].request.url.params["include_content"] == "true"
    assert one.calls[0].request.url.params["path"] == "lib/a b.py"
    assert changes.calls[0].request.url.params["since"] == "7"


@respx.mock
def test_writes_send_the_documented_bodies() -> None:
    project = f"{BASE}/projects/{PROJECT}"
    create = respx.post(f"{BASE}/projects").mock(return_value=httpx.Response(201, json={}))
    write = respx.put(f"{project}/file").mock(return_value=httpx.Response(200, json={}))
    rename = respx.post(f"{project}/files/rename").mock(return_value=httpx.Response(200, json={}))
    delete = respx.post(f"{project}/files/delete").mock(return_value=httpx.Response(200, json={}))
    push = respx.post(f"{project}/push").mock(return_value=httpx.Response(200, json={}))
    test = respx.post(f"{project}/test").mock(return_value=httpx.Response(200, json={}))
    save = respx.post(f"{project}/versions").mock(return_value=httpx.Response(201, json={}))
    tv = respx.post(f"{project}/versions/{VERSION}/test").mock(
        return_value=httpx.Response(200, json={})
    )
    patch = respx.patch(project).mock(return_value=httpx.Response(200, json={}))
    remove = respx.delete(project).mock(return_value=httpx.Response(204))
    client = _client().dev_space

    client.create_project("Weather", "web_api")
    client.write_file(PROJECT, "main.py", "x = 1\n", 4)
    client.rename(PROJECT, "a.py", "b.py", 2)
    client.delete_file(PROJECT, "b.py", None, recursive=True)
    client.push(PROJECT, [{"path": "a.py", "content": "", "base_revision": None}], force=True)
    client.test(PROJECT, {"city": "Manila"})
    client.save_version(PROJECT, "first")
    client.test_version(PROJECT, VERSION)
    client.update_project(PROJECT, {"name": "Renamed"})
    client.delete_project(PROJECT)

    assert _body(create) == {"name": "Weather", "template": "web_api", "description": ""}
    assert _body(write) == {
        "path": "main.py",
        "content": "x = 1\n",
        "base_revision": 4,
        "force": False,
    }
    assert _body(rename)["from_path"] == "a.py" and _body(rename)["base_revision"] == 2
    assert _body(delete) == {"path": "b.py", "base_revision": None, "recursive": True}
    assert _body(push) == {
        "files": [{"path": "a.py", "content": "", "base_revision": None}],
        "delete": [],
        "force": True,
    }
    assert _body(test) == {"arguments": {"city": "Manila"}}
    assert _body(save) == {"note": "first"}
    assert _body(tv) == {"arguments": {}}
    assert _body(patch) == {"name": "Renamed"}
    assert remove.call_count == 1


@respx.mock
def test_a_push_conflict_surfaces_its_details() -> None:
    conflicts = [{"path": "main.py", "current_revision": 9, "current_sha256": "ab"}]
    respx.post(f"{BASE}/projects/{PROJECT}/push").mock(
        return_value=httpx.Response(
            409,
            json={
                "error": {
                    "code": "dev_push_conflict",
                    "message": "Some files changed.",
                    "details": {"conflicts": conflicts},
                }
            },
        )
    )
    with pytest.raises(HiroError) as caught:
        _client().dev_space.push(PROJECT, [])

    assert caught.value.code == "dev_push_conflict"
    assert caught.value.details == {"conflicts": conflicts}


@respx.mock
def test_a_hidden_version_surfaces_as_not_found() -> None:
    respx.get(f"{BASE}/versions/{VERSION}").mock(
        return_value=httpx.Response(
            404, json={"error": {"code": "not_found", "message": "Version not found."}}
        )
    )
    with pytest.raises(NotFoundError) as caught:
        _client().dev_space.version(VERSION)

    assert caught.value.code == "not_found"


@respx.mock
async def test_the_async_client_names_the_same_routes() -> None:
    route = respx.get(f"{BASE}/projects").mock(return_value=httpx.Response(200, json=[]))
    client = AsyncClient(api_key="hiro_sk_test", base_url="https://api.test")

    assert await client.dev_space.projects() == []
    assert route.call_count == 1


@respx.mock
def test_test_cases_posts_to_the_project() -> None:
    route = respx.post(f"{BASE}/projects/{PROJECT}/test-cases").mock(
        return_value=httpx.Response(200, json={"passed": 1, "failed": 0, "cases": []})
    )
    result = _client().dev_space.test_cases(PROJECT)
    assert route.called
    assert result == {"passed": 1, "failed": 0, "cases": []}
