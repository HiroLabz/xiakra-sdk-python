"""What the facade actually reaches, measured by driving it.

The previous coverage gate only checked that API paths appeared as strings inside a
markdown file, so a document could claim a namespace the SDK had never had. This walks
the real client with a recording transport instead: every method is invoked, every URL it
produces is captured, and the result is compared against the checked-in ``coverage.json``
that ``apps/api/tests/test_sdk_coverage.py`` reads. A namespace that is deleted, renamed
or never wired up changes the recording and fails here; a new API endpoint that nobody
exposes fails there.
"""

from __future__ import annotations

import json
import os
from typing import Any

import httpx
import pytest
import respx

from hiro_ai.client import Client
from hiro_ai.coverage import COVERAGE_FILE, PARAM, SENTINEL, normalize_path, walk

BASE_URL = "https://api.test"
API_KEY = "hiro_sk_test"

COVERAGE: dict[str, Any] = json.loads(COVERAGE_FILE.read_text(encoding="utf-8"))

UPDATING = os.environ.get("UPDATE_SDK_COVERAGE") == "1"
"""``UPDATE_SDK_COVERAGE=1 uv run pytest`` rewrites the manifest after a real change."""


def _reached_paths() -> list[str]:
    seen: set[str] = set()

    def record(request: httpx.Request) -> httpx.Response:
        seen.add(normalize_path(str(request.url)))
        return httpx.Response(200, json={})

    with respx.mock:
        respx.route().mock(side_effect=record)
        walk(Client(api_key=API_KEY, base_url=BASE_URL))
    return sorted(seen)


@pytest.mark.skipif(not UPDATING, reason="only rewrites the manifest when asked to")
def test_rewrite_the_manifest_from_what_the_facade_reaches() -> None:
    payload = {"facade": _reached_paths(), "rawOnly": COVERAGE["rawOnly"]}
    COVERAGE_FILE.write_text(f"{json.dumps(payload, indent=2)}\n", encoding="utf-8")


@pytest.mark.skipif(UPDATING, reason="the manifest is being rewritten in this run")
def test_the_recorded_surface_matches_the_checked_in_manifest() -> None:
    assert _reached_paths() == sorted(COVERAGE["facade"])


def test_no_recorded_path_keeps_an_unsubstituted_parameter() -> None:
    assert [path for path in _reached_paths() if SENTINEL in path] == []


def test_the_raw_only_list_is_disjoint_from_the_facade() -> None:
    facade = set(COVERAGE["facade"])
    assert [path for path in COVERAGE["rawOnly"] if normalize_path(path) in facade] == []


def test_every_raw_only_path_carries_a_reason() -> None:
    assert [path for path, reason in COVERAGE["rawOnly"].items() if not reason.strip()] == []


LIFECYCLE = {"close", "aclose"}
"""The one legitimate difference: an async pool is released by an awaited ``aclose``."""


def test_the_sync_and_async_clients_expose_the_same_workspace_surface() -> None:
    """Parity is the point: an async caller must not have to drop to ``raw`` for a
    namespace the sync client names."""
    from hiro_ai.client import AsyncClient

    def surface(client: object) -> set[str]:
        return {name for name in dir(client) if not name.startswith("_")} - LIFECYCLE

    sync = surface(Client(api_key=API_KEY, base_url=BASE_URL))
    asynchronous = surface(AsyncClient(api_key=API_KEY, base_url=BASE_URL))
    assert sync == asynchronous


@respx.mock
def test_raw_reaches_a_path_the_facade_does_not_name() -> None:
    route = respx.post(f"{BASE_URL}/v1/principals/merge").mock(
        return_value=httpx.Response(200, json={"ok": True})
    )
    client = Client(api_key=API_KEY, base_url=BASE_URL)

    assert client.raw.post("/v1/principals/merge", {"source_id": "a"}) == {"ok": True}
    assert json.loads(route.calls[0].request.content) == {"source_id": "a"}


@respx.mock
def test_raw_carries_the_clients_auth_like_every_other_call() -> None:
    route = respx.get(f"{BASE_URL}/v1/fleet/health").mock(return_value=httpx.Response(200, json={}))
    Client(api_key="hiro_sk_secret", base_url=BASE_URL).raw.get("/v1/fleet/health")

    assert route.calls[0].request.headers["Authorization"] == "Bearer hiro_sk_secret"


@respx.mock
def test_raw_sends_no_body_when_none_is_given() -> None:
    route = respx.delete(f"{BASE_URL}/v1/tools/abc").mock(return_value=httpx.Response(204))
    Client(api_key=API_KEY, base_url=BASE_URL).raw.delete("/v1/tools/abc")

    assert route.calls[0].request.content == b""


@respx.mock
async def test_async_raw_is_awaitable_and_reaches_the_same_route() -> None:
    from hiro_ai.client import AsyncClient

    respx.get(f"{BASE_URL}/v1/fleet/health").mock(return_value=httpx.Response(200, json={"up": 1}))
    client = AsyncClient(api_key=API_KEY, base_url=BASE_URL)

    assert await client.raw.get("/v1/fleet/health") == {"up": 1}


def test_normalization_collapses_a_substituted_id_back_to_a_parameter() -> None:
    driven = f"{BASE_URL}/v1/agents/{SENTINEL}/runs/{SENTINEL}"
    assert normalize_path(driven) == f"/v1/agents/{PARAM}/runs/{PARAM}"


def test_normalization_treats_a_template_and_a_driven_path_as_one_route() -> None:
    assert normalize_path("/v1/agents/{agent_id}/tables/{table_id}") == normalize_path(
        f"{BASE_URL}/v1/agents/{SENTINEL}/tables/{SENTINEL}"
    )


def test_normalization_drops_the_query_string_no_route_is_keyed_by() -> None:
    assert normalize_path(f"{BASE_URL}/v1/agents?limit=10") == "/v1/agents"
