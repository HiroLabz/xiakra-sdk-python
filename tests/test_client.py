"""Config resolution and the workspace root."""

from __future__ import annotations

import json

import httpx
import pytest
import respx

from hiro_ai.agent import AgentIdentity
from hiro_ai.base_url import MissingBaseUrlError
from hiro_ai.client import AsyncClient, Client, resolve_config
from hiro_ai.constants import API_BASE_ENV, API_KEY_ENV, DEFAULT_PRODUCT, PRODUCT_ENV
from hiro_ai.errors import AgentIdError, IsolationError, ValidationError

AGENT_ID = "3f1a6c22-0000-4000-8000-000000000001"


def test_reads_the_key_base_and_product_from_the_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(API_KEY_ENV, "hiro_sk_env")
    monkeypatch.setenv(API_BASE_ENV, "https://api.staging")
    monkeypatch.setenv(PRODUCT_ENV, "acme")
    config = resolve_config()
    assert (config.api_key, config.base_url, config.product) == (
        "hiro_sk_env",
        "https://api.staging",
        "acme",
    )


def test_arguments_beat_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(API_KEY_ENV, "hiro_sk_env")
    assert resolve_config(api_key="explicit", base_url="https://api.test").api_key == "explicit"


def test_defaults_the_product(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(PRODUCT_ENV, raising=False)
    assert resolve_config(api_key="k", base_url="https://api.test").product == DEFAULT_PRODUCT


@pytest.mark.parametrize("unset", [None, "", "   "])
def test_an_unset_host_is_refused_before_any_request(
    monkeypatch: pytest.MonkeyPatch, unset: str | None
) -> None:
    if unset is None:
        monkeypatch.delenv(API_BASE_ENV, raising=False)
    else:
        monkeypatch.setenv(API_BASE_ENV, unset)
    with pytest.raises(MissingBaseUrlError) as caught:
        Client(api_key="hiro_sk_secret")
    assert API_BASE_ENV in str(caught.value)


def test_a_missing_key_says_what_to_do(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(API_KEY_ENV, raising=False)
    with pytest.raises(RuntimeError) as caught:
        resolve_config()
    assert API_KEY_ENV in str(caught.value)


def test_an_id_builds_a_handle_whose_slug_is_that_id() -> None:
    handle = Client(api_key="k", base_url="https://api.test").agent(AGENT_ID)
    assert (handle.id, handle.slug) == (AGENT_ID, AGENT_ID)


def test_a_generated_identity_keeps_its_slug_and_name() -> None:
    identity = AgentIdentity(id=AGENT_ID, slug="support-bot", name="Support Agent")
    handle = Client(api_key="k", base_url="https://api.test").agent(identity)
    assert (handle.id, handle.slug, handle.name) == (AGENT_ID, "support-bot", "Support Agent")


@pytest.mark.parametrize("accessor", ["agent", "isolated_agent"])
@pytest.mark.parametrize("client_type", [Client, AsyncClient])
def test_a_slug_is_refused_at_the_line_that_named_it(
    client_type: type[Client] | type[AsyncClient], accessor: str
) -> None:
    """Both clients, both accessors: the API's 422 names a header the caller never wrote."""
    client = client_type(api_key="k", base_url="https://api.test")

    with pytest.raises(AgentIdError) as caught:
        getattr(client, accessor)("support-bot")

    message = str(caught.value)
    assert "'support-bot' is not an agent id" in message
    assert "UUID" in message
    assert "client.manifest()" in message and "hiro generate" in message


@respx.mock
def test_refusing_a_slug_sends_nothing() -> None:
    """The point of failing early is that the round trip never happens."""
    route = respx.post("https://api.test/v1/agent/invoke").mock(
        return_value=httpx.Response(200, json={"status": "completed", "output": {}})
    )
    client = Client(api_key="k", base_url="https://api.test")

    with pytest.raises(AgentIdError):
        client.agent("support-bot").ask("hi")
    assert not route.called


def test_the_refusal_is_the_same_validation_error_the_api_would_raise() -> None:
    """A caller already handling the server's 422 keeps handling this one unchanged."""
    client = Client(api_key="k", base_url="https://api.test")

    with pytest.raises(ValidationError) as caught:
        client.agent("support-bot")

    assert (caught.value.status, caught.value.code) == (422, "bad_request")


@respx.mock
def test_agents_list_and_create_hit_the_workspace_collection() -> None:
    listed = respx.get("https://api.test/v1/agents").mock(return_value=httpx.Response(200, json=[]))
    created = respx.post("https://api.test/v1/agents").mock(
        return_value=httpx.Response(200, json={"id": "agt_2"})
    )
    client = Client(api_key="k", base_url="https://api.test")
    assert client.agents.list() == []
    assert client.agents.create({"name": "Refund Bot"})["id"] == "agt_2"
    assert listed.called and created.called


@respx.mock
def test_agent_specs_validate_and_import() -> None:
    validated = respx.post("https://api.test/v1/agent-specs/validate").mock(
        return_value=httpx.Response(200, json={"valid": True})
    )
    created = respx.post("https://api.test/v1/agent-specs/import").mock(
        return_value=httpx.Response(201, json={"agent": {"id": "agt_2"}})
    )
    client = Client(api_key="k", base_url="https://api.test")
    assert client.agent_specs.validate("kind: Agent")["valid"] is True
    assert client.agent_specs.import_spec("kind: Agent")["agent"]["id"] == "agt_2"
    assert json.loads(validated.calls[0].request.content)["document"] == "kind: Agent"
    assert json.loads(created.calls[0].request.content)["document"] == "kind: Agent"


@respx.mock
async def test_the_async_client_mirrors_the_sync_one() -> None:
    respx.get("https://api.test/v1/agents").mock(return_value=httpx.Response(200, json=[]))
    client = AsyncClient(api_key="k", base_url="https://api.test")
    assert await client.agents.list() == []
    assert client.agent(AGENT_ID).id == AGENT_ID


@respx.mock
def test_a_runtime_isolated_handle_still_demands_the_end_user() -> None:
    """M19: a bare id carries no isolation mode, so ``agent(id)``'s guard never fires."""
    route = respx.post("https://api.test/v1/agent/invoke").mock(
        return_value=httpx.Response(200, json={"status": "completed", "output": {}})
    )
    client = Client(api_key="k", base_url="https://api.test")

    with pytest.raises(IsolationError):
        client.isolated_agent(AGENT_ID).ask("hi", user="   ")
    assert not route.called

    client.isolated_agent(AGENT_ID).ask("hi", user="cust_1")
    assert route.called


@respx.mock
async def test_the_async_client_offers_the_same_isolated_handle() -> None:
    route = respx.post("https://api.test/v1/agent/invoke").mock(
        return_value=httpx.Response(200, json={"status": "completed", "output": {}})
    )
    client = AsyncClient(api_key="k", base_url="https://api.test")

    with pytest.raises(IsolationError):
        await client.isolated_agent(AGENT_ID).ask("hi", user="")
    assert not route.called


@respx.mock
def test_isolated_agent_isolates_a_generated_identity_too() -> None:
    """The isolated constructor may not hand back a handle whose guard is dormant."""
    route = respx.post("https://api.test/v1/agent/invoke").mock(
        return_value=httpx.Response(200, json={"status": "completed", "output": {}})
    )
    shared = AgentIdentity(id=AGENT_ID, slug="support-bot", name="Support Agent")
    client = Client(api_key="k", base_url="https://api.test")

    handle = client.isolated_agent(shared)

    assert handle.identity.isolated is True
    assert shared.isolated is False
    with pytest.raises(IsolationError):
        handle.ask("hi", user="")
    assert not route.called


@respx.mock
async def test_the_async_isolated_agent_isolates_a_generated_identity_too() -> None:
    shared = AgentIdentity(id=AGENT_ID, slug="support-bot", name="Support Agent")
    client = AsyncClient(api_key="k", base_url="https://api.test")

    handle = client.isolated_agent(shared)

    assert handle.identity.isolated is True
    assert shared.isolated is False


def test_the_plain_accessor_never_widens_an_isolated_identity() -> None:
    """``agent()`` may leave the guard dormant; it may not switch a live one off."""
    isolated = AgentIdentity(id=AGENT_ID, slug="vault", name="Vault", isolated=True)
    client = Client(api_key="k", base_url="https://api.test")

    assert client.agent(isolated).identity.isolated is True
    with pytest.raises(IsolationError):
        client.agent(isolated).ask("hi")


@respx.mock
def test_workspace_memory_search_names_the_end_user_as_end_user() -> None:
    """``end_user`` is the only id an SDK holds; the API resolves it to a principal."""
    route = respx.get("https://api.test/v1/memory/search").mock(
        return_value=httpx.Response(200, json={"items": []})
    )

    Client(api_key="k", base_url="https://api.test").memory.search("locker code", user="alice")

    params = route.calls[0].request.url.params
    assert params["end_user"] == "alice"
    assert params["q"] == "locker code"


@respx.mock
def test_close_thread_always_sends_a_body_the_route_can_parse() -> None:
    """The route declares a request model, so a body-less POST is a 422, not a close."""
    route = respx.post("https://api.test/v1/conversations/cnv_1/threads/thr_1/close").mock(
        return_value=httpx.Response(200, json={})
    )

    Client(api_key="k", base_url="https://api.test").conversations.close_thread("cnv_1", "thr_1")

    assert route.calls[0].request.content == b"{}"


@respx.mock
async def test_the_async_close_thread_sends_the_same_body() -> None:
    route = respx.post("https://api.test/v1/conversations/cnv_1/threads/thr_1/close").mock(
        return_value=httpx.Response(200, json={})
    )

    client = AsyncClient(api_key="k", base_url="https://api.test")
    await client.conversations.close_thread("cnv_1", "thr_1")

    assert route.calls[0].request.content == b"{}"


@respx.mock
def test_close_thread_carries_the_transcript_that_feeds_memory() -> None:
    route = respx.post("https://api.test/v1/conversations/cnv_1/threads/thr_1/close").mock(
        return_value=httpx.Response(200, json={})
    )

    Client(api_key="k", base_url="https://api.test").conversations.close_thread(
        "cnv_1", "thr_1", transcript="user: hi\nagent: hello"
    )

    assert json.loads(route.calls[0].request.content) == {"transcript": "user: hi\nagent: hello"}


@respx.mock
def test_workspace_memory_search_omits_the_end_user_when_none_is_named() -> None:
    route = respx.get("https://api.test/v1/memory/search").mock(
        return_value=httpx.Response(200, json={"items": []})
    )

    Client(api_key="k", base_url="https://api.test").memory.search("locker code")

    assert "end_user" not in route.calls[0].request.url.params


@respx.mock
def test_skill_lifecycle_sends_creator_test_and_publish_contracts() -> None:
    generated = respx.post("https://api.test/v1/skills/creator/generate").mock(
        return_value=httpx.Response(200, json={})
    )
    tested = respx.post("https://api.test/v1/skills/skill-1/test").mock(
        return_value=httpx.Response(200, json={})
    )
    published = respx.post("https://api.test/v1/skills/skill-1/publish").mock(
        return_value=httpx.Response(200, json={})
    )
    skills = Client(api_key="k", base_url="https://api.test").skills

    skills.generate([{"role": "user", "content": "Teach refund triage"}])
    skills.test("skill-1", "Refund order 42", "Return a reason")
    skills.publish("skill-1", "proof-1")

    assert json.loads(generated.calls[0].request.content) == {
        "messages": [{"role": "user", "content": "Teach refund triage"}]
    }
    assert json.loads(tested.calls[0].request.content) == {
        "test_input": "Refund order 42",
        "expected_behavior": "Return a reason",
    }
    assert json.loads(published.calls[0].request.content) == {"test_attestation": "proof-1"}


NIRU_SYNC = {
    "synced": 3,
    "removed": 1,
    "refused": [{"id": "s1", "name": "bad", "reason": "Fails the scan."}],
    "pending": 0,
}


@respx.mock
def test_niru_sync_posts_without_a_body_and_returns_the_result() -> None:
    route = respx.post("https://api.test/v1/skills/niru-sync").mock(
        return_value=httpx.Response(200, json=NIRU_SYNC)
    )
    result = Client(api_key="k", base_url="https://api.test").skills.niru_sync()

    assert result == NIRU_SYNC
    assert route.calls[0].request.method == "POST"
    assert route.calls[0].request.content == b""


@respx.mock
async def test_async_niru_sync_posts_without_a_body() -> None:
    route = respx.post("https://api.test/v1/skills/niru-sync").mock(
        return_value=httpx.Response(200, json=NIRU_SYNC)
    )
    client = AsyncClient(api_key="k", base_url="https://api.test")
    result = await client.skills.niru_sync()
    await client.aclose()

    assert result == NIRU_SYNC
    assert route.calls[0].request.content == b""


@respx.mock
def test_skill_test_sends_context_only_when_it_is_given() -> None:
    """A skill whose task needs facts the one-line input cannot carry must still be
    publishable: publish only accepts an attestation minted by a passing test."""
    route = respx.post("https://api.test/v1/skills/skill-1/test").mock(
        return_value=httpx.Response(200, json={})
    )
    skills = Client(api_key="k", base_url="https://api.test").skills

    skills.test("skill-1", "Refund order 42", context={"plan": "enterprise"})
    skills.test("skill-1", "Refund order 42")

    assert json.loads(route.calls[0].request.content) == {
        "test_input": "Refund order 42",
        "context": {"plan": "enterprise"},
    }
    assert "context" not in json.loads(route.calls[1].request.content)


@respx.mock
def test_the_catalog_reads_the_two_capability_vocabularies_from_separate_routes() -> None:
    """MODULE keys and TOOL keys are different namespaces; one route cannot serve both."""
    modules = respx.get("https://api.test/v1/tenant/modules").mock(
        return_value=httpx.Response(200, json=[{"key": "summarize", "name": "Summarize text"}])
    )
    tools = respx.get("https://api.test/v1/tenant/tools").mock(
        return_value=httpx.Response(200, json=[{"key": "web_search", "name": "Search the web"}])
    )
    catalog = Client(api_key="k", base_url="https://api.test").catalog

    assert catalog.modules()[0]["key"] == "summarize"
    assert catalog.tools()[0]["key"] == "web_search"
    assert (modules.called, tools.called) == (True, True)


@respx.mock
def test_setting_capabilities_never_sends_the_list_the_caller_left_alone() -> None:
    """An omitted ``tools`` must not reach the wire as ``[]``, which means EVERY tool."""
    route = respx.patch(f"https://api.test/v1/agents/{AGENT_ID}").mock(
        return_value=httpx.Response(200, json={})
    )
    agent = Client(api_key="k", base_url="https://api.test").agent(AGENT_ID)

    agent.set_capabilities(modules=["summarize"])
    agent.set_capabilities(tools=["web_search"])
    agent.set_capabilities(modules=["summarize"], tools=[])

    assert json.loads(route.calls[0].request.content) == {"enabled_modules": ["summarize"]}
    assert json.loads(route.calls[1].request.content) == {"enabled_tools": ["web_search"]}
    assert json.loads(route.calls[2].request.content) == {
        "enabled_modules": ["summarize"],
        "enabled_tools": [],
    }


@respx.mock
def test_reading_capabilities_returns_both_lists_and_defaults_a_null_to_empty() -> None:
    respx.get(f"https://api.test/v1/agents/{AGENT_ID}").mock(
        return_value=httpx.Response(
            200, json={"enabled_modules": ["summarize"], "enabled_tools": None}
        )
    )
    agent = Client(api_key="k", base_url="https://api.test").agent(AGENT_ID)

    assert agent.capabilities() == {"modules": ["summarize"], "tools": []}
