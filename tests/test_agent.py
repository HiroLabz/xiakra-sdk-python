"""The agent facade always addresses an agent by id, never by slug."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest
import respx

from hiro_ai.agent import Agent, AgentIdentity, AsyncAgent, IsolatedAgent, ResumeTarget
from hiro_ai.errors import IsolationError
from hiro_ai.http import ClientConfig

AGENT_ID = "3f1a6c22-0000-4000-8000-000000000001"
CONFIG = ClientConfig(
    api_key="k", base_url="https://api.test", product="hiro-console", retry_delay_s=0
)
IDENTITY = AgentIdentity(
    id=AGENT_ID, slug="support-bot", name="Support Agent", default_output_schema="reply"
)
INVOKE_URL = "https://api.test/v1/agent/invoke"


def agent() -> Agent[Any]:
    return Agent(IDENTITY, CONFIG)


@respx.mock
def test_spec_authoring_stays_on_the_governed_draft_endpoint() -> None:
    route = respx.put(f"https://api.test/v1/agents/{AGENT_ID}/spec/draft").mock(
        return_value=httpx.Response(200, json={"dirty": True})
    )
    agent().spec.save_draft("kind: Agent")
    assert body_of(route) == {"document": "kind: Agent", "format": None}


def body_of(route: respx.Route) -> dict[str, Any]:
    payload: dict[str, Any] = json.loads(route.calls[0].request.content.decode())
    return payload


def invoke(payload: dict[str, Any]) -> respx.Route:
    return respx.post(INVOKE_URL).mock(return_value=httpx.Response(200, json=payload))


@respx.mock
def test_ask_sends_the_agent_id_never_the_slug() -> None:
    route = invoke({"output": {"answer": "yes"}})
    agent().ask("hi")
    raw = route.calls[0].request.content.decode()
    assert body_of(route)["agent_id"] == AGENT_ID
    assert "support-bot" not in raw
    assert "Support Agent" not in raw


@respx.mock
def test_sends_the_product_the_key_is_issued_for() -> None:
    route = invoke({"output": {}})
    agent().ask("hi")
    assert body_of(route)["product"] == "hiro-console"


@respx.mock
def test_the_end_user_becomes_the_principal_object_the_api_expects() -> None:
    route = invoke({"output": {}})
    agent().ask("hi", user="u_123")
    assert body_of(route)["principal"] == {"kind": "user", "id": "u_123"}


@respx.mock
def test_asks_for_the_agents_default_output_schema() -> None:
    route = invoke({"output": {}})
    agent().ask("hi")
    assert body_of(route)["output_schema"] == "reply"


@respx.mock
def test_a_named_schema_overrides_the_default() -> None:
    route = invoke({"output": {}})
    agent().ask("hi", schema="triage")
    assert body_of(route)["output_schema"] == "triage"


@respx.mock
def test_ask_returns_the_structured_output_not_the_envelope() -> None:
    invoke({"status": "completed", "output": {"answer": "yes"}, "message": "yes"})
    assert agent().ask("hi") == {"answer": "yes"}


@respx.mock
def test_run_returns_the_whole_envelope_so_hitl_is_reachable() -> None:
    invoke({"status": "needs_input", "output": None, "conversation_id": "c_1", "thread_id": "t_1"})
    result = agent().run("hi")
    assert result["conversation_id"] == "c_1"
    assert result["thread_id"] == "t_1"


@respx.mock
def test_resume_is_addressed_by_conversation_and_thread() -> None:
    route = respx.post("https://api.test/v1/agent/resume").mock(
        return_value=httpx.Response(200, json={"status": "completed", "output": {}})
    )
    agent().resume(ResumeTarget(conversation="c_1", thread="t_1"), {"approved": True})
    assert body_of(route) | {
        "conversation_id": "c_1",
        "thread_id": "t_1",
        "resume_payload": {"approved": True},
        "product": "hiro-console",
    } == body_of(route)


@respx.mock
def test_a_string_answer_resumes_as_a_message() -> None:
    route = respx.post("https://api.test/v1/agent/resume").mock(
        return_value=httpx.Response(200, json={"status": "completed"})
    )
    agent().resume(ResumeTarget(conversation="c_1", thread="t_1"), "yes, refund")
    assert body_of(route)["message"] == "yes, refund"
    assert "resume_payload" not in body_of(route)


@respx.mock
def test_an_idempotency_key_reaches_the_header_not_the_body() -> None:
    route = invoke({"output": {}})
    agent().ask("hi", idempotency_key="key_1")
    assert route.calls[0].request.headers["idempotency-key"] == "key_1"
    assert "idempotency_key" not in body_of(route)


@respx.mock
def test_streams_from_the_stream_endpoint_carrying_the_same_id() -> None:
    route = respx.post("https://api.test/v1/agent/stream").mock(
        return_value=httpx.Response(200, content=b"event: done\r\ndata: {}\r\n\r\n")
    )
    events = list(agent().stream("hi"))
    assert len(events) == 1
    assert body_of(route)["agent_id"] == AGENT_ID


@respx.mock
def test_table_rows_are_scoped_to_this_agent_in_the_path() -> None:
    route = respx.post(f"https://api.test/v1/agents/{AGENT_ID}/tables/tbl_9/rows").mock(
        return_value=httpx.Response(200, json={"id": "row_1"})
    )
    agent().tables.rows("tbl_9").insert({"subject": "x"})
    assert body_of(route) == {"data": {"subject": "x"}}


@respx.mock
def test_memory_is_written_as_the_batch_of_items_ingest_takes() -> None:
    route = respx.post(f"https://api.test/v1/agents/{AGENT_ID}/memory").mock(
        return_value=httpx.Response(200, json={"items": []})
    )
    agent().memory.add("she prefers email")
    assert body_of(route) == {"items": [{"content": "she prefers email", "kind": "fact"}]}


@respx.mock
def test_memory_search_uses_the_query_string_the_endpoint_declares() -> None:
    route = respx.get(f"https://api.test/v1/agents/{AGENT_ID}/memory/search").mock(
        return_value=httpx.Response(200, json={"items": []})
    )
    agent().memory.search("email", user="u_1")
    assert route.calls[0].request.url.params["q"] == "email"
    assert route.calls[0].request.url.params["end_user"] == "u_1"


@respx.mock
def test_fill_returns_the_wands_content_field() -> None:
    route = respx.post("https://api.test/v1/wand/generate").mock(
        return_value=httpx.Response(200, json={"content": "You are a helpful agent."})
    )
    value = agent().fill("system_prompt", "a support agent")
    assert value == "You are a helpful agent."
    assert body_of(route) == {"generation_type": "system_prompt", "prompt": "a support agent"}


@respx.mock
def test_config_and_usage_hang_off_the_agents_own_path() -> None:
    respx.get(f"https://api.test/v1/agents/{AGENT_ID}").mock(
        return_value=httpx.Response(200, json={"id": AGENT_ID})
    )
    respx.get(f"https://api.test/v1/agents/{AGENT_ID}/usage").mock(
        return_value=httpx.Response(200, json={"tokens": 1})
    )
    assert agent().config()["id"] == AGENT_ID
    assert agent().usage()["tokens"] == 1


@respx.mock
def test_runtime_manifest_names_the_configuration_source() -> None:
    route = respx.get(f"https://api.test/v1/agents/{AGENT_ID}/runtime-manifest").mock(
        return_value=httpx.Response(200, json={"source": "draft", "publishable": True})
    )
    assert agent().runtime_manifest(source="draft")["publishable"] is True
    assert route.calls[0].request.url.params["source"] == "draft"


def test_identity_stays_readable_on_the_handle() -> None:
    handle = agent()
    assert (handle.id, handle.slug, handle.name) == (AGENT_ID, "support-bot", "Support Agent")


@respx.mock
async def test_the_async_agent_mirrors_the_sync_one() -> None:
    route = invoke({"status": "completed", "output": {"answer": "yes"}})
    result = await AsyncAgent(IDENTITY, CONFIG).ask("hi", user="u_9")
    assert result == {"answer": "yes"}
    assert body_of(route)["agent_id"] == AGENT_ID
    assert body_of(route)["principal"] == {"kind": "user", "id": "u_9"}


@respx.mock
async def test_the_async_control_plane_is_awaitable() -> None:
    respx.get(f"https://api.test/v1/agents/{AGENT_ID}/conversations").mock(
        return_value=httpx.Response(200, json=[])
    )
    assert await AsyncAgent(IDENTITY, CONFIG).conversations.list() == []


@respx.mock
async def test_the_async_agent_streams() -> None:
    respx.post("https://api.test/v1/agent/stream").mock(
        return_value=httpx.Response(200, content=b"event: done\r\ndata: {}\r\n\r\n")
    )
    seen = [event.event async for event in AsyncAgent(IDENTITY, CONFIG).stream("hi")]
    assert seen == ["done"]


@pytest.mark.parametrize("handle", ["agent", "async_agent"])
def test_both_handles_expose_the_same_control_plane_groups(handle: str) -> None:
    built = agent() if handle == "agent" else AsyncAgent(IDENTITY, CONFIG)
    for group in (
        "knowledge",
        "tables",
        "memory",
        "conversations",
        "connections",
        "triggers",
        "runs",
        "feedback",
    ):
        assert hasattr(built, group)


@respx.mock
def test_the_status_vocabulary_matches_the_apis_own_enum() -> None:
    """``completed``, not ``ok``: a live run returns the API's ``InvokeStatus``."""
    invoke({"status": "completed", "output": {}})
    assert agent().run("hi")["status"] == "completed"


ISOLATED_IDENTITY = AgentIdentity(
    id=AGENT_ID, slug="per-customer", name="Per Customer", isolated=True
)
BLANK: Any = {}


def isolated() -> IsolatedAgent[Any]:
    return IsolatedAgent(ISOLATED_IDENTITY, CONFIG)


@respx.mock
def test_an_isolated_agent_refuses_every_run_that_names_no_end_user() -> None:
    """The type system already rejects these calls; this is the untyped call site."""
    route = invoke({"output": {}})

    for call in (
        lambda: isolated().ask("hi", **BLANK),
        lambda: isolated().run("hi", **BLANK),
        lambda: isolated().stream("hi", **BLANK),
        lambda: isolated().resume(ResumeTarget("c", "t"), "yes", **BLANK),
    ):
        with pytest.raises(IsolationError) as caught:
            call()
        assert "per-customer" in str(caught.value)
        assert "user" in str(caught.value)
    assert not route.called


@respx.mock
def test_an_isolated_agent_runs_once_the_end_user_is_named() -> None:
    route = invoke({"output": {"answer": "yes"}})
    assert isolated().ask("hi", user="cust_1") == {"answer": "yes"}
    assert body_of(route)["principal"] == {"kind": "user", "id": "cust_1"}


@respx.mock
def test_a_shared_agent_is_untouched_by_the_guard() -> None:
    route = invoke({"output": {}})
    agent().ask("hi")
    assert route.called


@respx.mock
@pytest.mark.parametrize("blank", ["", "   ", "\t\n"])
def test_an_isolated_agent_refuses_a_whitespace_end_user(blank: str) -> None:
    """M19: ``" "`` is truthy, so a blank end user satisfied the guard and 422'd later."""
    route = invoke({"output": {}})
    with pytest.raises(IsolationError):
        isolated().ask("hi", user=blank)
    assert not route.called


@respx.mock
def test_a_blank_end_user_never_becomes_a_principal_on_a_shared_agent_either() -> None:
    route = invoke({"output": {}})
    agent().ask("hi", user="  ")
    assert "principal" not in body_of(route)


@respx.mock
def test_a_blank_schema_falls_back_to_the_agents_default() -> None:
    """M22: ``schema=""`` means "none named", not "the schema called empty string"."""
    route = invoke({"output": {}})
    agent().ask("hi", schema="")
    assert body_of(route)["output_schema"] == "reply"


@respx.mock
def test_ask_returns_none_when_the_run_paused_for_input() -> None:
    """I10: ``output`` is null for ``needs_input`` and ``blocked``, both normal."""
    invoke({"status": "needs_input", "output": None, "interrupt": {"kind": "ask"}})
    assert agent().ask("hi") is None


@respx.mock
def test_memory_names_the_end_user_the_way_every_other_call_does() -> None:
    """I8: ``principal_id`` is a row UUID; an SDK only ever holds its own id."""
    route = respx.post(f"https://api.test/v1/agents/{AGENT_ID}/memory").mock(
        return_value=httpx.Response(200, json={"items": []})
    )
    agent().memory.add("prefers email", user="cust_1")
    assert body_of(route)["items"] == [
        {"content": "prefers email", "kind": "fact", "end_user": "cust_1"}
    ]


@respx.mock
@pytest.mark.parametrize(
    ("collection", "path"),
    [("runs", "runs"), ("knowledge", "documents"), ("conversations", "conversations")],
)
def test_a_collection_can_be_paged_past_the_first_page(collection: str, path: str) -> None:
    """I13: every one of these routes takes limit/offset; page 1 was the only page."""
    route = respx.get(f"https://api.test/v1/agents/{AGENT_ID}/{path}").mock(
        return_value=httpx.Response(200, json=[])
    )
    getattr(agent(), collection).list(limit=25, offset=50)
    params = route.calls[0].request.url.params
    assert (params["limit"], params["offset"]) == ("25", "50")


@respx.mock
def test_rows_can_be_paged_too() -> None:
    route = respx.get(f"https://api.test/v1/agents/{AGENT_ID}/tables/tbl_9/rows").mock(
        return_value=httpx.Response(200, json=[])
    )
    agent().tables.rows("tbl_9").list(limit=25, offset=50)
    assert route.calls[0].request.url.params["offset"] == "50"


@respx.mock
def test_an_unpaged_list_sends_no_query_string_at_all() -> None:
    route = respx.get(f"https://api.test/v1/agents/{AGENT_ID}/runs").mock(
        return_value=httpx.Response(200, json=[])
    )
    agent().runs.list()
    assert not route.calls[0].request.url.query


@respx.mock
def test_an_id_is_encoded_rather_than_addressing_another_route() -> None:
    """M17: ids reach the path straight from caller code."""
    route = respx.get(
        f"https://api.test/v1/agents/{AGENT_ID}/runs/..%2F..%2F..%2Fv1%2Fagents"
    ).mock(return_value=httpx.Response(200, json={}))
    agent().runs.get("../../../v1/agents")
    assert route.called


@respx.mock
def test_an_id_cannot_smuggle_in_a_query_parameter() -> None:
    route = respx.get(f"https://api.test/v1/agents/{AGENT_ID}/documents/doc%3Flimit%3D999").mock(
        return_value=httpx.Response(200, json={})
    )
    agent().knowledge.get("doc?limit=999")
    assert route.called
