"""The SDK against a real server: request bodies in, response bodies out.

Everything else in this package proves a route is *reached*, against a stub transport
that answers whatever the test wants. This suite is the only place the API decides
whether a body is right — which is how the multipart document routes and the dropped
``end_user`` were caught, both of which passed every mocked test.

Skipped unless ``HIRO_E2E_BASE_URL`` and ``HIRO_API_KEY`` are both set.
"""

from __future__ import annotations

from typing import Any

import pytest

from e2e.live_support import (
    ALICE,
    API_KEY,
    BASE_URL,
    BOB,
    ISOLATED_BINDING,
    ISOLATED_SLUG,
    LIVE,
    OUTPUT_SCHEMA_NAME,
    SHARED_BINDING,
    SKIP_REASON,
    Workspace,
    error_from,
    unique,
)
from hiro_ai.client import Client
from hiro_ai.errors import AuthError, IsolationError, NotFoundError, ValidationError
from hiro_ai.generate.emit_client import emit_client
from hiro_ai.generate.emit_types import literal
from hiro_ai.generate.manifest import fetch_manifest
from hiro_ai.generate.run import EXIT_OK, run_generate

pytestmark = pytest.mark.skipif(not LIVE, reason=SKIP_REASON)

TERMINAL_EVENT = "done"
MISSING_ID = "00000000-0000-0000-0000-000000000000"
KNOWLEDGE_TEXT = "Emperor penguins breed on the Antarctic sea ice during winter."
KNOWLEDGE_QUERY = "penguins"
MEMORY_FACT = "The e2e fixture's favourite colour is cerulean."
READY_STATUS = "ready"
COMPLETED = "completed"
TENANT_SOURCE = "tenant"
AGENT_SOURCE = "agent"
OVERRIDE_TEMPERATURE = 0.31


class _RecordingIo:
    """A :class:`GenerateIo` that captures the emitted source instead of writing it."""

    def __init__(self) -> None:
        self.source = ""

    def fetch_manifest(self) -> Any:
        return fetch_manifest(api_key=API_KEY, base_url=BASE_URL)

    def read(self, path: str) -> str:
        return ""

    def write(self, path: str, source: str) -> None:
        self.source = source

    def log(self, message: str) -> None:
        return None


def test_generate_emits_this_workspaces_real_slugs(workspace: Workspace) -> None:
    io = _RecordingIo()

    assert run_generate(["generate"], io) == EXIT_OK
    assert f"{SHARED_BINDING}: Agent[" in io.source
    assert f"{ISOLATED_BINDING}: IsolatedAgent[" in io.source
    assert workspace.shared_id in io.source
    assert f"Client(product={literal(workspace.product)})" in io.source


def test_the_emitted_module_imports_and_binds_the_agents(workspace: Workspace) -> None:
    """Compiling is not enough: the module must execute and expose the handles."""
    source = emit_client(fetch_manifest(api_key=API_KEY, base_url=BASE_URL))
    namespace: dict[str, Any] = {}

    exec(compile(source, "hiro_generated.py", "exec"), namespace)  # noqa: S102

    assert namespace[SHARED_BINDING].id == workspace.shared_id
    assert namespace[ISOLATED_BINDING].id == workspace.isolated_id


def test_the_isolated_agent_is_reported_as_isolated(workspace: Workspace) -> None:
    isolated = next(a for a in workspace.manifest["agents"] if a["slug"] == ISOLATED_SLUG)
    assert isolated["isolation_mode"] == "isolated"


def test_run_returns_the_apis_own_envelope(workspace: Workspace) -> None:
    result = workspace.client.agent(workspace.shared_id).run("Say hello.")

    assert result["status"] == COMPLETED
    assert isinstance(result["conversation_id"], str)
    assert isinstance(result["thread_id"], str)


def test_ask_returns_the_structured_output(workspace: Workspace) -> None:
    output = workspace.client.agent(workspace.shared_id).ask(
        "Say hello.", schema=OUTPUT_SCHEMA_NAME
    )

    assert output is not None
    assert isinstance(output["answer"], str)


def test_stream_yields_named_frames_and_a_terminal_one(workspace: Workspace) -> None:
    events = [f.event for f in workspace.client.agent(workspace.shared_id).stream("Count to 3.")]

    assert events[0] == "status"
    assert "result" in events
    assert events[-1] == TERMINAL_EVENT


def test_fill_drafts_a_field(workspace: Workspace) -> None:
    drafted = workspace.client.agent(workspace.shared_id).fill(
        "description", "an agent that books flights"
    )

    assert drafted


def test_tables_round_trip(workspace: Workspace) -> None:
    agent = workspace.client.agent(workspace.shared_id)
    table = agent.tables.create(
        {
            "name": unique("e2e"),
            "columns": [
                {"name": "title", "type": "string", "required": True},
                {"name": "count", "type": "number"},
            ],
        }
    )
    try:
        altered = agent.tables.alter_column(table["id"], "count", {"name": "qty"})
        assert [c["name"] for c in altered["columns"]] == ["title", "qty"]

        rows = agent.tables.rows(table["id"])
        row = rows.insert({"title": "first", "qty": 3})
        assert row["data"] == {"title": "first", "qty": 3}

        queried = rows.query({"filters": [{"column": "title", "op": "eq", "value": "first"}]})
        assert queried["total"] == 1

        assert rows.update(row["id"], {"title": "second"})["data"]["title"] == "second"
        rows.delete(row["id"])
        assert rows.list()["total"] == 0
    finally:
        agent.tables.delete(table["id"])


def test_knowledge_uploads_indexes_and_retrieves(workspace: Workspace) -> None:
    agent = workspace.client.agent(workspace.shared_id)
    document = agent.knowledge.add(file=KNOWLEDGE_TEXT, filename="penguins.txt")
    try:
        assert document["mime"] == "text/plain"
        assert document["status"] == READY_STATUS

        listed = agent.knowledge.list(limit=50)
        assert document["id"] in [item["id"] for item in listed["items"]]

        hits = agent.knowledge.search(KNOWLEDGE_QUERY)
        assert document["id"] in [hit["document_id"] for hit in hits["results"]]
    finally:
        agent.knowledge.delete(document["id"])


def test_agent_memory_is_partitioned_by_end_user(workspace: Workspace) -> None:
    agent = workspace.client.agent(workspace.shared_id)
    written = agent.memory.add(MEMORY_FACT, user=ALICE)
    assert written["items"][0]["scope"] == "principal"

    mine = agent.memory.search("favourite colour", user=ALICE)
    theirs = agent.memory.search("favourite colour", user=BOB)

    assert MEMORY_FACT in [item["content"] for item in mine["items"]]
    assert MEMORY_FACT not in [item["content"] for item in theirs["items"]]


def test_workspace_memory_is_partitioned_by_end_user(workspace: Workspace) -> None:
    fact = f"{MEMORY_FACT} {unique('ws')}"
    workspace.client.memory.ingest({"items": [{"content": fact, "end_user": ALICE}]})

    mine = workspace.client.memory.search(fact, user=ALICE)
    theirs = workspace.client.memory.search(fact, user=BOB)

    assert fact in [item["content"] for item in mine["items"]]
    assert fact not in [item["content"] for item in theirs["items"]]


def test_conversations_and_messages_read_back(workspace: Workspace) -> None:
    agent = workspace.client.agent(workspace.shared_id)
    result = agent.run("Remember the word cerulean.")
    conversation_id = result["conversation_id"]

    messages = workspace.client.conversations.messages(conversation_id, limit=50)
    listed = agent.conversations.list(limit=50)

    assert "user" in [message["role"] for message in messages]
    assert conversation_id in [entry["id"] for entry in listed]


def test_model_override_then_clear_returns_to_the_tenant_config(workspace: Workspace) -> None:
    model = workspace.client.agent(workspace.shared_id).model
    inherited = model.get()
    assert inherited["source"] == TENANT_SOURCE

    overridden = model.set(
        {
            "provider": inherited["provider"],
            "model": inherited["model"],
            "temperature": OVERRIDE_TEMPERATURE,
        }
    )
    assert overridden["source"] == AGENT_SOURCE
    assert overridden["temperature"] == OVERRIDE_TEMPERATURE

    cleared = model.clear()
    assert cleared["source"] == TENANT_SOURCE
    assert cleared["temperature"] == inherited["temperature"]


def test_config_usage_draft_and_publish(workspace: Workspace) -> None:
    agent = workspace.client.agent(workspace.shared_id)
    assert agent.configure({"description": "configured by the e2e suite"})["description"] == (
        "configured by the e2e suite"
    )
    assert isinstance(agent.usage()["events"], int)

    staged = agent.draft.set({"system_prompt": f"drafted by {unique('run')}"})
    assert staged["dirty"] is True

    published = agent.publish("e2e")
    assert published["version"] > 0
    assert published["version"] in [entry["version"] for entry in agent.versions.list()]


def test_delete_revokes_a_key_rather_than_removing_the_row(workspace: Workspace) -> None:
    agent = workspace.client.agent(workspace.shared_id)
    key = agent.keys.create({"name": unique("e2e-key")})
    assert key["key"].startswith("hiro_sk_")

    agent.keys.delete(key["id"])

    revoked = next(entry for entry in agent.keys.list() if entry["id"] == key["id"])
    assert revoked["is_active"] is False


def test_extract_pulls_fields_out_of_an_uploaded_file(workspace: Workspace) -> None:
    """The route resolves the schema on the KEY's agent, so it needs a bound key."""
    agent = workspace.client.agent(workspace.shared_id)
    key = agent.keys.create({"name": unique("e2e-extract")})
    try:
        bound = Client(api_key=key["key"], base_url=BASE_URL, product=workspace.product)
        extracted = bound.documents.extract(
            "Invoice total: 42 dollars. Customer: Acme.",
            OUTPUT_SCHEMA_NAME,
            filename="invoice.txt",
        )
        assert extracted["schema_name"] == OUTPUT_SCHEMA_NAME
        assert extracted["output"]
    finally:
        agent.keys.delete(key["id"])


def test_an_isolated_agent_refuses_a_run_that_names_no_end_user(workspace: Workspace) -> None:
    agent = workspace.client.isolated_agent(workspace.isolated_id)

    with pytest.raises(IsolationError):
        agent.ask("hello")
    with pytest.raises(IsolationError):
        next(iter(agent.stream("hello")))


def test_two_end_users_cannot_see_each_others_conversations(workspace: Workspace) -> None:
    agent = workspace.client.isolated_agent(workspace.isolated_id)
    alice = agent.run("Alice speaking.", user=ALICE)
    bob = agent.run("Bob speaking.", user=BOB)

    assert alice["principal_id"] != bob["principal_id"]
    assert alice["conversation_id"] != bob["conversation_id"]

    trespass = error_from(
        lambda: agent.run("What did I say?", user=BOB, conversation=alice["conversation_id"])
    )
    assert isinstance(trespass, NotFoundError)


def test_two_end_users_cannot_see_each_others_memory(workspace: Workspace) -> None:
    agent = workspace.client.isolated_agent(workspace.isolated_id)
    secret = f"Alice's passphrase is {unique('iso')}."
    agent.memory.add(secret, user=ALICE)

    mine = agent.memory.search("passphrase", user=ALICE)
    theirs = agent.memory.search("passphrase", user=BOB)

    assert secret in [item["content"] for item in mine["items"]]
    assert secret not in [item["content"] for item in theirs["items"]]


def test_raw_reaches_a_route_the_facade_does_not_name(workspace: Workspace) -> None:
    profile = workspace.client.raw.get("/v1/tenant/profile")

    assert isinstance(profile["conversation_visibility"], str)


def test_a_404_carries_the_apis_own_message(workspace: Workspace) -> None:
    error = error_from(lambda: workspace.client.agent(workspace.shared_id).runs.get(MISSING_ID))

    assert isinstance(error, NotFoundError)
    assert error.status == 404
    assert MISSING_ID in str(error)


def test_a_422_is_a_validation_error(workspace: Workspace) -> None:
    error = error_from(lambda: workspace.client.raw.post("/v1/agent/invoke", {"product": 1}))

    assert isinstance(error, ValidationError)
    assert error.status == 422


def test_a_bad_key_is_an_auth_error() -> None:
    stranger = Client(api_key="hiro_sk_live_not_a_real_key", base_url=BASE_URL)

    error = error_from(stranger.manifest)

    assert isinstance(error, AuthError)
    assert error.status == 401
