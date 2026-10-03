"""Async parity: the awaitable client must reach the same bodies as the sync one.

The two handles are assembled from one set of namespaces, so a divergence would be a
transport bug rather than a facade one — which is exactly the class of bug a mocked
test cannot see, because both halves would be mocked identically.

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
    LIVE,
    OUTPUT_SCHEMA_NAME,
    SKIP_REASON,
    Workspace,
    unique,
)
from hiro_ai.client import AsyncClient, Client
from hiro_ai.errors import AuthError, IsolationError, NotFoundError

pytestmark = pytest.mark.skipif(not LIVE, reason=SKIP_REASON)

TERMINAL_EVENT = "done"
COMPLETED = "completed"
KNOWLEDGE_TEXT = "Vicunas are wild relatives of the alpaca."


def _async_client(product: str) -> AsyncClient:
    return AsyncClient(api_key=API_KEY, base_url=BASE_URL, product=product)


async def test_async_run_matches_the_sync_envelope(workspace: Workspace) -> None:
    sync_result = workspace.client.agent(workspace.shared_id).run("Say hello.")
    async_result = await _async_client(workspace.product).agent(workspace.shared_id).run(
        "Say hello."
    )

    assert async_result["status"] == sync_result["status"] == COMPLETED
    assert set(async_result) == set(sync_result)


async def test_async_ask_returns_the_same_structured_shape(workspace: Workspace) -> None:
    output = await _async_client(workspace.product).agent(workspace.shared_id).ask(
        "Say hello.", schema=OUTPUT_SCHEMA_NAME
    )

    assert output is not None
    assert isinstance(output["answer"], str)


async def test_async_stream_yields_the_same_frames(workspace: Workspace) -> None:
    agent = _async_client(workspace.product).agent(workspace.shared_id)

    events = [frame.event async for frame in agent.stream("Count to 3.")]

    assert events[0] == "status"
    assert "result" in events
    assert events[-1] == TERMINAL_EVENT


async def test_async_config_and_manifest_match_the_sync_reads(workspace: Workspace) -> None:
    client = _async_client(workspace.product)

    config: dict[str, Any] = await client.agent(workspace.shared_id).config()
    manifest: dict[str, Any] = await client.manifest()

    assert config == workspace.client.agent(workspace.shared_id).config()
    assert manifest["tenant_id"] == workspace.manifest["tenant_id"]


async def test_async_upload_is_multipart_too(workspace: Workspace) -> None:
    """The JSON-vs-multipart bug lived in the transport, so both halves need proving."""
    agent = _async_client(workspace.product).agent(workspace.shared_id)

    document = await agent.knowledge.add(file=KNOWLEDGE_TEXT, filename="vicunas.txt")
    try:
        assert document["mime"] == "text/plain"
        assert document["status"] == "ready"
    finally:
        await agent.knowledge.delete(document["id"])


async def test_async_memory_is_partitioned_by_end_user(workspace: Workspace) -> None:
    agent = _async_client(workspace.product).agent(workspace.shared_id)
    fact = f"Async fixture's codeword is {unique('async')}."
    await agent.memory.add(fact, user=ALICE)

    mine = await agent.memory.search("codeword", user=ALICE)
    theirs = await agent.memory.search("codeword", user=BOB)

    assert fact in [item["content"] for item in mine["items"]]
    assert fact not in [item["content"] for item in theirs["items"]]


async def test_async_isolated_agent_refuses_a_run_with_no_end_user(workspace: Workspace) -> None:
    agent = _async_client(workspace.product).isolated_agent(workspace.isolated_id)

    with pytest.raises(IsolationError):
        await agent.ask("hello")
    with pytest.raises(IsolationError):
        _ = [frame async for frame in agent.stream("hello")]


async def test_async_end_users_cannot_reach_each_others_conversations(
    workspace: Workspace,
) -> None:
    agent = _async_client(workspace.product).isolated_agent(workspace.isolated_id)
    alice = await agent.run("Alice speaking, async.", user=ALICE)

    with pytest.raises(NotFoundError):
        await agent.run("What did I say?", user=BOB, conversation=alice["conversation_id"])


async def test_async_errors_are_the_same_typed_errors() -> None:
    stranger = AsyncClient(api_key="hiro_sk_live_not_a_real_key", base_url=BASE_URL)

    with pytest.raises(AuthError):
        await stranger.manifest()


async def test_the_two_clients_read_the_same_agent_list(workspace: Workspace) -> None:
    sync_agents = Client(api_key=API_KEY, base_url=BASE_URL).agents.list()
    async_agents = await _async_client(workspace.product).agents.list()

    assert [agent["id"] for agent in async_agents] == [agent["id"] for agent in sync_agents]
