"""The three contracts the SDK gained, plus the call that shipped broken without them.

Everything here is deliberately live. ``close_thread`` posted no body for a whole
release because every test in this package stubs the transport, and a stub answers 200
to a body the API would have refused; the agent selector is a *header*, which a
body-reading test cannot see at all; and an approval token only exists while a real run
is really paused. So each of these fails against a stub and only passes against a server.

Skipped unless ``HIRO_E2E_BASE_URL`` and ``HIRO_API_KEY`` are both set.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import pytest

from e2e.live_support import (
    LIVE,
    OUTPUT_SCHEMA_NAME,
    SKIP_REASON,
    Workspace,
    error_from,
    unique,
)
from hiro_ai.errors import HiroError, ValidationError

pytestmark = pytest.mark.skipif(not LIVE, reason=SKIP_REASON)

GATED_TOOL = "memory_add"
GATE_PROMPT = "You always use the memory_add tool to save anything the user asks you to remember."
GATED_FIELDS = ("enabled_tools", "approval_required_tools", "system_prompt")
APPROVAL_KIND = "tool_approval"

CLOSED = "closed"
NEEDS_INPUT = "needs_input"
PENDING = "pending"

INVOICE = "Invoice total: 42 dollars. Customer: Acme."
REMEMBER = "Remember that my favourite colour is cerulean."
EVENTS_FIELD = "events"


@pytest.fixture
def gated_agent(workspace: Workspace) -> Iterator[Any]:
    """The shared agent, temporarily gating one tool it reliably reaches for.

    Reconfigured in place rather than provisioned as a third agent: the workspace sits at
    its plan's agent cap, where one more is a 409 rather than a slow test.
    """
    agent = workspace.client.agent(workspace.shared_id)
    before = agent.config()
    agent.configure(
        {
            "enabled_tools": [GATED_TOOL],
            "approval_required_tools": [GATED_TOOL],
            "system_prompt": GATE_PROMPT,
        }
    )
    try:
        yield agent
    finally:
        agent.configure({field: before[field] for field in GATED_FIELDS})


def test_close_thread_closes_the_thread_a_run_opened(workspace: Workspace) -> None:
    """The regression: this posted no body at all and every call was a 422."""
    result = workspace.client.agent(workspace.shared_id).run("Say hello.")

    closed = workspace.client.conversations.close_thread(
        result["conversation_id"], result["thread_id"], transcript="user: hello"
    )

    assert closed["id"] == result["thread_id"]
    assert closed["status"] == CLOSED
    assert closed["closed_at"] is not None


def test_fill_through_a_handle_is_billed_to_that_handles_agent(workspace: Workspace) -> None:
    """``fill`` ran, was configured by and was billed to the KEY's agent, not the handle's."""
    agent = workspace.client.agent(workspace.shared_id)
    before = agent.usage()[EVENTS_FIELD]

    assert agent.fill("description", "an agent that books flights")

    assert agent.usage()[EVENTS_FIELD] > before


def test_extract_reads_the_schema_registry_of_the_handles_own_agent(
    workspace: Workspace,
) -> None:
    """The proof that it is the handle, not the key, choosing the agent.

    The tenant key is bound to no agent, so the workspace-level twin of this call falls
    back to the tenant default — which has never heard of this schema. One route, one
    key, two answers, and the only difference is the agent the handle names.
    """
    agent = workspace.client.agent(workspace.shared_id)

    extracted = agent.knowledge.extract(INVOICE, OUTPUT_SCHEMA_NAME, filename="invoice.txt")
    assert extracted["schema_name"] == OUTPUT_SCHEMA_NAME

    unattributed = error_from(
        lambda: workspace.client.documents.extract(
            INVOICE, OUTPUT_SCHEMA_NAME, filename="invoice.txt"
        )
    )
    assert isinstance(unattributed, HiroError)
    assert OUTPUT_SCHEMA_NAME in str(unattributed)


def test_a_new_conversation_replaces_the_one_the_turn_would_have_rejoined(
    workspace: Workspace,
) -> None:
    """There was previously no way to start one: no id rejoined an immortal thread."""
    agent = workspace.client.agent(workspace.shared_id)
    user = unique("newconv")

    first = agent.run("First turn.", user=user)
    second = agent.run("Fresh start.", user=user, new_conversation=True)

    assert second["conversation_id"] != first["conversation_id"]
    replaced = workspace.client.conversations.get(first["conversation_id"])
    assert replaced["status"] == CLOSED, "History must be closed, never destroyed."


def test_two_sessions_of_one_end_user_get_two_conversations(workspace: Workspace) -> None:
    """``session_id`` was accepted and then ignored; the SDK always sent it."""
    agent = workspace.client.agent(workspace.shared_id)
    user = unique("session")

    one = agent.run("Tab one.", user=user, session=unique("tab"))
    two = agent.run("Tab two.", user=user, session=unique("tab"))

    assert one["conversation_id"] != two["conversation_id"]


def test_naming_a_conversation_and_asking_for_a_new_one_is_refused(workspace: Workspace) -> None:
    """A deliberate 422 rather than a silent winner — and no model call is bought."""
    agent = workspace.client.agent(workspace.shared_id)
    options: Any = {"conversation": unique("cnv"), "new_conversation": True}

    refused = error_from(lambda: agent.run("Which is it?", **options))

    assert isinstance(refused, ValidationError)


def test_an_approval_pause_carries_the_token_the_approvals_route_takes(
    gated_agent: Any, workspace: Workspace
) -> None:
    """The interrupt exposed only ``approval_url``, so callers string-parsed it back out."""
    paused = gated_agent.run(REMEMBER, user=unique("approval"))
    assert paused["status"] == NEEDS_INPUT

    interrupt = paused["interrupt"]
    assert interrupt is not None
    assert interrupt["kind"] == APPROVAL_KIND
    token = interrupt["token"]
    assert token, "An approval pause with no token sends the caller back to the URL parse."
    assert token in (interrupt["approval_url"] or ""), "The URL must stay backward compatible."

    pending = workspace.client.approvals.get(token)
    assert pending["status"] == PENDING
    assert pending["tool"] == GATED_TOOL
