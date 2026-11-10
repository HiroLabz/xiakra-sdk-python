"""Collections that belong to the workspace, not to any one agent.

These hang off the client rather than an agent handle because their paths carry no
agent id — a skill or an HTTP tool is defined once and referenced by many agents.
"""

from __future__ import annotations

from collections.abc import Sequence

from hiro_ai.constants import (
    APPROVE_DECISION,
    DEFAULT_SEARCH_LIMIT,
    DENY_DECISION,
    EXTRACT_PATH,
    HTTP_POST,
    INGEST_PATH,
    LIMIT_PARAM,
    MEMORY_SEARCH_PATH,
)
from hiro_ai.http import RequestSpec
from hiro_ai.resources.base import Call, Collection, Namespace, QueryValue, page, query, segment
from hiro_ai.resources.branches import ConversationBranches
from hiro_ai.types import JsonObject
from hiro_ai.upload import FileContent, extract_parts, upload_parts

CATALOG_PATH = "/catalog"
SUMMARY_PATH = "/summary"
SEARCH_PATH = "/search"
MODULE_CATALOG_PATH = "/modules"
TOOL_CATALOG_PATH = "/tools"
PROVIDERS_STATUS_PATH = "/providers/status"
"""The two capability catalogs, as suffixes under ``/v1/tenant``.

Local rather than in :mod:`hiro_ai.constants` because they are sub-paths, not roots —
``TOOL_CATALOG_PATH`` in particular is not ``TOOLS_PATH``, which is the ``/v1/tools``
root where the workspace's own HTTP tools live.
"""


class Skills[R](Collection[R]):
    """Reusable instruction packs an agent can be given."""

    def versions(self, skill_id: str) -> R:
        """Every saved version of one skill, newest first."""
        return self._get(f"/{segment(skill_id)}/versions")

    def generate(self, messages: list[JsonObject], draft: JsonObject | None = None) -> R:
        """Turn a creator conversation into an editable skill draft."""
        body: JsonObject = {"messages": messages}
        if draft is not None:
            body["draft"] = draft
        return self._post("/creator/generate", body)

    def test(
        self,
        skill_id: str,
        test_input: str,
        expected_behavior: str | None = None,
        *,
        context: dict[str, str] | None = None,
    ) -> R:
        """Execute one example against the exact saved revision.

        ``context`` states what the agent would ALREADY know when the skill runs — an
        order date the conversation supplied, a customer's plan — as facts rather than
        as substitutions. Skills are loaded verbatim, so filling a placeholder in the
        content to make a test pass would prove something the published skill does not
        do. At most 20 fields, 500 characters per value, string values only.
        """
        body: JsonObject = {"test_input": test_input}
        if expected_behavior is not None:
            body["expected_behavior"] = expected_behavior
        if context is not None:
            body["context"] = context
        return self._post(f"/{segment(skill_id)}/test", body)

    def publish(self, skill_id: str, test_attestation: str) -> R:
        """Publish the revision represented by a successful test attestation."""
        return self._post(
            f"/{segment(skill_id)}/publish",
            {"test_attestation": test_attestation},
        )

    def niru_sync(self) -> R:
        """Bring the published skills in line with Niru, the personal assistant.

        Sends the ones Niru lacks and removes the ones it should no longer have. A workspace
        admin maintenance action; it takes no body. Answers ``{synced, removed, refused:
        [{id, name, reason}], pending}``.
        """
        return self._post("/niru-sync")


class Tools[R](Collection[R]):
    """Workspace-wide HTTP tools an agent can be granted."""

    def test(self, config: JsonObject, arguments: JsonObject | None = None) -> R:
        """Execute an exact draft configuration through the server's runtime guards."""
        return self._post("/test", {"config": config, "arguments": arguments or {}})

    def test_workflow(self, tool_id: str, message: str) -> R:
        """Execute a published workflow tool in test mode and return activation proof."""
        return self._post(f"/{segment(tool_id)}/test-workflow", {"message": message})

    def test_saved(self, tool_id: str, arguments: dict[str, str]) -> R:
        """Test a saved web request tool with its stored settings (bought tools too)."""
        return self._post(f"/{segment(tool_id)}/test", {"arguments": arguments})

    def spec(self, tool_id: str, *, format: str = "yaml") -> R:
        """One tool the workspace built, as a ``kind: Tool`` spec document."""
        return self._get(f"/{segment(tool_id)}/spec{query({'format': format})}")


class Catalog[R](Namespace[R]):
    """The two vocabularies an agent's capability fields are chosen from.

    Read-only, and deliberately not hung off :class:`Tools`: ``client.tools`` is bound
    to ``/v1/tools``, the workspace's own HTTP tools, so a ``catalog()`` there would
    reach a different root and leave ``tools.list()`` and ``tools.catalog()`` answering
    about unrelated things.

    The split is the point. ``modules()`` returns MODULE keys, which govern stage-1
    routing and belong in ``enabled_modules``; ``tools()`` returns TOOL keys, which
    govern stage-2 assembly and belong in ``enabled_tools``. Assigning one where the
    other is expected is a 422, and before the two lists were split it was silent.
    """

    def modules(self) -> R:
        """Every MODULE this workspace can route to, assignable as ``enabled_modules``."""
        return self._get(MODULE_CATALOG_PATH)

    def tools(self) -> R:
        """Every TOOL this workspace can assemble, assignable as ``enabled_tools``.

        Built-in tools, each loaded plugin's capability tools, and the workspace's own
        user-defined tools. An empty ``enabled_tools`` already means all of them, so
        assign the keys here only to narrow that.
        """
        return self._get(TOOL_CATALOG_PATH)

    def providers_status(self) -> R:
        """Which model and search providers this workspace has configured and ready."""
        return self._get(PROVIDERS_STATUS_PATH)


class CodeExec[R](Namespace[R]):
    """The workspace's Python requirements for the code runner."""

    def requirements(self) -> R:
        return self._get("/requirements")

    def set_requirements(self, spec: JsonObject) -> R:
        return self._put("/requirements", spec)


class Alerts[R](Collection[R]):
    """Rules that notify a webhook or an address when the fleet misbehaves."""

    def catalog(self) -> R:
        """Which event types exist, and the config keys each one reads."""
        return self._get(CATALOG_PATH)


class Approvals[R](Namespace[R]):
    """The human-in-the-loop pause, addressed by the token a paused run hands back.

    The token is the credential — these two routes take no API key — so it reaches the
    SDK either as ``result["interrupt"]["token"]`` or from wherever the notification
    landed, and the first decision burns it.
    """

    def get(self, token: str) -> R:
        """What is being asked, the form to fill in, and when the token expires."""
        return self._get(f"/{segment(token)}")

    def list(
        self,
        *,
        status: str | None = None,
        agent_id: str | None = None,
        tool: str | None = None,
        older_than_minutes: int | None = None,
    ) -> R:
        """The workspace approval inbox, for a signed-in reviewer's API key (not a token)."""
        filters: dict[str, QueryValue] = {
            "status": status,
            "agent_id": agent_id,
            "tool": tool,
            "older_than_minutes": older_than_minutes,
        }
        return self._get(query(filters))

    def decide(
        self,
        approval_id: str,
        decision: str,
        *,
        edited_action: JsonObject | None = None,
        note: str | None = None,
    ) -> R:
        """Decide an inbox item by id: ``approve``, ``deny`` or ``edit`` with ``edited_action``."""
        body: JsonObject = {"decision": decision}
        if edited_action is not None:
            body["edited_action"] = edited_action
        if note is not None:
            body["note"] = note
        return self._post(f"/{segment(approval_id)}/decide", body)

    def approve(self, token: str, values: JsonObject | None = None, note: str | None = None) -> R:
        return self._decide(token, APPROVE_DECISION, values, note)

    def reject(self, token: str, note: str | None = None) -> R:
        return self._decide(token, DENY_DECISION, None, note)

    def _decide(self, token: str, decision: str, values: JsonObject | None, note: str | None) -> R:
        body: JsonObject = {"decision": decision, "values": values or {}}
        if note is not None:
            body["note"] = note
        return self._post(f"/{segment(token)}", body)


class Instances[R](Namespace[R]):
    """Long-lived agent instances, each with its own principal and budget."""

    def list(self, **filters: QueryValue) -> R:
        return self._get(query(filters))

    def get(self, instance_id: str) -> R:
        return self._get(f"/{segment(instance_id)}")

    def create(self, spec: JsonObject) -> R:
        return self._post(body=spec)

    def update(self, instance_id: str, changes: JsonObject) -> R:
        return self._patch(f"/{segment(instance_id)}", changes)

    def delete(self, instance_id: str) -> R:
        """A soft delete: answers 200 with the instance now ``stopped``."""
        return self._delete(f"/{segment(instance_id)}")

    def summary(self, **filters: QueryValue) -> R:
        return self._get(f"{SUMMARY_PATH}{query(filters)}")

    def events(self, instance_id: str, **filters: QueryValue) -> R:
        return self._get(f"/{segment(instance_id)}/events{query(filters)}")

    def emit(self, instance_id: str, event: JsonObject) -> R:
        return self._post(f"/{segment(instance_id)}/events", event)

    def usage(self, instance_id: str, *, since: str | None = None) -> R:
        return self._get(f"/{segment(instance_id)}/usage{query({'since': since})}")

    def pause(self, instance_id: str) -> R:
        return self._post(f"/{segment(instance_id)}/pause")

    def resume(self, instance_id: str) -> R:
        return self._post(f"/{segment(instance_id)}/resume")


class Agents[R](Namespace[R]):
    """The workspace's agent collection, for agents a generated client does not name."""

    def list(self) -> R:
        return self._get()

    def create(self, spec: JsonObject) -> R:
        return self._post(body=spec)

    def update(self, agent_id: str, changes: JsonObject) -> R:
        """Change one agent, such as ``{"status": "active"}`` after its first publish."""
        return self._patch(f"/{segment(agent_id)}", changes)

    def bulk(
        self,
        action: str,
        *,
        agent_ids: Sequence[str] | None = None,
        team_id: str | None = None,
    ) -> R:
        """``pause``, ``resume`` or ``archive`` many agents, by ``agent_ids`` or a whole team."""
        body: JsonObject = {"action": action}
        if agent_ids is not None:
            body["agent_ids"] = [*agent_ids]
        if team_id is not None:
            body["team_id"] = team_id
        return self._post("/bulk", body)


class Documents[R](Namespace[R]):
    """Every document in the workspace, across agents."""

    def __init__(self, base: str, call: Call[R]) -> None:
        super().__init__(base, call)
        self._extract_path = EXTRACT_PATH

    def list(self, *, limit: int | None = None, offset: int | None = None) -> R:
        return self._get(page(limit, offset))

    def get(self, document_id: str) -> R:
        return self._get(f"/{segment(document_id)}")

    def add(
        self,
        *,
        file: FileContent | None = None,
        filename: str | None = None,
        mime_type: str | None = None,
        url: str | None = None,
        user: str | None = None,
    ) -> R:
        """Upload one document, or hand the API a URL to fetch. Multipart, never JSON."""
        files, fields = upload_parts(
            file=file, filename=filename, mime_type=mime_type, url=url, user=user
        )
        return self._call(RequestSpec(self._base, method=HTTP_POST, files=files, data=fields))

    def search(self, text: str, *, user: str | None = None, limit: int = DEFAULT_SEARCH_LIMIT) -> R:
        return self._post(SEARCH_PATH, {"query": text, "limit": limit, "end_user": user})

    def extract(
        self,
        file: FileContent,
        schema: str,
        *,
        filename: str | None = None,
        mime_type: str | None = None,
        instructions: str | None = None,
    ) -> R:
        """Multipart; the SDK stamps an ``Idempotency-Key`` so a retry replays the result."""
        files, fields = extract_parts(
            file, schema, filename=filename, mime_type=mime_type, instructions=instructions
        )
        return self._call(
            RequestSpec(self._extract_path, method=HTTP_POST, files=files, data=fields)
        )

    def delete(self, document_id: str) -> R:
        return self._delete(f"/{segment(document_id)}")

    def refresh(self, document_id: str) -> R:
        """Re-fetch a URL-sourced document and re-index it."""
        return self._post(f"/{segment(document_id)}/refresh")


class WorkspaceConversations[R](ConversationBranches[R]):
    """Conversations across the workspace; an agent handle scopes the same data to one."""

    def list(self, *, limit: int | None = None, offset: int | None = None) -> R:
        return self._get(page(limit, offset))

    def get(self, conversation_id: str) -> R:
        return self._get(f"/{segment(conversation_id)}")

    def messages(
        self, conversation_id: str, *, limit: int | None = None, offset: int | None = None
    ) -> R:
        return self._get(f"/{segment(conversation_id)}/messages{page(limit, offset)}")

    def summary(self) -> R:
        return self._get(SUMMARY_PATH)

    def close_thread(
        self, conversation_id: str, thread_id: str, *, transcript: str | None = None
    ) -> R:
        """Close a thread; a ``transcript`` is distilled into the principal's memory.

        The body is always sent, empty or not: the route declares a request model, so
        FastAPI requires one even though its single field is optional, and posting
        nothing at all is a 422.
        """
        body: JsonObject = {}
        if transcript is not None:
            body["transcript"] = transcript
        return self._post(f"/{segment(conversation_id)}/threads/{segment(thread_id)}/close", body)

    def delete(self, conversation_id: str) -> R:
        return self._delete(f"/{segment(conversation_id)}")


class WorkspaceFeedback[R](Namespace[R]):
    """Score an answer the agent already gave; the agent handle reads the scores back."""

    def create(self, feedback: JsonObject) -> R:
        return self._post(body=feedback)


class WorkspaceMemory[R](Namespace[R]):
    """Workspace-wide memory: search across agents, and bulk-ingest into it.

    Based on nothing in particular — its two routes are unrelated siblings
    (``/v1/memory/search`` and ``/v1/ingest``), so each is addressed absolutely.
    """

    def search(self, text: str, *, user: str | None = None, limit: int = DEFAULT_SEARCH_LIMIT) -> R:
        search = query({"q": text, "end_user": user, LIMIT_PARAM: limit})
        return self._call(RequestSpec(f"{MEMORY_SEARCH_PATH}{search}"))

    def ingest(self, payload: JsonObject) -> R:
        return self._call(RequestSpec(INGEST_PATH, method=HTTP_POST, json=payload))
