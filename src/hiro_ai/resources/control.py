"""How an agent is configured, versioned and extended.

The draft/publish pair is the safe way to change a live agent: :meth:`Draft.set` stages
a sparse change, :meth:`Publish.__call__` promotes it to a numbered version, and
:meth:`Versions.restore` puts an older one back — none of which ``configure()`` on the
handle does, because that writes straight through to the running agent.
"""

from __future__ import annotations

from hiro_ai.resources.base import Call, Namespace, ProviderConfig, query, segment
from hiro_ai.types import JsonObject

type Version = int | str
"""``/versions/{version}/restore`` and ``/prompts/{name}/{version}/materialize``."""

SERVERS_PATH = "/mcp-servers"
TOOLS_PATH = "/mcp-tools"


class Model[R](ProviderConfig[R]):
    """The model this agent runs on.

    ``set`` is an upsert, not a patch — the API requires ``model`` on every write and
    resets anything omitted — and ``clear`` answers 200 with the tenant-level config
    the agent falls back to rather than an empty 204.
    """

    def __init__(self, base: str, call: Call[R]) -> None:
        super().__init__(f"{base}/llm", call)


class Keys[R](Namespace[R]):
    """This agent's API keys."""

    def __init__(self, base: str, call: Call[R]) -> None:
        super().__init__(f"{base}/keys", call)

    def list(self) -> R:
        return self._get()

    def create(self, spec: JsonObject | None = None) -> R:
        return self._post(body=spec or {})

    def update(self, key_id: str, changes: JsonObject) -> R:
        return self._patch(f"/{segment(key_id)}", changes)

    def roll(self, key_id: str, options: JsonObject | None = None) -> R:
        """Mint a replacement and keep the old key working for ``grace_hours``."""
        return self._post(f"/{segment(key_id)}/roll", options or {})

    def delete(self, key_id: str) -> R:
        """Revoke a key. It stops authenticating immediately but the row remains.

        :meth:`list` keeps returning it with ``is_active: false`` and a ``revoked_at``,
        because the audit trail of which key was used when outlives the key itself.
        """
        return self._delete(f"/{segment(key_id)}")


class Variables[R](Namespace[R]):
    """This agent's ``<vars.*>`` overrides, layered on the tenant defaults."""

    def __init__(self, base: str, call: Call[R]) -> None:
        super().__init__(f"{base}/variables", call)

    def list(self) -> R:
        return self._get()

    def set(self, spec: JsonObject) -> R:
        """Create or replace this agent's override for ``spec["key"]``."""
        return self._put("", spec)

    def get(self, key: str) -> R:
        return self._get(f"/{segment(key)}")

    def update(self, key: str, changes: JsonObject) -> R:
        return self._patch(f"/{segment(key)}", changes)

    def delete(self, key: str) -> R:
        """Remove the override; the agent falls back to the tenant default."""
        return self._delete(f"/{segment(key)}")


class Versions[R](Namespace[R]):
    """Published snapshots of this agent's configuration, newest first."""

    def __init__(self, base: str, call: Call[R]) -> None:
        super().__init__(f"{base}/versions", call)

    def list(self) -> R:
        return self._get()

    def restore(self, version: Version) -> R:
        return self._post(f"/{segment(str(version))}/restore")

    def rollback(self, version: Version, note: str | None = None) -> R:
        """Restore and immediately publish a new immutable rollback version."""
        return self._post(
            f"/{segment(str(version))}/rollback",
            {} if note is None else {"note": note},
        )

    def publish_as_tool(self, version: Version, spec: JsonObject) -> R:
        return self._post(f"/{segment(str(version))}/workflow-tool", spec)


class Draft[R](Namespace[R]):
    """The staged, unpublished half of this agent's configuration."""

    def __init__(self, base: str, call: Call[R]) -> None:
        super().__init__(f"{base}/draft", call)

    def get(self) -> R:
        return self._get()

    def set(self, changes: JsonObject) -> R:
        return self._put("", changes)

    def discard(self) -> R:
        """Answers 200 with the reverted draft, so the caller sees what it fell back to."""
        return self._delete()


class Spec[R](Namespace[R]):
    """This agent as an agent spec document: export, diff and save as the draft.

    An agent bought on the Marketplace answers 403 ``agent_sealed``: buyers can run and
    change their copy but never export it.
    """

    def __init__(self, base: str, call: Call[R]) -> None:
        super().__init__(f"{base}/spec", call)

    def get(
        self,
        *,
        format: str = "yaml",
        source: str = "draft",
        version: int | None = None,
        include_sample_documents: bool = False,
        licence: str = "proprietary",
    ) -> R:
        return self._get(
            query(
                {
                    "format": format,
                    "source": source,
                    "version": version,
                    "include_sample_documents": include_sample_documents,
                    "licence": licence,
                }
            )
        )

    def diff(self, document: str, *, format: str | None = None) -> R:
        return self._post("/diff", {"document": document, "format": format})

    def save_draft(self, document: str, *, format: str | None = None) -> R:
        """Stage the document as the draft; publishing stays explicit."""
        return self._put("/draft", {"document": document, "format": format})


class Publish[R](Namespace[R]):
    """Promote the staged draft to a numbered version.

    The body is required even when empty: the route declares ``AgentPublishIn``, so
    omitting it entirely is a 422 rather than a publish with no note.
    """

    def __init__(self, base: str, call: Call[R]) -> None:
        super().__init__(f"{base}/publish", call)

    def __call__(self, note: str | None = None, *, override_reason: str | None = None) -> R:
        """Publish; ``override_reason`` publishes although a release rule did not pass."""
        body: JsonObject = {}
        if note is not None:
            body["note"] = note
        if override_reason is not None:
            body["override_reason"] = override_reason
        return self._post(body=body)


class ReleaseChecks[R](Namespace[R]):
    """The release check of the draft under the agent's release rules.

    ``latest`` says how many rules are active and returns the newest check; ``start``
    queues a check (a finished one is reused unless ``rerun``); ``get`` reads its progress
    and per-rule results.
    """

    def __init__(self, base: str, call: Call[R]) -> None:
        super().__init__(f"{base}/release-checks", call)

    def latest(self) -> R:
        return self._get("/latest")

    def start(self, *, rerun: bool = False) -> R:
        return self._post(body={"rerun": rerun})

    def get(self, check_id: str) -> R:
        return self._get(f"/{segment(check_id)}")


class Risk[R](Namespace[R]):
    """How exposed this agent is, summarised from its tools, data and approvals."""

    def __init__(self, base: str, call: Call[R]) -> None:
        super().__init__(f"{base}/risk-summary", call)

    def summary(self) -> R:
        return self._get()


class Subagents[R](Namespace[R]):
    """Specialist agents this one can delegate a step to."""

    def __init__(self, base: str, call: Call[R]) -> None:
        super().__init__(f"{base}/subagents", call)

    def list(self) -> R:
        return self._get()

    def create(self, spec: JsonObject) -> R:
        return self._post(body=spec)

    def update(self, subagent_id: str, changes: JsonObject) -> R:
        return self._patch(f"/{segment(subagent_id)}", changes)

    def delete(self, subagent_id: str) -> R:
        return self._delete(f"/{segment(subagent_id)}")


class Prompts[R](Namespace[R]):
    """Versioned prompt templates owned by this agent."""

    def __init__(self, base: str, call: Call[R]) -> None:
        super().__init__(f"{base}/prompts", call)

    def list(self) -> R:
        return self._get()

    def get(self, name: str) -> R:
        """Every version of one prompt, newest first."""
        return self._get(f"/{segment(name)}")

    def create(self, spec: JsonObject) -> R:
        return self._post(body=spec)

    def activate(self, name: str, version: int) -> R:
        return self._post(f"/{segment(name)}/activate", {"version": version})

    def render(self, name: str, variables: dict[str, str]) -> R:
        return self._post(f"/{segment(name)}/render", {"variables": variables})

    def materialize(self, name: str, version: Version) -> R:
        return self._post(f"/{segment(name)}/{segment(str(version))}/materialize")

    def delete(self, name: str) -> R:
        return self._delete(f"/{segment(name)}")


class Mcp[R](Namespace[R]):
    """MCP servers this agent connects to, and the tools they advertise.

    Based on the agent rather than on ``/mcp-servers`` because the tool catalogue is a
    sibling route (``/mcp-tools``), not a child of the server collection.
    """

    def list(self) -> R:
        return self._get(SERVERS_PATH)

    def get(self, server_id: str) -> R:
        return self._get(f"{SERVERS_PATH}/{segment(server_id)}")

    def add(self, spec: JsonObject) -> R:
        return self._post(SERVERS_PATH, spec)

    def update(self, server_id: str, changes: JsonObject) -> R:
        return self._patch(f"{SERVERS_PATH}/{segment(server_id)}", changes)

    def verify(self, server_id: str) -> R:
        return self._post(f"{SERVERS_PATH}/{segment(server_id)}/verify")

    def activate(self, server_id: str) -> R:
        return self._post(f"{SERVERS_PATH}/{segment(server_id)}/activate")

    def deactivate(self, server_id: str) -> R:
        return self._post(f"{SERVERS_PATH}/{segment(server_id)}/deactivate")

    def delete(self, server_id: str) -> R:
        """Answers 200 with ``{"deleted": true}`` rather than an empty 204."""
        return self._delete(f"{SERVERS_PATH}/{segment(server_id)}")

    def tools(self) -> R:
        """Every tool the agent's registered servers currently advertise."""
        return self._get(TOOLS_PATH)


class Environment[R](Namespace[R]):
    """This agent's managed execution policy and write-only variables."""

    def __init__(self, base: str, call: Call[R]) -> None:
        super().__init__(f"{base}/environment", call)

    def get(self) -> R:
        return self._get()

    def save(self, spec: JsonObject) -> R:
        return self._put("", spec)

    def check(self) -> R:
        return self._post("/check")

    def delete(self) -> R:
        return self._delete()


class Lessons[R](Namespace[R]):
    """Evidence-backed behavior improvements with test and approval gates."""

    def __init__(self, base: str, call: Call[R]) -> None:
        super().__init__(f"{base}/lessons", call)

    def list(self) -> R:
        return self._get()

    def propose(self, spec: JsonObject) -> R:
        return self._post("", spec)

    def update(self, lesson_id: str, changes: JsonObject) -> R:
        return self._patch(f"/{segment(lesson_id)}", changes)

    def test(self, lesson_id: str, example: JsonObject) -> R:
        return self._post(f"/{segment(lesson_id)}/test", example)

    def approve(self, lesson_id: str) -> R:
        return self._post(f"/{segment(lesson_id)}/approve")

    def reject(self, lesson_id: str) -> R:
        return self._post(f"/{segment(lesson_id)}/reject")

    def retire(self, lesson_id: str) -> R:
        return self._post(f"/{segment(lesson_id)}/retire")


class SkillPins[R](Namespace[R]):
    """Which published version of each skill this agent is held to."""

    def __init__(self, base: str, call: Call[R]) -> None:
        super().__init__(f"{base}/skill-pins", call)

    def list(self) -> R:
        return self._get()

    def pin(self, skill_id: str, version: int) -> R:
        """Hold the agent to one published version. Needs ``manage_agents``.

        Built-in skills have a single version and cannot be pinned.
        """
        return self._put(f"/{segment(skill_id)}", {"version": version})

    def unpin(self, skill_id: str) -> R:
        """Let the agent follow the skill's latest published version again."""
        return self._delete(f"/{segment(skill_id)}")
