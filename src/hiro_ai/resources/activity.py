"""What the agent remembers, who it talked to, and what it can act through."""

from __future__ import annotations

from collections.abc import Sequence
from urllib.parse import unquote

from hiro_ai.config import RequestSpec
from hiro_ai.constants import DEFAULT_MEMORY_KIND, DEFAULT_SEARCH_LIMIT, HTTP_POST, LIMIT_PARAM
from hiro_ai.resources.base import Call, Namespace, page, query, segment
from hiro_ai.resources.branches import ConversationBranches
from hiro_ai.run_filters import Filters, as_param
from hiro_ai.types import JsonObject, MemoryKind

COMMENTS_PATH = "/v1/comments"
OBSERVABILITY_RUNS_PATH = "/v1/observability/runs"
RUNS_EXPORT_PATH = f"{OBSERVABILITY_RUNS_PATH}/export"
RUNS_IMPORT_PATH = f"{OBSERVABILITY_RUNS_PATH}:import"
AGENT_FEEDBACK_PATH = "/trace-feedback"
EXPORT_JSON = "json"


class Memory[R](Namespace[R]):
    """Long-term memory, scoped to one end user when ``user`` is given.

    ``user`` is the caller's own id for that person — the same string every other call
    takes — not the Hiro row id; the API resolves it to a principal on the way in.
    """

    def add(self, content: str, *, user: str | None = None, kind: MemoryKind | None = None) -> R:
        item: JsonObject = {"content": content, "kind": kind or DEFAULT_MEMORY_KIND}
        if user is not None:
            item["end_user"] = user
        return self._post("/memory", {"items": [item]})

    def search(self, text: str, *, user: str | None = None, limit: int = DEFAULT_SEARCH_LIMIT) -> R:
        search = query({"q": text, "end_user": user, LIMIT_PARAM: limit})
        return self._get(f"/memory/search{search}")


class Conversations[R](ConversationBranches[R]):
    """Conversations stored for this agent, so a caller never builds a messages table."""

    def list(self, *, limit: int | None = None, offset: int | None = None) -> R:
        return self._get(f"/conversations{page(limit, offset)}")

    def summary(self) -> R:
        return self._get("/conversations/summary")


class Runs[R](Namespace[R]):
    """Run history — what the agent did, and why."""

    def list(self, *, limit: int | None = None, offset: int | None = None) -> R:
        return self._get(f"/runs{page(limit, offset)}")

    def get(self, run_id: str) -> R:
        return self._get(f"/runs/{segment(run_id)}")

    def handoffs(self, run_id: str) -> R:
        """The runs of other agents this run asked through ``ask_agent``."""
        return self._get(f"/runs/{segment(run_id)}/handoffs")

    def receipts(self, run_id: str) -> R:
        """The action receipts this one run produced."""
        return self._get(f"/runs/{segment(run_id)}/receipts")

    def search(
        self,
        filter: Filters | None = None,
        *,
        text: str | None = None,
        sort: str | None = None,
        direction: str | None = None,
        limit: int | None = None,
        offset: int | None = None,
    ) -> R:
        """This agent's runs matching ``filter``, newest first unless sorted.

        ``filter`` is a list of conditions (``where("status", "is", "error")``) or the compact
        ``status~is~error;cost_usd~gt~0.02`` text. ``text`` searches previews, details and ids.
        """
        params = {
            "agent_id": self._agent_id,
            "filter": as_param(filter),
            "search": text,
            "sort": sort,
            "direction": direction,
            LIMIT_PARAM: limit,
            "offset": offset,
        }
        return self._call(RequestSpec(f"{OBSERVABILITY_RUNS_PATH}{query(params)}"))

    def export(
        self,
        filter: Filters | None = None,
        *,
        run_ids: Sequence[str] | None = None,
        steps: bool = False,
        payloads: bool = False,
        format: str = EXPORT_JSON,
    ) -> R:
        """This agent's matching runs as a JSON document (``format="csv"`` gives text).

        ``steps`` adds each run's steps and ``payloads`` their input and output (this needs the
        permission to read content). The JSON document can be given to :meth:`import_`.
        """
        include = [name for name, wanted in (("steps", steps), ("payloads", payloads)) if wanted]
        params = {
            "agent_id": self._agent_id,
            "filter": as_param(filter),
            "format": format,
            "run_ids": ",".join(run_ids) if run_ids else None,
            "include": ",".join(include) or None,
        }
        return self._call(RequestSpec(f"{RUNS_EXPORT_PATH}{query(params)}"))

    def import_(self, document: JsonObject) -> R:
        """Store the runs of an exported JSON document; ones already stored are skipped.

        Every run must belong to a Hiro agent in this workspace. The answer lists the run ids
        ``imported``, ``skipped`` and ``failed``.
        """
        return self._call(RequestSpec(RUNS_IMPORT_PATH, method=HTTP_POST, json=document))

    @property
    def _agent_id(self) -> str:
        return unquote(self._base.rstrip("/").rsplit("/", 1)[-1])


class Feedback[R](Namespace[R]):
    """Scores on this agent's real answers."""

    def list(self, *, limit: int | None = None) -> R:
        return self._get(f"/feedback{page(limit)}")

    def summary(self) -> R:
        return self._get("/feedback/summary")

    def score(
        self,
        score_type: str,
        value: bool | int | float | str,
        *,
        run_id: str | None = None,
        span_id: str | None = None,
        conversation_id: str | None = None,
        comment: str | None = None,
    ) -> R:
        """Score a run, one of its steps, or a conversation with one of your score types.

        ``score_type`` is the score type's id (list them in Settings, Scores). Name the run, the
        step (with its run) or the conversation. ``value`` must fit the score type: a boolean, a
        number inside its range, or one of its categories.
        """
        payload: JsonObject = {"config_id": score_type, "value": value}
        for key, target in (
            ("run_id", run_id),
            ("span_id", span_id),
            ("conversation_id", conversation_id),
            ("comment", comment),
        ):
            if target is not None:
                payload[key] = target
        return self._post(AGENT_FEEDBACK_PATH, payload)

    def comment(self, target_kind: str, target_id: str, body: str) -> R:
        """Add a comment to a ``run``, ``span`` or ``conversation`` by its id."""
        payload: JsonObject = {"target_kind": target_kind, "target_id": target_id, "body": body}
        return self._call(RequestSpec(COMMENTS_PATH, method=HTTP_POST, json=payload))


class Customers[R](Namespace[R]):
    """End users this agent has seen, as the API's ``principal`` rows."""

    def __init__(self, base: str, call: Call[R]) -> None:
        super().__init__(f"{base}/customers", call)

    def list(self, *, limit: int | None = None) -> R:
        return self._get(query({LIMIT_PARAM: limit}))

    def create(self, customer: JsonObject) -> R:
        return self._post(body=customer)


def rotate_body(
    api_key: str, api_secret: str | None = None, expires_at: str | None = None
) -> JsonObject:
    """The replacement secret for a stored credential; the API never echoes it back."""
    body: JsonObject = {"api_key": api_key}
    if api_secret is not None:
        body["api_secret"] = api_secret
    if expires_at is not None:
        body["expires_at"] = expires_at
    return body


class IntegrationKeys[R](Namespace[R]):
    """Bring-your-own credentials for a connector, keyed by its slug."""

    def list(self) -> R:
        return self._get()

    def set(self, slug: str, credentials: JsonObject) -> R:
        return self._put(f"/{segment(slug)}", credentials)

    def rollback(self, slug: str, version: int) -> R:
        """Promote a prior encrypted generation as a new audited generation."""
        return self._post(f"/{segment(slug)}/rollback", {"version": version})

    def rotate(
        self,
        slug: str,
        api_key: str,
        *,
        api_secret: str | None = None,
        expires_at: str | None = None,
    ) -> R:
        """Replace this agent's own credential secret; the credential keeps its id.

        ``expires_at`` is an ISO 8601 timestamp. Needs the ``manage_agents`` permission.
        """
        return self._post(f"/{segment(slug)}/rotate", rotate_body(api_key, api_secret, expires_at))

    def set_expiry(self, slug: str, expires_at: str | None) -> R:
        """Set when this agent's own credential expires; ``None`` clears the date."""
        return self._put(f"/{segment(slug)}/expiry", {"expires_at": expires_at})

    def delete(self, slug: str) -> R:
        return self._delete(f"/{segment(slug)}")


class Connections[R](Namespace[R]):
    """Credentials this agent holds for the tools it calls."""

    def __init__(self, base: str, call: Call[R]) -> None:
        super().__init__(base, call)
        self.keys: IntegrationKeys[R] = IntegrationKeys(f"{base}/integration-keys", call)


class Triggers[R](Namespace[R]):
    """Cron and webhook triggers that run this agent unattended."""

    def __init__(self, base: str, call: Call[R]) -> None:
        super().__init__(f"{base}/triggers", call)

    def list(self) -> R:
        return self._get()

    def create(self, spec: JsonObject) -> R:
        return self._post(body=spec)

    def update(self, trigger_id: str, changes: JsonObject) -> R:
        return self._patch(f"/{segment(trigger_id)}", changes)

    def test(self, trigger_id: str, payload: JsonObject | None = None) -> R:
        return self._post(f"/{segment(trigger_id)}/test", {"payload": payload or {}})

    def logs(self, trigger_id: str) -> R:
        return self._get(f"/{segment(trigger_id)}/logs")

    def delete(self, trigger_id: str) -> R:
        return self._delete(f"/{segment(trigger_id)}")
