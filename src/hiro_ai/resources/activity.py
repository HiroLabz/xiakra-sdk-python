"""What the agent remembers, who it talked to, and what it can act through."""

from __future__ import annotations

from hiro_ai.constants import DEFAULT_MEMORY_KIND, DEFAULT_SEARCH_LIMIT, LIMIT_PARAM
from hiro_ai.resources.base import Call, Namespace, page, query, segment
from hiro_ai.resources.branches import ConversationBranches
from hiro_ai.types import JsonObject, MemoryKind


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


class Feedback[R](Namespace[R]):
    """Scores on this agent's real answers."""

    def list(self, *, limit: int | None = None) -> R:
        return self._get(f"/feedback{page(limit)}")

    def summary(self) -> R:
        return self._get("/feedback/summary")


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
    """Third-party accounts this agent can act through."""

    def __init__(self, base: str, call: Call[R]) -> None:
        super().__init__(base, call)
        self.keys: IntegrationKeys[R] = IntegrationKeys(f"{base}/integration-keys", call)

    def list(self) -> R:
        return self._get("/connections")

    def create(self, spec: JsonObject) -> R:
        return self._post("/connections", spec)

    def update(self, connection_id: str, changes: JsonObject) -> R:
        return self._patch(f"/connections/{segment(connection_id)}", changes)

    def authorize(self, provider: str) -> R:
        return self._post(f"/connections/{segment(provider)}/authorize")

    def delete(self, connection_id: str) -> R:
        return self._delete(f"/connections/{segment(connection_id)}")

    def catalog(self) -> R:
        return self._get("/connectors")

    def integrations(self) -> R:
        return self._get("/integrations")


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

    def subscribe(self, trigger_id: str, subscription: JsonObject) -> R:
        return self._post(f"/{segment(trigger_id)}/subscribe", subscription)

    def test(self, trigger_id: str, payload: JsonObject | None = None) -> R:
        return self._post(f"/{segment(trigger_id)}/test", {"payload": payload or {}})

    def logs(self, trigger_id: str) -> R:
        return self._get(f"/{segment(trigger_id)}/logs")

    def delete(self, trigger_id: str) -> R:
        return self._delete(f"/{segment(trigger_id)}")
