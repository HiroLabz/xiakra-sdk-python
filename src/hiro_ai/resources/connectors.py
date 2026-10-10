"""``client.connectors``: team and workspace credentials, shared by many agents.

An agent's own connections and keys live on the agent handle (``agent.connections``).
Writes here need the ``manage_agents`` permission. Rotation keeps the credential's id,
and no call ever returns a secret.
"""

from __future__ import annotations

from hiro_ai.resources.activity import rotate_body
from hiro_ai.resources.base import Call, Namespace, query, segment
from hiro_ai.types import JsonObject

CONNECTORS_PATH = "/v1/connectors"


class SharedConnections[R](Namespace[R]):
    """Connections shared with a team or the whole workspace."""

    def create(self, spec: JsonObject) -> R:
        """Connect an app for a team or the workspace with a supplied token."""
        return self._post("", spec)

    def update(self, connection_id: str, changes: JsonObject) -> R:
        """Rename, re-key or set the expiry of a shared connection."""
        return self._patch(f"/{segment(connection_id)}", changes)

    def authorize(
        self,
        provider: str,
        scope: str,
        *,
        team_id: str | None = None,
        connection_id: str | None = None,
    ) -> R:
        """Start the OAuth handshake for a shared connection, or reconnect one.

        ``scope`` is ``"team"`` or ``"workspace"``; a team scope also needs ``team_id``.
        """
        params = query({"scope": scope, "team_id": team_id, "connection_id": connection_id})
        return self._post(f"/{segment(provider)}/authorize{params}")

    def delete(self, connection_id: str) -> R:
        return self._delete(f"/{segment(connection_id)}")


class TeamKeys[R](Namespace[R]):
    """The credentials shared with one team."""

    def list(self) -> R:
        return self._get()

    def set(
        self,
        slug: str,
        api_key: str,
        *,
        api_secret: str | None = None,
        base_url: str | None = None,
        expires_at: str | None = None,
    ) -> R:
        """Share a credential with every agent of the team."""
        body: JsonObject = {"api_key": api_key}
        if api_secret is not None:
            body["api_secret"] = api_secret
        if base_url is not None:
            body["base_url"] = base_url
        if expires_at is not None:
            body["expires_at"] = expires_at
        return self._put(f"/{segment(slug)}", body)

    def rotate(
        self,
        slug: str,
        api_key: str,
        *,
        api_secret: str | None = None,
        expires_at: str | None = None,
    ) -> R:
        """Replace the team credential's secret; its id stays the same."""
        return self._post(f"/{segment(slug)}/rotate", rotate_body(api_key, api_secret, expires_at))

    def set_expiry(self, slug: str, expires_at: str | None) -> R:
        """Set when the credential expires; ``None`` clears the date."""
        return self._put(f"/{segment(slug)}/expiry", {"expires_at": expires_at})

    def delete(self, slug: str) -> R:
        """Stop sharing the credential with the team."""
        return self._delete(f"/{segment(slug)}")


class WorkspaceKeys[R](Namespace[R]):
    """Workspace-wide credentials, plus a view across every scope."""

    def __init__(self, root: str, call: Call[R]) -> None:
        super().__init__(f"{root}/keys", call)
        self._root = root
        self._call_keys = call

    def all(self) -> R:
        """Every stored credential at any scope, with its expiry and never its secret."""
        return self._get("/all")

    def rotate(
        self,
        slug: str,
        api_key: str,
        *,
        api_secret: str | None = None,
        expires_at: str | None = None,
    ) -> R:
        """Replace the workspace credential's secret; its id stays the same."""
        return self._post(f"/{segment(slug)}/rotate", rotate_body(api_key, api_secret, expires_at))

    def set_expiry(self, slug: str, expires_at: str | None) -> R:
        """Set when the workspace credential expires; ``None`` clears the date."""
        return self._put(f"/{segment(slug)}/expiry", {"expires_at": expires_at})

    def team(self, team_id: str) -> TeamKeys[R]:
        """The credentials shared with one team."""
        return TeamKeys(f"{self._root}/teams/{segment(team_id)}/keys", self._call_keys)


class Connectors[R](Namespace[R]):
    """Shared connections and keys, above any single agent."""

    def __init__(self, base: str, call: Call[R]) -> None:
        super().__init__(base, call)
        self.shared: SharedConnections[R] = SharedConnections(f"{base}/shared", call)
        self.keys: WorkspaceKeys[R] = WorkspaceKeys(base, call)
