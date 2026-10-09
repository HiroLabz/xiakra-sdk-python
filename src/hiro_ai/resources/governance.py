"""Governance: action receipts, incidents and policy rules.

Workspace-wide groups that sit above any one agent. Receipts are the audit trail of what
agents actually did, incidents are the workspace's record of something going wrong plus
its two emergency switches, and policy rules decide which tool calls run, wait for a
person, or are refused.
"""

from __future__ import annotations

from hiro_ai.resources.base import Namespace, QueryValue, query, segment
from hiro_ai.types import JsonObject


class Receipts[R](Namespace[R]):
    """What agents did, one receipt per tool action, across the whole workspace."""

    def list(
        self,
        *,
        limit: int | None = None,
        offset: int | None = None,
        agent_id: str | None = None,
        tool: str | None = None,
        outcome: str | None = None,
        since: str | None = None,
        until: str | None = None,
    ) -> R:
        """One page of receipts. ``since`` and ``until`` map to the ``from`` and ``to`` filters."""
        return self._get(
            query(
                {
                    "limit": limit,
                    "offset": offset,
                    "agent_id": agent_id,
                    "tool": tool,
                    "outcome": outcome,
                    "from": since,
                    "to": until,
                }
            )
        )

    def export(
        self,
        *,
        agent_id: str | None = None,
        tool: str | None = None,
        outcome: str | None = None,
        since: str | None = None,
        until: str | None = None,
    ) -> R:
        """The matching receipts as CSV text (capped server-side), not parsed JSON."""
        return self._get(
            "/export"
            + query(
                {
                    "agent_id": agent_id,
                    "tool": tool,
                    "outcome": outcome,
                    "from": since,
                    "to": until,
                }
            )
        )


class Incidents[R](Namespace[R]):
    """Incident records, their notes, and the workspace-wide pause and spend freeze."""

    def list(self, *, status: str | None = None) -> R:
        return self._get(query({"status": status}))

    def get(self, incident_id: str) -> R:
        """One incident with its notes."""
        return self._get(f"/{segment(incident_id)}")

    def create(self, title: str, severity: str | None = None) -> R:
        """Open an incident. ``severity`` is ``low``, ``medium`` or ``high``."""
        body: JsonObject = {"title": title}
        if severity is not None:
            body["severity"] = severity
        return self._post(body=body)

    def update(self, incident_id: str, changes: JsonObject) -> R:
        """Change ``title``, ``severity`` or ``status`` (``open``, ``monitoring``, ``resolved``)."""
        return self._patch(f"/{segment(incident_id)}", changes)

    def delete(self, incident_id: str) -> R:
        return self._delete(f"/{segment(incident_id)}")

    def add_note(self, incident_id: str, body: str) -> R:
        return self._post(f"/{segment(incident_id)}/notes", {"body": body})

    def controls(self) -> R:
        """Whether agents are paused and spend is frozen workspace-wide, and why."""
        return self._get("/controls")

    def set_controls(self, changes: JsonObject) -> R:
        """Flip ``agents_paused`` or ``spend_frozen``, each with an optional ``*_reason``."""
        return self._put("/controls", changes)


class Policy[R](Namespace[R]):
    """Rules that allow, hold for approval, or deny an agent's tool calls."""

    def list(
        self,
        *,
        scope: str | None = None,
        team_id: str | None = None,
        agent_id: str | None = None,
    ) -> R:
        """Rules, optionally narrowed to ``workspace``, ``team`` or ``agent`` scope."""
        filters: dict[str, QueryValue] = {"scope": scope, "team_id": team_id, "agent_id": agent_id}
        return self._get(f"/rules{query(filters)}")

    def create(self, rule: JsonObject) -> R:
        """Create a rule. ``name``, ``outcome`` and ``scope`` are required."""
        return self._post("/rules", rule)

    def update(self, rule_id: str, changes: JsonObject) -> R:
        return self._patch(f"/rules/{segment(rule_id)}", changes)

    def delete(self, rule_id: str) -> R:
        return self._delete(f"/rules/{segment(rule_id)}")

    def agent_rules(self, agent_id: str) -> R:
        """Every rule that applies to one agent, with where each came from."""
        return self._get(f"/agents/{segment(agent_id)}/rules")

    def dry_run(self, spec: JsonObject) -> R:
        """Replay recent actions against draft rules without changing anything."""
        return self._post("/dry-run", spec)
