"""``client.templates``: workspace templates for starting an agent or a workflow.

A template is one agent spec document, saved by the workspace or shipped by Hiro.
Installing one creates a draft agent and returns its setup checklist, so nothing goes live
until someone connects what the checklist names. Applying a workflow template to an
existing agent lives on that agent (``agent.workflow.from_template``).
"""

from __future__ import annotations

from hiro_ai.resources.base import Namespace, query, segment
from hiro_ai.types import JsonObject

TEMPLATES_PATH = "/v1/workspace-templates"


class Templates[R](Namespace[R]):
    """List, save, install and delete workspace templates."""

    def list(self, kind: str | None = None) -> R:
        """This workspace's templates first, then the ones Hiro ships."""
        return self._get(query({"kind": kind}))

    def save(
        self,
        agent_id: str,
        name: str,
        *,
        kind: str | None = None,
        description: str | None = None,
    ) -> R:
        """Save an agent, or the workflow on its canvas, as a template (``manage_agents``)."""
        body: JsonObject = {"agent_id": agent_id, "name": name}
        if kind is not None:
            body["kind"] = kind
        if description is not None:
            body["description"] = description
        return self._post("", body)

    def install(self, template_id: str, name: str | None = None) -> R:
        """Create a new draft agent from an agent template; ``name`` replaces its own."""
        return self._post(
            f"/{segment(template_id)}/install", {} if name is None else {"name": name}
        )

    def delete(self, template_id: str) -> R:
        """Delete one of this workspace's own templates."""
        return self._delete(f"/{segment(template_id)}")
