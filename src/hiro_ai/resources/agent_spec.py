"""``client.agent_specs``: the public agent spec format (validate, import, JSON Schema).

One versioned document, ``apiVersion: hiro.ai/v1``, carries an agent or a tool for export,
import and Marketplace listings. Exporting one agent lives on the agent handle
(``agent.spec.get``); this namespace holds what is not about one existing agent.
"""

from __future__ import annotations

from hiro_ai.resources.base import Namespace

AGENT_SPECS_PATH = "/v1/agent-specs"


class AgentSpecs[R](Namespace[R]):
    """Validate a spec document, import it as a new draft agent, or fetch the schema."""

    def schema(self) -> R:
        """The JSON Schema every v1 spec document validates against (no key needed)."""
        return self._get("/schema")

    def validate(self, document: str, format: str | None = None) -> R:
        """Parse and check a YAML or JSON document without writing anything."""
        return self._post("/validate", {"document": document, "format": format})

    def import_spec(
        self,
        document: str,
        *,
        format: str | None = None,
        include_sample_documents: bool = True,
    ) -> R:
        """Create a new draft agent (or tool) from a document; returns its setup checklist."""
        return self._post(
            "/import",
            {
                "document": document,
                "format": format,
                "include_sample_documents": include_sample_documents,
            },
        )
