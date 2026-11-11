"""Guardrail checks for an app that calls a model itself."""

from __future__ import annotations

from hiro_ai.resources.base import Namespace
from hiro_ai.types import JsonObject

GUARDRAIL_STAGES = ("input", "tool_result", "output")


class Guardrails[R](Namespace[R]):
    """Run text through this workspace's guardrail policies, without an agent."""

    def check(self, text: str, *, stage: str | None = None, policy_id: str | None = None) -> R:
        """The decision per rule for ``text``, and the redacted text when a rule redacts.

        ``stage`` says where the text sits in a run: ``input`` (the request), ``tool_result``
        or ``output`` (the reply). ``policy_id`` runs one policy only; without it the policies
        shared across the workspace run.
        """
        body: JsonObject = {"text": text}
        if stage is not None:
            body["stage"] = stage
        if policy_id is not None:
            body["policy_id"] = policy_id
        return self._post("/check", body)
