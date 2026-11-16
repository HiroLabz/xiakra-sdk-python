"""Xiakra-managed tools served to this agent (ADR-0046 phase 3).

A managed tool runs in Xiakra with the workspace's sealed credential. Calling one sends its
arguments to ``POST /v1/connected/{agent_id}/tools/{key}/invoke``. When an approval rule holds
the call, the tool first waits for a person to approve it, then runs it once with that
approval. Credits are charged the same way as for a hosted run.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from hiro_ai.connect._agent import ConnectedAgent


class ManagedTool:
    """One tool from Studio, callable from code: ``agent.tool("slack_get_message")(...)``."""

    def __init__(self, agent: ConnectedAgent, entry: dict[str, Any]) -> None:
        self._agent = agent
        self.key: str = str(entry.get("key", ""))
        self.name: str = str(entry.get("name") or self.key)
        self.description: str = str(entry.get("description", ""))
        schema = entry.get("input_schema")
        self.input_schema: dict[str, Any] = schema if isinstance(schema, dict) else {}

    def __repr__(self) -> str:
        return f"ManagedTool({self.key!r})"

    def __call__(self, **arguments: Any) -> str:
        """Run the tool in Xiakra and return its output, or a refusal the model can read."""
        return self._agent._invoke_managed(self.key, arguments)

    async def acall(self, **arguments: Any) -> str:
        return await asyncio.to_thread(self._agent._invoke_managed, self.key, arguments)

    def openai_schema(self) -> dict[str, Any]:
        """The tool as an OpenAI ``tools=[...]`` entry."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.input_schema,
            },
        }

    def anthropic_schema(self) -> dict[str, Any]:
        """The tool as an Anthropic ``tools=[...]`` entry."""
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": self.input_schema,
        }

    def as_langchain(self) -> Any:
        """A LangChain ``StructuredTool`` (needs ``langchain-core``)."""
        from langchain_core.tools import StructuredTool

        return StructuredTool.from_function(
            func=lambda **kwargs: self(**kwargs),
            coroutine=lambda **kwargs: self.acall(**kwargs),
            name=self.name,
            description=self.description,
            args_schema=self.input_schema,
        )

    def as_function(self) -> Callable[..., str]:
        """A plain function with this tool's name and docstring."""

        def _call(**kwargs: Any) -> str:
            return self(**kwargs)

        _call.__name__ = self.name
        _call.__doc__ = self.description
        return _call


__all__ = ["ManagedTool"]
