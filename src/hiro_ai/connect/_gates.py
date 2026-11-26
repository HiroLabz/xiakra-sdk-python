"""Gates applied in this process: guardrail verdicts, tool-call decisions and tool wrappers.

``ConnectedAgent.gate(tool)`` returns a tool that asks
:meth:`~hiro_ai.connect.ConnectedAgent.guard_tool_call` before each call and, when refused,
returns a refusal the model can read instead of running. It wraps plain functions (sync or
async), LangChain / LangGraph tools and OpenAI Agents SDK ``FunctionTool``. For Pydantic AI and
CrewAI, gate the function before you turn it into a tool.
"""

from __future__ import annotations

import asyncio
import dataclasses
import functools
import inspect
import json
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

Decision = Literal["allow", "flag", "block", "redact"]
REFUSAL_TEMPLATE = "Tool call refused: {reason}"


@dataclass(frozen=True)
class GuardResult:
    """A guardrail verdict on one piece of text."""

    decision: Decision
    reasons: list[str]
    redacted_text: str | None = None
    skipped: bool = False
    """True when Xiakra could not be reached and the fail mode decided."""

    @property
    def allowed(self) -> bool:
        """False only for ``block``; ``flag`` and ``redact`` let the text through."""
        return self.decision != "block"

    def text(self, original: str) -> str:
        """The text to use: the redacted version when there is one."""
        return self.redacted_text if self.redacted_text is not None else original


@dataclass(frozen=True)
class ToolDecision:
    """Whether one tool call may run."""

    allowed: bool
    decision: Literal["allow", "deny", "approved", "rejected", "expired", "timeout", "skipped"]
    reason: str | None = None
    approval_id: str | None = None

    @property
    def refusal(self) -> str:
        return REFUSAL_TEMPLATE.format(reason=self.reason or self.decision)


class ToolCallRefused(RuntimeError):  # noqa: N818 - reads as the event it reports
    """Raised by a gated tool built with ``on_refuse="raise"``."""

    def __init__(self, tool: str, decision: ToolDecision) -> None:
        super().__init__(f"{tool}: {decision.refusal}")
        self.tool = tool
        self.decision = decision


Guard = Callable[[str, dict[str, Any]], ToolDecision]
OnRefuse = Literal["return", "raise"]


def _refused(name: str, decision: ToolDecision, on_refuse: OnRefuse) -> str:
    if on_refuse == "raise":
        raise ToolCallRefused(name, decision)
    return decision.refusal


def _bound_arguments(
    function: Callable[..., Any], args: tuple[Any, ...], kwargs: dict[str, Any]
) -> dict[str, Any]:
    try:
        bound = inspect.signature(function).bind_partial(*args, **kwargs)
    except (TypeError, ValueError):
        return dict(kwargs)
    return {key: value for key, value in bound.arguments.items() if key not in ("self", "cls")}


def gate_function(
    function: Callable[..., Any], name: str, guard: Guard, on_refuse: OnRefuse
) -> Callable[..., Any]:
    if inspect.iscoroutinefunction(function):

        @functools.wraps(function)
        async def _async(*args: Any, **kwargs: Any) -> Any:
            arguments = _bound_arguments(function, args, kwargs)
            decision = await asyncio.to_thread(guard, name, arguments)
            if not decision.allowed:
                return _refused(name, decision, on_refuse)
            return await function(*args, **kwargs)

        return _async

    @functools.wraps(function)
    def _sync(*args: Any, **kwargs: Any) -> Any:
        decision = guard(name, _bound_arguments(function, args, kwargs))
        if not decision.allowed:
            return _refused(name, decision, on_refuse)
        return function(*args, **kwargs)

    return _sync


def _gate_langchain(tool: Any, guard: Guard, on_refuse: OnRefuse) -> Any:
    from langchain_core.tools import StructuredTool

    def _run(**kwargs: Any) -> Any:
        decision = guard(tool.name, kwargs)
        if not decision.allowed:
            return _refused(tool.name, decision, on_refuse)
        return tool.invoke(kwargs)

    async def _arun(**kwargs: Any) -> Any:
        decision = await asyncio.to_thread(guard, tool.name, kwargs)
        if not decision.allowed:
            return _refused(tool.name, decision, on_refuse)
        return await tool.ainvoke(kwargs)

    return StructuredTool.from_function(
        func=_run,
        coroutine=_arun,
        name=tool.name,
        description=tool.description,
        args_schema=tool.args_schema,
    )


def _gate_openai_agents(tool: Any, guard: Guard, on_refuse: OnRefuse) -> Any:
    original = tool.on_invoke_tool

    async def _invoke(context: Any, raw: str) -> Any:
        try:
            arguments = json.loads(raw) if raw else {}
        except ValueError:
            arguments = {}
        decision = await asyncio.to_thread(
            guard, tool.name, arguments if isinstance(arguments, dict) else {}
        )
        if not decision.allowed:
            return _refused(tool.name, decision, on_refuse)
        return await original(context, raw)

    return dataclasses.replace(tool, on_invoke_tool=_invoke)


def _is_langchain_tool(tool: Any) -> bool:
    """A LangChain ``BaseTool``, including subclasses defined in the app."""
    return hasattr(tool, "invoke") and any(
        (base.__module__ or "").startswith("langchain_core") for base in type(tool).__mro__
    )


def gate_tool(tool: Any, guard: Guard, on_refuse: OnRefuse = "return") -> Any:
    """``tool`` with the guard in front of every call; raises ``TypeError`` for other shapes."""
    if hasattr(tool, "on_invoke_tool") and dataclasses.is_dataclass(tool):
        return _gate_openai_agents(tool, guard, on_refuse)
    if _is_langchain_tool(tool):
        return _gate_langchain(tool, guard, on_refuse)
    if inspect.isfunction(tool) or inspect.ismethod(tool):
        return gate_function(tool, tool.__name__, guard, on_refuse)
    raise TypeError(
        f"Cannot gate a {type(tool).__name__}. Gate the function before making it a tool."
    )


__all__ = [
    "GuardResult",
    "ToolCallRefused",
    "ToolDecision",
    "gate_function",
    "gate_tool",
]
