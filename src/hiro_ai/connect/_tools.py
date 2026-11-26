"""Describe the tools a codebase defines, so Xiakra can show them in Studio (ADR-0046 phase 2).

Only the name, description and input schema are read, never arguments or results. Supported
shapes:

- LangChain / LangGraph and CrewAI tools (``name``, ``description``, ``args_schema``)
- OpenAI Agents SDK ``FunctionTool`` (``params_json_schema``)
- Pydantic AI ``Tool`` (``function_schema``)
- OpenAI function dicts (``{"type": "function", "function": {...}}``)
- Anthropic tool dicts (``{"name", "description", "input_schema"}``)
- plain Python functions (the signature and type hints)

Anything else is skipped with a debug log, never an error.
"""

from __future__ import annotations

import inspect
import logging
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any, get_type_hints

LOGGER = logging.getLogger("hiro_ai.connect")

_JSON_TYPES: dict[type, str] = {
    str: "string",
    int: "integer",
    float: "number",
    bool: "boolean",
    list: "array",
    dict: "object",
}


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    input_schema: dict[str, Any]
    framework: str

    def payload(self) -> dict[str, Any]:
        return {
            "name": self.name[:128],
            "description": self.description[:2000],
            "input_schema": self.input_schema,
            "framework": self.framework[:64],
        }


def _module_root(obj: Any) -> str:
    return (type(obj).__module__ or "").split(".", 1)[0]


def _pydantic_schema(model: Any) -> dict[str, Any] | None:
    if model is None:
        return None
    if isinstance(model, dict):
        return model
    for attribute in ("model_json_schema", "schema"):
        method = getattr(model, attribute, None)
        if callable(method):
            try:
                schema = method()
            except Exception:  # noqa: BLE001 - a broken schema must not stop the app
                return None
            return schema if isinstance(schema, dict) else None
    return None


def _function_schema(function: Callable[..., Any]) -> dict[str, Any]:
    try:
        hints = get_type_hints(function)
    except Exception:  # noqa: BLE001
        hints = {}
    properties: dict[str, Any] = {}
    required: list[str] = []
    for name, parameter in inspect.signature(function).parameters.items():
        if parameter.kind in (parameter.VAR_POSITIONAL, parameter.VAR_KEYWORD) or name in (
            "self",
            "cls",
            "ctx",
            "context",
        ):
            continue
        hint = hints.get(name)
        origin = getattr(hint, "__origin__", hint)
        kind = _JSON_TYPES.get(origin, "string") if isinstance(origin, type) else "string"
        properties[name] = {"type": kind}
        if parameter.default is inspect.Parameter.empty:
            required.append(name)
    return {"type": "object", "properties": properties, "required": required}


def _args_schema_framework(tool: Any) -> str:
    for base in type(tool).__mro__:
        module = base.__module__ or ""
        if module.startswith("crewai"):
            return "crewai"
        if module.startswith("langchain_core"):
            return "langchain"
    return _module_root(tool) or "python"


def _first_line(text: str | None) -> str:
    return (text or "").strip()


def describe(tool: Any, *, framework: str | None = None) -> ToolSpec | None:
    """One tool as Xiakra stores it, or ``None`` when the shape is not recognised."""
    if isinstance(tool, dict):
        function = tool.get("function") if tool.get("type") == "function" else None
        source = function if isinstance(function, dict) else tool
        name = source.get("name")
        if not isinstance(name, str) or not name:
            return None
        raw_schema = source.get("parameters") or source.get("input_schema") or {}
        return ToolSpec(
            name=name,
            description=_first_line(source.get("description")),
            input_schema=raw_schema if isinstance(raw_schema, dict) else {},
            framework=framework or ("openai" if function else "anthropic"),
        )
    name = getattr(tool, "name", None)
    root = _module_root(tool)
    if isinstance(name, str) and name:
        schema: dict[str, Any] | None = None
        if hasattr(tool, "params_json_schema"):
            schema = getattr(tool, "params_json_schema", None)
            framework = framework or "openai-agents"
        elif hasattr(tool, "function_schema"):
            schema = getattr(getattr(tool, "function_schema", None), "json_schema", None)
            framework = framework or "pydantic-ai"
        elif hasattr(tool, "args_schema"):
            schema = _pydantic_schema(getattr(tool, "args_schema", None))
            framework = framework or _args_schema_framework(tool)
        elif callable(getattr(tool, "function", None)):
            schema = _function_schema(tool.function)
        return ToolSpec(
            name=name,
            description=_first_line(getattr(tool, "description", "")),
            input_schema=schema if isinstance(schema, dict) else {},
            framework=framework or root or "python",
        )
    if inspect.isfunction(tool) or inspect.ismethod(tool):
        return ToolSpec(
            name=tool.__name__,
            description=_first_line(inspect.getdoc(tool)),
            input_schema=_function_schema(tool),
            framework=framework or "python",
        )
    LOGGER.debug("Skipping a tool Xiakra cannot describe: %s", type(tool).__name__)
    return None


def describe_all(tools: Iterable[Any], *, framework: str | None = None) -> list[ToolSpec]:
    """Every recognised tool, the first one winning when two share a name."""
    specs: dict[str, ToolSpec] = {}
    for tool in tools:
        spec = describe(tool, framework=framework)
        if spec is not None and spec.name not in specs:
            specs[spec.name] = spec
    return list(specs.values())


def tool_name(tool: Any) -> str | None:
    """The name a gate checks the call under."""
    if isinstance(tool, dict):
        spec = describe(tool)
        return spec.name if spec is not None else None
    name = getattr(tool, "name", None)
    if isinstance(name, str) and name:
        return name
    return getattr(tool, "__name__", None)


__all__ = ["ToolSpec", "describe", "describe_all", "tool_name"]
