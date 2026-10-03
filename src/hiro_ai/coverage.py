"""Machinery for measuring the facade rather than describing it.

:func:`walk` invokes every method the client exposes against a recording transport, so
the set of routes the SDK reaches is observed, not declared. Anything a caller can reach
by chaining attributes and calling methods is reachable here too, which is what makes the
resulting manifest trustworthy enough for CI to gate on.
"""

from __future__ import annotations

import inspect
import pathlib
import re
from collections.abc import Callable
from typing import Any

from hiro_ai.constants import SDK_PACKAGE_NAME

SENTINEL = "00000000-0000-4000-8000-000000000000"
"""Stands in for every path parameter, so a driven URL can be read back as a route.

Shaped like a UUID because one of the parameters it stands in for is an agent id, which
:func:`~hiro_ai.client._identity` refuses unless it parses as one. A sentinel that did
not parse would abort the walk at ``agent()`` and silently drop the entire run plane
from the recorded surface rather than failing loudly.
"""

PARAM = "*"

MAX_DEPTH = 4
"""How deep a chain of sub-resources may nest before the walk gives up."""

SKIP = frozenset({"raw", "config", "identity", "id", "slug", "name", "close", "aclose"})
"""Attributes the walk must not enter.

``raw`` takes an arbitrary path, so driving it would record the sentinel itself rather
than a route the API serves; ``close``/``aclose`` are lifecycle, not routes, and driving
them mid-walk would tear down the pool the remaining methods are being measured over;
the rest are plain data.
"""

COVERAGE_FILE = pathlib.Path(__file__).resolve().parents[2] / "coverage.json"

_TEMPLATE = re.compile(r"^\{.+\}$")
_ORIGIN = re.compile(r"^https?://[^/]+")


def normalize_path(value: str) -> str:
    """A driven URL or an OpenAPI template, reduced to the route both describe."""
    without_origin = _ORIGIN.sub("", value)
    without_query = without_origin.split("?", 1)[0]
    parts = without_query.split("/")
    return "/".join(PARAM if part == SENTINEL or _TEMPLATE.match(part) else part for part in parts)


def _required_count(method: Callable[..., Any]) -> int:
    """How many positional arguments this method insists on."""
    try:
        signature = inspect.signature(method)
    except (TypeError, ValueError):
        return 0
    kinds = (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    return sum(
        1
        for parameter in signature.parameters.values()
        if parameter.kind in kinds and parameter.default is inspect.Parameter.empty
    )


class _Argument(str):
    """The sentinel, standing in for an id and for any object an argument may be.

    A plain string covers every path parameter, but ``resume`` takes a
    :class:`~hiro_ai.agent.ResumeTarget` and reads ``.conversation`` off it. Answering any
    unknown attribute with the sentinel itself lets one value serve both roles, so the
    walk drives those methods instead of silently skipping them.
    """

    __slots__ = ()

    def __new__(cls) -> _Argument:
        return super().__new__(cls, SENTINEL)

    def __getattr__(self, name: str) -> _Argument:
        return self


def _is_namespace(value: Any) -> bool:
    """Whether this is one of the SDK's own objects, rather than data or a builtin."""
    if isinstance(value, str | bytes | int | float | bool):
        return False
    return hasattr(value, "__dict__") and type(value).__module__.startswith(SDK_PACKAGE_NAME)


def _invoke(method: Callable[..., Any], depth: int) -> None:
    """Call one method with sentinel arguments and follow whatever it hands back.

    A method either performs a request (which the recording transport has already seen)
    or returns a nested namespace, as ``tables.rows(id)`` does — so the result is
    recursed into when it is one.
    """
    try:
        result = method(*[_Argument() for _ in range(_required_count(method))])
    except Exception:
        return
    if hasattr(result, "__next__"):
        _pull_once(result)
        return
    if _is_namespace(result):
        walk(result, depth + 1)


def _pull_once(iterator: Any) -> None:
    """``stream()`` issues no request until it is pulled, so the walk pulls it once."""
    try:
        next(iterator)
    except Exception:
        return


def walk(node: Any, depth: int = 0) -> None:
    """Drive every reachable method on ``node``, recording the routes each one requests."""
    if depth > MAX_DEPTH:
        return
    for name in dir(node):
        if name.startswith("_") or name in SKIP:
            continue
        try:
            value = getattr(node, name)
        except Exception:
            continue
        if callable(value):
            _invoke(value, depth)
        elif _is_namespace(value):
            walk(value, depth + 1)
