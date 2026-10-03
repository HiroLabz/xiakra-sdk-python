"""The plumbing every resource namespace shares.

Written once for both clients: each namespace takes the function that performs a
request, so the sync handle returns values and the async handle returns awaitables
from the same source. Split from :mod:`hiro_ai.agent_resources` so a new capability group
costs one small module rather than another hundred lines in a file nobody can read.
"""

from __future__ import annotations

from collections.abc import Callable, Coroutine, Mapping
from typing import Any
from urllib.parse import quote, urlencode

from hiro_ai.constants import (
    AGENTS_PATH,
    HTTP_DELETE,
    HTTP_PATCH,
    HTTP_POST,
    HTTP_PUT,
    LIMIT_PARAM,
    OFFSET_PARAM,
    QUERY_SEPARATOR,
)
from hiro_ai.http import RequestSpec
from hiro_ai.types import JsonObject

type Call[R] = Callable[[RequestSpec], R]

type Awaitable = Coroutine[Any, Any, Any]
"""What every async namespace method returns: something that must be awaited.

Parameterising the async namespaces with this rather than :data:`~typing.Any` is what
makes a forgotten ``await`` a type error instead of a silently dropped write.
"""

type QueryValue = str | int | float | bool | None


def segment(value: str) -> str:
    """One path segment, safe to interpolate whatever the caller passed.

    Ids reach these paths straight from caller code, and a ``../`` or a bare ``?`` in
    one would otherwise address a different route entirely.
    """
    return quote(str(value), safe="")


def agent_base_path(agent_id: str) -> str:
    """Where every one of this agent's control-plane resources lives."""
    return f"{AGENTS_PATH}/{segment(agent_id)}"


def query(params: Mapping[str, QueryValue]) -> str:
    given = {key: value for key, value in params.items() if value is not None}
    return f"{QUERY_SEPARATOR}{urlencode(given)}" if given else ""


def page(limit: int | None, offset: int | None = None) -> str:
    """The query string for one page of a collection; page 2 is ``offset=limit``."""
    return query({LIMIT_PARAM: limit, OFFSET_PARAM: offset})


class Namespace[R]:
    """A capability group bound to one base path and one transport.

    ``_post`` distinguishes a body of ``None`` from ``{}``: sending nothing where
    FastAPI declared a required request model is a 422, and sending ``{}`` where it
    declared no body parameter is harmless — so each call site picks deliberately.
    """

    def __init__(self, base: str, call: Call[R]) -> None:
        self._base = base
        self._call = call

    def _get(self, path: str = "") -> R:
        return self._call(RequestSpec(f"{self._base}{path}"))

    def _post(self, path: str = "", body: JsonObject | None = None) -> R:
        return self._call(RequestSpec(f"{self._base}{path}", method=HTTP_POST, json=body))

    def _patch(self, path: str, body: JsonObject) -> R:
        return self._call(RequestSpec(f"{self._base}{path}", method=HTTP_PATCH, json=body))

    def _put(self, path: str, body: JsonObject) -> R:
        return self._call(RequestSpec(f"{self._base}{path}", method=HTTP_PUT, json=body))

    def _delete(self, path: str = "") -> R:
        return self._call(RequestSpec(f"{self._base}{path}", method=HTTP_DELETE))


class ProviderConfig[R](Namespace[R]):
    """One provider slot — a GET, an upsert PUT and a DELETE.

    ``clear`` returns the config that takes over rather than nothing: the route answers
    200 with the effective tenant-level settings, because deleting an agent override
    un-shadows the workspace default instead of leaving the agent with no provider.
    """

    def get(self) -> R:
        return self._get()

    def set(self, settings: JsonObject) -> R:
        return self._put("", settings)

    def clear(self) -> R:
        return self._delete()


class Collection[R](Namespace[R]):
    """A workspace collection that is plain list/get/create/update/delete."""

    def list(self) -> R:
        return self._get()

    def get(self, item_id: str) -> R:
        return self._get(f"/{segment(item_id)}")

    def create(self, spec: JsonObject) -> R:
        return self._post(body=spec)

    def update(self, item_id: str, changes: JsonObject) -> R:
        return self._patch(f"/{segment(item_id)}", changes)

    def delete(self, item_id: str) -> R:
        return self._delete(f"/{segment(item_id)}")
