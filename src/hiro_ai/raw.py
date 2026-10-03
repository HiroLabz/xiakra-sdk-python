"""The escape hatch: any endpoint the API serves, whether or not the facade names it.

A hand-written facade is always behind the API by at least one release, and a caller who
hits that edge should reach for one more method — not for ``httpx``, a second copy of the
base URL, and their own retry and error handling. Everything here goes through the same
transport as the typed surface, so auth, retries, idempotency and ``HiroError`` mapping
behave identically.

The path is passed whole (``/v1/...``) rather than assembled, because the point is to
reach routes this module has never heard of.
"""

from __future__ import annotations

from typing import Any

from hiro_ai.constants import HTTP_DELETE, HTTP_GET, HTTP_PATCH, HTTP_POST, HTTP_PUT
from hiro_ai.http import RequestSpec
from hiro_ai.resources.base import Call


class Raw[R]:
    """Untyped access to every route, over the client's own transport.

    Generic in the return type for the same reason the namespaces are: bound to
    :data:`~hiro_ai.resources.base.Awaitable` on the async client, a forgotten ``await``
    on ``raw.post(...)`` is a type error rather than a silently dropped write.
    """

    def __init__(self, call: Call[R]) -> None:
        self._call = call

    def _send(self, method: str, path: str, body: Any | None = None) -> R:
        return self._call(RequestSpec(path, method=method, json=body))

    def get(self, path: str) -> R:
        return self._send(HTTP_GET, path)

    def post(self, path: str, body: Any | None = None) -> R:
        return self._send(HTTP_POST, path, body)

    def patch(self, path: str, body: Any | None = None) -> R:
        return self._send(HTTP_PATCH, path, body)

    def put(self, path: str, body: Any | None = None) -> R:
        return self._send(HTTP_PUT, path, body)

    def delete(self, path: str, body: Any | None = None) -> R:
        return self._send(HTTP_DELETE, path, body)
