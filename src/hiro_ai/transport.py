"""The connections one client keeps, and who is allowed to close them.

A fresh ``httpx.Client`` per request pays a TCP and TLS handshake every call and throws
the pool away before it can be reused, which under any load at all is the SDK's largest
avoidable latency. One client per SDK client, created on first use, is what both peer
SDKs do — and it is why they expose ``close()``.

A caller may inject their own configured client (proxies, mTLS, a recorded transport).
That one is used as given and never closed: its lifetime belongs to whoever built it.
"""

from __future__ import annotations

import asyncio

import httpx

type AnyHttpClient = httpx.Client | httpx.AsyncClient


class ConnectionPool:
    """The ``httpx`` clients one :class:`~hiro_ai.config.ClientConfig` reuses."""

    def __init__(self, http_client: AnyHttpClient | None = None) -> None:
        self._sync = http_client if isinstance(http_client, httpx.Client) else None
        self._async = http_client if isinstance(http_client, httpx.AsyncClient) else None
        self._owns_sync = self._sync is None
        self._owns_async = self._async is None
        self._loop: asyncio.AbstractEventLoop | None = None

    def client(self, timeout: float) -> httpx.Client:
        """The pooled sync client, built on first use and reused after."""
        if self._sync is None:
            self._sync = httpx.Client(timeout=timeout)
        return self._sync

    def async_client(self, timeout: float) -> httpx.AsyncClient:
        """The pooled async client, bound to the loop that first asked for it.

        Built here rather than at construction time because a pool created on one event
        loop holds connections no other loop can read from: a client reused across
        ``asyncio.run`` calls hands out sockets whose waiters are already dead. A loop
        this pool has not seen gets its own client.
        """
        loop = asyncio.get_running_loop()
        if self._async is None or (self._owns_async and self._loop is not loop):
            self._async = httpx.AsyncClient(timeout=timeout)
            self._loop = loop
        return self._async

    def close(self) -> None:
        """Release the sync connections this pool owns; an injected client is left open."""
        if self._sync is not None and self._owns_sync:
            self._sync.close()
            self._sync = None

    async def aclose(self) -> None:
        """The awaitable twin of :meth:`close`, releasing both halves of the pool."""
        self.close()
        if self._async is not None and self._owns_async:
            await self._async.aclose()
            self._async = None
            self._loop = None
