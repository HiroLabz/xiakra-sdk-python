"""``ConnectedAgent``: instructions managed in Xiakra Studio, served to this process.

The agent pulls ``GET /v1/connected/{agent_id}/config`` once at start, then every
``poll_seconds`` on a daemon thread with the last ETag. Nothing here raises after
construction: when Xiakra is unreachable the agent keeps the version it has, then the disk
cache, then the instructions passed in code (``source`` says which).
"""

from __future__ import annotations

import logging
import random
import threading
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Final, Literal

import httpx

from hiro_ai.connect._cache import CachedConfig, cache_path, read_cache, write_cache

LOGGER = logging.getLogger("hiro_ai.connect")
CONFIG_PATH: Final[str] = "/v1/connected/{agent_id}/config"
MAX_BACKOFF_SECONDS: Final[float] = 300.0
REQUEST_TIMEOUT_SECONDS: Final[float] = 10.0
NO_PUBLISHED_CONFIG: Final[str] = "no_published_config"
FALLBACK_WARNING: Final[str] = (
    "Xiakra has no published instructions for this environment yet; using the "
    "fallback instructions passed to connect()."
)

Source = Literal["live", "cache", "fallback"]


class ConnectedAgent:
    """The instructions this environment is served, kept current in the background."""

    def __init__(
        self,
        *,
        agent_id: str,
        api_key: str,
        base_url: str,
        fallback_instructions: str,
        poll_seconds: float,
        cache_dir: str | Path,
        transport: httpx.BaseTransport | None = None,
        on_change: Callable[[ConnectedAgent], None] | None = None,
        start_polling: bool = True,
    ) -> None:
        self.agent_id = agent_id
        self._fallback = fallback_instructions
        self._poll_seconds = max(1.0, poll_seconds)
        self._cache_file = cache_path(cache_dir, agent_id)
        self._on_change = on_change
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._warned_fallback = False
        self._client = httpx.Client(
            base_url=base_url.rstrip("/"),
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=REQUEST_TIMEOUT_SECONDS,
            transport=transport,
            follow_redirects=False,
        )
        self._current: CachedConfig | None = None
        self._source: Source = "fallback"
        cached = read_cache(self._cache_file, agent_id)
        if cached is not None:
            self._current, self._source = cached, "cache"
        self._safe_refresh()
        if self._source == "fallback":
            self._warn_fallback()
        self._thread: threading.Thread | None = None
        if start_polling:
            self._thread = threading.Thread(
                target=self._poll, name="xiakra-config-poll", daemon=True
            )
            self._thread.start()

    @property
    def instructions(self) -> str:
        """The served instructions, or the fallback passed in code."""
        with self._lock:
            return self._current.instructions if self._current else self._fallback

    @property
    def variables(self) -> dict[str, str]:
        with self._lock:
            return dict(self._current.variables) if self._current else {}

    @property
    def version(self) -> int | None:
        """The published version in use, or ``None`` on the fallback."""
        with self._lock:
            return self._current.version if self._current else None

    @property
    def source(self) -> Source:
        """``live`` (from Xiakra), ``cache`` (from disk) or ``fallback`` (from code)."""
        with self._lock:
            return self._source

    def refresh(self) -> bool:
        """Pull now. True when the served version changed. Raises on network errors."""
        etag = self._current.etag if self._current else None
        response = self._client.get(
            CONFIG_PATH.format(agent_id=self.agent_id),
            headers={"If-None-Match": etag} if etag else None,
        )
        if response.status_code == httpx.codes.NOT_MODIFIED:
            with self._lock:
                self._source = "live"
            return False
        if response.status_code == httpx.codes.NOT_FOUND and _error_code(response) == (
            NO_PUBLISHED_CONFIG
        ):
            return False
        response.raise_for_status()
        body = response.json()
        fresh = CachedConfig(
            agent_id=self.agent_id,
            version=int(body["version"]),
            etag=response.headers.get("etag", ""),
            instructions=str(body["instructions"]),
            variables={str(k): str(v) for k, v in (body.get("variables") or {}).items()},
            fetched_at=datetime.now(UTC).isoformat(),
        )
        with self._lock:
            changed = self._current is None or self._current.version != fresh.version
            self._current, self._source = fresh, "live"
        write_cache(self._cache_file, fresh)
        if changed:
            LOGGER.info("Xiakra instructions version %s is now in use.", fresh.version)
            if self._on_change is not None:
                self._on_change(self)
        return changed

    def _safe_refresh(self) -> bool:
        try:
            return self.refresh()
        except Exception as error:  # noqa: BLE001 - polling must never take the app down
            LOGGER.warning("Could not reach Xiakra for instructions: %s", type(error).__name__)
            return False

    def _warn_fallback(self) -> None:
        if not self._warned_fallback:
            self._warned_fallback = True
            LOGGER.warning(FALLBACK_WARNING)

    def _poll(self) -> None:
        delay = self._poll_seconds
        while not self._stop.wait(delay):
            try:
                self.refresh()
                delay = self._poll_seconds
            except Exception as error:  # noqa: BLE001 - keep polling with backoff
                LOGGER.debug("Xiakra config poll failed: %s", type(error).__name__)
                delay = min(MAX_BACKOFF_SECONDS, delay * 2) * random.uniform(0.8, 1.2)  # noqa: S311

    def close(self) -> None:
        """Stop polling and close the HTTP client."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=REQUEST_TIMEOUT_SECONDS)
        self._client.close()

    def __enter__(self) -> ConnectedAgent:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def _error_code(response: httpx.Response) -> str | None:
    try:
        error = response.json().get("error")
    except ValueError:
        return None
    return error.get("code") if isinstance(error, dict) else None
