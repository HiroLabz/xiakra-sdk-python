"""Where requests go: only ever a host the caller named.

The SDK used to fall back to a built-in host when neither ``base_url=`` nor
``HIRO_API_BASE`` was set. The first default, ``api.hiro.ai``, is a live server that is
not hiro-ai's, so an unconfigured CLI sent a workspace key to it; the next one did not
resolve at all (ClickUp 14ze67xdcdc). There is no host every caller can be trusted to
mean, so there is no default: an unset base is refused before any request is built,
which is before any credential can leave the process.
"""

from __future__ import annotations

from typing import Final

from hiro_ai.constants import API_BASE_ENV

MISSING_BASE_MESSAGE: Final[str] = (
    f"No API host. Set {API_BASE_ENV} to your hiro-ai API root (for example "
    f"https://api.example.com), or pass base_url=. There is no default host, so your key "
    "is never sent anywhere you did not name."
)


class MissingBaseUrlError(RuntimeError):
    """Raised when no API host was configured."""

    def __init__(self) -> None:
        super().__init__(MISSING_BASE_MESSAGE)


def configured_base_url(*candidates: str | None) -> str | None:
    """The first candidate that is set and not blank, stripped; ``None`` when none is."""
    for candidate in candidates:
        if candidate and candidate.strip():
            return candidate.strip()
    return None


def require_base_url(*candidates: str | None) -> str:
    """:func:`configured_base_url`, refusing with :class:`MissingBaseUrlError` when unset."""
    base = configured_base_url(*candidates)
    if base is None:
        raise MissingBaseUrlError
    return base
