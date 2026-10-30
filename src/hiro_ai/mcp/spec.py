"""What gets registered: one Hiro MCP server, resolved from the environment.

The credential is read from ``HIRO_API_KEY`` and never accepted as a command-line
argument. A key passed as an argument lands in shell history and in the process list,
where it outlives the terminal it was typed into.

Registering an HTTP server means writing that key into a config file under the user's
home directory. :func:`secret_warning` exists so the command always says which file now
holds a credential — a secret written silently is a secret nobody rotates.
"""

from __future__ import annotations

import dataclasses
import os
from typing import Final

from hiro_ai.base_url import require_base_url
from hiro_ai.constants import API_BASE_ENV, API_KEY_ENV

SERVER_NAME: Final[str] = "hiro"
MCP_PATH: Final[str] = "/v1/mcp"

AUTHORIZATION_HEADER: Final[str] = "Authorization"
BEARER_PREFIX: Final[str] = "Bearer"

TRANSPORT_HTTP: Final[str] = "http"
TRANSPORT_REMOTE: Final[str] = "remote"

MISSING_KEY_MESSAGE: Final[str] = (
    f"{API_KEY_ENV} is not set. Create a workspace API key with the 'mcp:control:write' "
    f"scope, then: export {API_KEY_ENV}=hiro_sk_..."
)


class MissingApiKeyError(RuntimeError):
    """Raised when no credential is available to register."""


@dataclasses.dataclass(frozen=True)
class McpServerSpec:
    """The Hiro MCP server, as every host target needs to describe it."""

    name: str
    url: str
    api_key: str

    @property
    def auth_headers(self) -> dict[str, str]:
        """The header a host must send for the server to authenticate the call."""
        return {AUTHORIZATION_HEADER: f"{BEARER_PREFIX} {self.api_key}"}


def mcp_url(base_url: str) -> str:
    """The MCP endpoint for an API base, tolerating a trailing slash."""
    return f"{base_url.rstrip('/')}{MCP_PATH}"


def resolve_spec(environ: dict[str, str] | None = None) -> McpServerSpec:
    """Build the spec from the environment, or explain exactly what is missing."""
    env = os.environ if environ is None else environ
    api_key = (env.get(API_KEY_ENV) or "").strip()
    if not api_key:
        raise MissingApiKeyError(MISSING_KEY_MESSAGE)
    base_url = require_base_url(env.get(API_BASE_ENV))
    return McpServerSpec(name=SERVER_NAME, url=mcp_url(base_url), api_key=api_key)


def secret_warning(paths: list[str]) -> str:
    """The one line that must be printed whenever a key was written to disk."""
    return (
        "These files now contain your API key — treat them as secrets and do not commit "
        f"them: {', '.join(paths)}"
    )


__all__ = [
    "AUTHORIZATION_HEADER",
    "MISSING_KEY_MESSAGE",
    "MCP_PATH",
    "McpServerSpec",
    "MissingApiKeyError",
    "SERVER_NAME",
    "TRANSPORT_HTTP",
    "TRANSPORT_REMOTE",
    "mcp_url",
    "resolve_spec",
    "secret_warning",
]
