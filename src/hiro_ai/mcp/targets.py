"""One entry per coding agent, because no two of them store MCP servers the same way.

The variation is real and none of it is guessable, which is the whole reason this module
exists rather than one write of one config file:

=============  ======================================  ===============  ======================
host           config file                             top-level key    auth
=============  ======================================  ===============  ======================
Claude Code    ``~/.claude.json``                      ``mcpServers``   inline header
Cursor         ``~/.cursor/mcp.json``                  ``mcpServers``   inline header
VS Code        ``<user dir>/mcp.json``                 ``servers``      inline header
Codex          ``~/.codex/config.toml``                ``mcp_servers``  ``bearer_token_env_var``
opencode       ``~/.config/opencode/opencode.json``    ``mcp``          inline header
Windsurf       ``~/.codeium/windsurf/mcp_config.json`` ``mcpServers``   inline header
=============  ======================================  ===============  ======================

**Codex is the exception, and it matters.** It does not read an inline ``headers`` table at all:
its only bearer option is ``bearer_token_env_var``, naming an environment variable it reads at
launch (``codex mcp add --bearer-token-env-var``). Writing headers there produced a server Codex
listed as ``enabled`` with ``Auth: Unsupported`` — registered, unauthenticated, and 401 on every
call. That was found by running the real ``codex mcp list``, not by reading its docs, which is the
only way this class of mistake surfaces.

One upside falls out of it: Codex's config never holds the key, so it is not named in the
secret warning.

A target is only written when it is *detected*, so ``configure`` never creates config
for a tool the developer does not use. Detection looks for the tool's own directory or
executable rather than its MCP file, which usually does not exist until something
registers a server.
"""

from __future__ import annotations

import dataclasses
import os
import pathlib
import shutil
import sys
from collections.abc import Callable
from typing import Any, Final

from hiro_ai.constants import API_KEY_ENV
from hiro_ai.mcp.spec import TRANSPORT_HTTP, TRANSPORT_REMOTE, McpServerSpec

KEY_MCP_SERVERS: Final[str] = "mcpServers"
KEY_SERVERS: Final[str] = "servers"
KEY_MCP: Final[str] = "mcp"
KEY_MCP_SERVERS_TOML: Final[str] = "mcp_servers"

KEY_TYPE: Final[str] = "type"
KEY_URL: Final[str] = "url"
KEY_HEADERS: Final[str] = "headers"
KEY_ENABLED: Final[str] = "enabled"
KEY_BEARER_ENV: Final[str] = "bearer_token_env_var"

FORMAT_JSON: Final[str] = "json"
FORMAT_TOML: Final[str] = "toml"


@dataclasses.dataclass(frozen=True)
class HostTarget:
    """One coding agent: where its config lives, and how an entry is shaped for it."""

    key: str
    display_name: str
    config_path: Callable[[], pathlib.Path]
    container_key: str
    entry: Callable[[McpServerSpec], dict[str, Any]]
    is_detected: Callable[[], bool]
    file_format: str = FORMAT_JSON
    embeds_secret: bool = True
    """Whether this host's entry puts the API key IN the config file.

    False for Codex, which names an environment variable instead. Drives two things: the
    secret warning must not name a file that holds no secret, and the developer must be told
    to export the variable or the registration is inert.
    """

    needs_env_var: str | None = None
    """The environment variable this host reads the token from, when it does."""


def _home() -> pathlib.Path:
    return pathlib.Path.home()


def _xdg_config_home() -> pathlib.Path:
    configured = os.environ.get("XDG_CONFIG_HOME")
    return pathlib.Path(configured) if configured else _home() / ".config"


def _vscode_user_dir() -> pathlib.Path:
    """VS Code's per-user directory, which is platform-specific.

    Windows is included because a developer on Windows is the case most likely to be
    silently skipped otherwise — the POSIX paths simply do not exist there, so detection
    would report "not found" for an installed editor.
    """
    if sys.platform == "darwin":
        return _home() / "Library" / "Application Support" / "Code" / "User"
    if sys.platform.startswith("win"):
        appdata = os.environ.get("APPDATA")
        base = pathlib.Path(appdata) if appdata else _home() / "AppData" / "Roaming"
        return base / "Code" / "User"
    return _xdg_config_home() / "Code" / "User"


def _opencode_config_path() -> pathlib.Path:
    """opencode accepts ``opencode.json`` or ``opencode.jsonc``; prefer an existing one."""
    directory = _xdg_config_home() / "opencode"
    jsonc = directory / "opencode.jsonc"
    if jsonc.exists():
        return jsonc
    return directory / "opencode.json"


def _http_entry(spec: McpServerSpec) -> dict[str, Any]:
    """The shape most hosts accept: an explicit http transport with auth headers."""
    return {KEY_TYPE: TRANSPORT_HTTP, KEY_URL: spec.url, KEY_HEADERS: spec.auth_headers}


def _bare_url_entry(spec: McpServerSpec) -> dict[str, Any]:
    """For hosts that infer the transport from the presence of ``url``."""
    return {KEY_URL: spec.url, KEY_HEADERS: spec.auth_headers}


def _codex_entry(spec: McpServerSpec) -> dict[str, Any]:
    """Codex's shape: a URL plus the NAME of the env var holding the bearer token.

    Verified against ``codex mcp add --url ... --bearer-token-env-var ...`` — this is exactly
    what Codex writes for itself, and ``codex mcp list`` then reports ``Auth: Bearer token``
    instead of ``Unsupported``.
    """
    return {KEY_URL: spec.url, KEY_BEARER_ENV: API_KEY_ENV}


def _remote_entry(spec: McpServerSpec) -> dict[str, Any]:
    """opencode names the remote transport ``remote`` and wants an explicit enable."""
    return {
        KEY_TYPE: TRANSPORT_REMOTE,
        KEY_URL: spec.url,
        KEY_ENABLED: True,
        KEY_HEADERS: spec.auth_headers,
    }


def _detects_path(*candidates: Callable[[], pathlib.Path]) -> Callable[[], bool]:
    return lambda: any(candidate().exists() for candidate in candidates)


def _detects_executable(name: str) -> Callable[[], bool]:
    return lambda: shutil.which(name) is not None


def _detects_any(*checks: Callable[[], bool]) -> Callable[[], bool]:
    return lambda: any(check() for check in checks)


HOST_TARGETS: Final[tuple[HostTarget, ...]] = (
    HostTarget(
        key="claude-code",
        display_name="Claude Code",
        config_path=lambda: _home() / ".claude.json",
        container_key=KEY_MCP_SERVERS,
        entry=_http_entry,
        is_detected=_detects_any(
            _detects_executable("claude"),
            _detects_path(lambda: _home() / ".claude", lambda: _home() / ".claude.json"),
        ),
    ),
    HostTarget(
        key="cursor",
        display_name="Cursor",
        config_path=lambda: _home() / ".cursor" / "mcp.json",
        container_key=KEY_MCP_SERVERS,
        entry=_bare_url_entry,
        is_detected=_detects_path(lambda: _home() / ".cursor"),
    ),
    HostTarget(
        key="vscode",
        display_name="VS Code",
        config_path=lambda: _vscode_user_dir() / "mcp.json",
        container_key=KEY_SERVERS,
        entry=_http_entry,
        is_detected=_detects_any(_detects_executable("code"), _detects_path(_vscode_user_dir)),
    ),
    HostTarget(
        key="codex",
        display_name="Codex",
        config_path=lambda: _home() / ".codex" / "config.toml",
        container_key=KEY_MCP_SERVERS_TOML,
        entry=_codex_entry,
        is_detected=_detects_any(
            _detects_executable("codex"), _detects_path(lambda: _home() / ".codex")
        ),
        file_format=FORMAT_TOML,
        embeds_secret=False,
        needs_env_var=API_KEY_ENV,
    ),
    HostTarget(
        key="opencode",
        display_name="opencode",
        config_path=_opencode_config_path,
        container_key=KEY_MCP,
        entry=_remote_entry,
        is_detected=_detects_any(
            _detects_executable("opencode"),
            _detects_path(lambda: _xdg_config_home() / "opencode"),
        ),
    ),
    HostTarget(
        key="windsurf",
        display_name="Windsurf",
        config_path=lambda: _home() / ".codeium" / "windsurf" / "mcp_config.json",
        container_key=KEY_MCP_SERVERS,
        entry=_bare_url_entry,
        is_detected=_detects_path(lambda: _home() / ".codeium" / "windsurf"),
    ),
)

TARGETS_BY_KEY: Final[dict[str, HostTarget]] = {target.key: target for target in HOST_TARGETS}


__all__ = [
    "FORMAT_JSON",
    "FORMAT_TOML",
    "HOST_TARGETS",
    "KEY_BEARER_ENV",
    "TARGETS_BY_KEY",
    "HostTarget",
]
