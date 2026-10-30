"""``hiro mcp configure`` and ``hiro mcp status`` without the process: argv in, code out.

Mirrors :mod:`hiro_ai.generate.run` — the same shape, so both commands are tested the
same way and neither needs a real filesystem to exercise.

``configure`` is idempotent. Re-running it on an already-registered host reports
``unchanged`` and writes nothing, which is what makes it safe to put in a README as the
first thing a developer runs.
"""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

from hiro_ai.base_url import MissingBaseUrlError
from hiro_ai.mcp.config_io import ConfigParseError, parse_json, parse_toml
from hiro_ai.mcp.install import (
    OUTCOME_FAILED,
    OUTCOME_SKIPPED,
    ConfigIo,
    InstallResult,
    install_all,
)
from hiro_ai.mcp.spec import (
    SERVER_NAME,
    MissingApiKeyError,
    resolve_spec,
    secret_warning,
)
from hiro_ai.mcp.targets import FORMAT_TOML, HOST_TARGETS, HostTarget

USAGE = "usage: hiro mcp <configure|status>"

MCP = "mcp"
CONFIGURE = "configure"
STATUS = "status"
SUBCOMMANDS = (CONFIGURE, STATUS)

EXIT_OK = 0
EXIT_FAILED = 1
EXIT_USAGE = 2


class McpIo(ConfigIo, Protocol):
    """The filesystem the installer writes to, plus the console it reports on."""

    def log(self, message: str) -> None: ...

    def environ(self) -> dict[str, str]: ...


def _render(result: InstallResult) -> str:
    location = f" → {result.path}" if result.path else ""
    return f"  {result.display_name}: {result.outcome} ({result.detail}){location}"


def _configure(io: McpIo) -> int:
    try:
        spec = resolve_spec(io.environ())
    except (MissingApiKeyError, MissingBaseUrlError) as error:
        io.log(str(error))
        return EXIT_FAILED

    io.log(f"Registering the Hiro MCP server at {spec.url}")
    results = install_all(spec, io)
    for result in results:
        io.log(_render(result))

    written = [result.path for result in results if result.wrote_secret and result.path]
    if written:
        io.log(secret_warning(written))

    # A host that reads the token from the environment is registered but INERT until the
    # variable is exported. Saying so is the difference between "it works" and "it connects
    # and 401s on every call", which is what the first version of the Codex entry did.
    env_hosts = {
        result.needs_env_var: result.display_name
        for result in results
        if result.changed and result.needs_env_var
    }
    for variable, host in env_hosts.items():
        io.log(
            f"{host} reads your token from ${variable} at launch — export it in the shell "
            f"that starts {host}, or the server is registered but unauthenticated."
        )

    installed = [result for result in results if result.outcome != OUTCOME_SKIPPED]
    if not installed:
        io.log(
            "No supported coding agent was detected. Supported: "
            f"{', '.join(target.display_name for target in HOST_TARGETS)}."
        )
        return EXIT_FAILED

    failures = [result for result in results if result.outcome == OUTCOME_FAILED]
    if failures:
        io.log(f"{len(failures)} host(s) could not be configured; fix the files above and re-run.")
        return EXIT_FAILED

    io.log("Restart your coding agent, then ask it to build a Hiro agent.")
    return EXIT_OK


def _registration_state(target: HostTarget, path: Path, io: McpIo) -> str:
    """Whether OUR server is in this host's config, by parsing it rather than by substring.

    The first version tested ``target.container_key in text`` — the literal string
    ``mcpServers`` / ``mcp_servers`` / ``mcp``. Any host that had registered *some other*
    MCP server therefore reported "configured" with Hiro absent, and this is the command
    someone runs precisely when it is not working. Reporting a healthy state to a person who
    is debugging is worse than reporting nothing.
    """
    try:
        text = io.read(path)
    except OSError as exc:
        return f"detected, config unreadable ({exc.strerror or exc})"
    parse = parse_toml if target.file_format == FORMAT_TOML else parse_json
    try:
        document = parse(text, str(path))
    except ConfigParseError:
        return "detected, config does not parse — fix it, then re-run configure"
    container = document.get(target.container_key)
    if not isinstance(container, dict) or SERVER_NAME not in container:
        return "detected, Hiro not registered"
    entry = container[SERVER_NAME]
    url = entry.get("url") if isinstance(entry, dict) else None
    return f"configured ({url})" if url else "configured"


def _status(io: McpIo) -> int:
    """Report which hosts are detected and whether each already has the server.

    Never prints the key, and never writes: this is the command to run when something is
    not working, so it must be safe to paste the output of into an issue.
    """
    for target in HOST_TARGETS:
        if not target.is_detected():
            io.log(f"  {target.display_name}: not installed")
            continue
        path = target.config_path()
        if not io.exists(path):
            io.log(f"  {target.display_name}: detected, no MCP config yet → {path}")
            continue
        io.log(f"  {target.display_name}: {_registration_state(target, path, io)} → {path}")
    return EXIT_OK


def run_mcp(argv: list[str], io: McpIo) -> int:
    """Dispatch an ``hiro mcp ...`` command line; the return value is the exit code."""
    if not argv or argv[0] != MCP:
        io.log(USAGE)
        return EXIT_USAGE
    subcommand = argv[1] if len(argv) > 1 else ""
    if subcommand not in SUBCOMMANDS:
        io.log(USAGE)
        return EXIT_USAGE
    return _configure(io) if subcommand == CONFIGURE else _status(io)


__all__ = [
    "CONFIGURE",
    "EXIT_FAILED",
    "EXIT_OK",
    "EXIT_USAGE",
    "MCP",
    "STATUS",
    "USAGE",
    "McpIo",
    "run_mcp",
]
