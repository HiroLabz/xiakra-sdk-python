"""The ``hiro`` console script: ``generate``, ``mcp``, ``tools`` and ``agents``.

``generate`` writes the typed client for this workspace; ``--check`` exits non-zero when
the committed client differs from what the workspace would produce now, so CI catches a
stale client before runtime does. ``mcp configure`` registers this workspace's MCP server
with whichever coding agents are installed, so Claude Code, Cursor, Codex, VS Code,
opencode or Windsurf can build Hiro agents directly. ``tools`` builds a custom Python tool
locally and syncs it with Dev space. ``agents`` exports, imports, validates, publishes and
deploys agent spec documents.

Every command keeps their logic in ``<command>/run.py`` behind an injected IO protocol;
this module is only the wiring, and :class:`ProcessIo` is the one place the real
filesystem, network, environment and console are touched.
"""

from __future__ import annotations

import contextlib
import os
import pathlib
import sys
from collections.abc import Iterator
from typing import Any

from hiro_ai.agents_cli.run import AGENTS, run_agents
from hiro_ai.agents_cli.run import USAGE as AGENTS_USAGE
from hiro_ai.generate.manifest import fetch_manifest
from hiro_ai.generate.run import USAGE as GENERATE_USAGE
from hiro_ai.generate.run import run_generate
from hiro_ai.mcp.run import EXIT_USAGE, MCP, run_mcp
from hiro_ai.mcp.run import USAGE as MCP_USAGE
from hiro_ai.tools._local import run_local
from hiro_ai.tools_cli.run import TOOLS, run_tools
from hiro_ai.tools_cli.run import USAGE as TOOLS_USAGE
from hiro_ai.tools_cli.sync import IGNORED_DIRS, SECRET_ENV_PREFIX
from hiro_ai.types import JsonObject, Manifest

ENCODING = "utf-8"

OWNER_ONLY = 0o600
"""Read/write for the owner only: these files carry an API key."""

GENERATE = "generate"
USAGE = f"{GENERATE_USAGE}\n{MCP_USAGE}\n{TOOLS_USAGE}\n{AGENTS_USAGE}"


class ProcessIo:
    """The real filesystem, network, environment and console."""

    def fetch_manifest(self) -> Manifest:
        return fetch_manifest()

    def read(self, path: str | pathlib.Path) -> str:
        return pathlib.Path(path).read_text(encoding=ENCODING)

    def write(self, path: str | pathlib.Path, source: str) -> None:
        """Write, creating the parent directory and keeping the file owner-only.

        ``mcp configure`` is the reason for the ``mkdir``: a developer who has never
        registered an MCP server has no ``~/.cursor`` or ``~/.codex``, so the first write
        would fail on a missing directory rather than on anything the developer did.

        And it is the reason for the ``chmod``: most of these files end up holding an API key,
        and the default ``0644`` left them world-readable on a shared machine. Applied to every
        write rather than only the key-bearing ones, because a config that is owner-only costs
        nothing and a rule with an exception is a rule someone gets wrong later. Best-effort —
        a filesystem that cannot represent the mode (a Windows share) must not fail the
        install, so the failure is swallowed and the file is still written.
        """
        target = pathlib.Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(source, encoding=ENCODING)
        with contextlib.suppress(OSError):
            target.chmod(OWNER_ONLY)

    def exists(self, path: str | pathlib.Path) -> bool:
        return pathlib.Path(path).exists()

    def environ(self) -> dict[str, str]:
        return dict(os.environ)

    def remove(self, path: str | pathlib.Path) -> None:
        pathlib.Path(path).unlink(missing_ok=True)

    def list_files(self, root: str | pathlib.Path) -> list[str]:
        """Every file under ``root`` as a relative ``/`` path, skipping hidden and tool folders."""
        base = pathlib.Path(root)
        found: list[str] = []
        for folder, dirs, names in os.walk(base):
            dirs[:] = sorted(d for d in dirs if not d.startswith(".") and d not in IGNORED_DIRS)
            relative = pathlib.Path(folder).relative_to(base)
            found += [(relative / name).as_posix() for name in sorted(names)]
        return found

    def run_local(
        self, project_dir: str, arguments: JsonObject, secrets: dict[str, str]
    ) -> dict[str, Any]:
        with _secret_environment(secrets):
            return run_local(project_dir, arguments)

    def log(self, message: str) -> None:
        sys.stdout.write(f"{message}\n")


@contextlib.contextmanager
def _secret_environment(secrets: dict[str, str]) -> Iterator[None]:
    """Expose secrets as ``HIRO_TOOL_SECRET_<NAME>`` for one local run, then restore."""
    names = [f"{SECRET_ENV_PREFIX}{name}" for name in secrets]
    saved = {name: os.environ.get(name) for name in names}
    os.environ.update({f"{SECRET_ENV_PREFIX}{k}": v for k, v in secrets.items()})
    try:
        yield
    finally:
        for name, value in saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def main(argv: list[str] | None = None) -> int:
    """Entry point for the ``hiro`` console script."""
    args = list(sys.argv[1:] if argv is None else argv)
    io = ProcessIo()
    if args and args[0] == MCP:
        return run_mcp(args, io)
    if args and args[0] == GENERATE:
        return run_generate(args, io)
    if args and args[0] == TOOLS:
        return run_tools(args, io)
    if args and args[0] == AGENTS:
        return run_agents(args, io)
    io.log(USAGE)
    return EXIT_USAGE


if __name__ == "__main__":
    raise SystemExit(main())
