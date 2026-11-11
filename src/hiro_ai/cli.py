"""The ``hiro`` console script: ``generate``, ``mcp``, ``tools``, ``agents``, ``test``, ``trace``
and ``healthcheck``.

``generate`` writes the typed client for this workspace; ``--check`` exits non-zero when
the committed client differs from what the workspace would produce now, so CI catches a
stale client before runtime does. ``mcp configure`` registers this workspace's MCP server
with whichever coding agents are installed, so Claude Code, Cursor, Codex, VS Code,
opencode or Windsurf can build Hiro agents directly. ``tools`` builds a custom Python tool
locally and syncs it with Dev space. ``agents`` exports, imports, validates, publishes and
deploys agent spec documents. ``trace`` exports runs as JSON and imports them back;
``healthcheck`` checks the trace key, URL and endpoint and sends a smoke span. ``test`` runs
``.agenttest.yaml`` files against an agent, hosted on Hiro or running anywhere else, and
exits non-zero when one fails.

Every command keeps their logic in ``<command>/run.py`` behind an injected IO protocol;
this module is only the wiring, and :class:`ProcessIo` is the one place the real
filesystem, network, environment and console are touched.
"""

from __future__ import annotations

import contextlib
import os
import pathlib
import subprocess
import sys
import time
from collections.abc import Iterator
from typing import Any

import httpx

from hiro_ai.agents_cli.run import AGENTS, run_agents
from hiro_ai.agents_cli.run import USAGE as AGENTS_USAGE
from hiro_ai.generate.manifest import fetch_manifest
from hiro_ai.generate.run import USAGE as GENERATE_USAGE
from hiro_ai.generate.run import run_generate
from hiro_ai.healthcheck_cli.protocol import SmokeResult
from hiro_ai.healthcheck_cli.run import HEALTHCHECK, run_healthcheck
from hiro_ai.healthcheck_cli.run import USAGE as HEALTHCHECK_USAGE
from hiro_ai.mcp.run import EXIT_USAGE, MCP, run_mcp
from hiro_ai.mcp.run import USAGE as MCP_USAGE
from hiro_ai.test_cli.protocol import CommandResult, HttpReply
from hiro_ai.test_cli.run import TEST, run_test_cli
from hiro_ai.test_cli.run import USAGE as TEST_USAGE
from hiro_ai.tools._local import run_local
from hiro_ai.tools_cli.run import TOOLS, run_tools
from hiro_ai.tools_cli.run import USAGE as TOOLS_USAGE
from hiro_ai.tools_cli.sync import IGNORED_DIRS, SECRET_ENV_PREFIX
from hiro_ai.trace_cli.run import TRACE, run_trace
from hiro_ai.trace_cli.run import USAGE as TRACE_USAGE
from hiro_ai.types import JsonObject, Manifest

ENCODING = "utf-8"

OWNER_ONLY = 0o600
"""Read/write for the owner only: these files carry an API key."""

GENERATE = "generate"
USAGE = (
    f"{GENERATE_USAGE}\n{MCP_USAGE}\n{TOOLS_USAGE}\n{AGENTS_USAGE}\n{TEST_USAGE}\n"
    f"{TRACE_USAGE}\n{HEALTHCHECK_USAGE}"
)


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
        sys.stdout.flush()

    def is_dir(self, path: str) -> bool:
        return pathlib.Path(path).is_dir()

    def post_json(self, url: str, headers: dict[str, str], body: Any, timeout: float) -> HttpReply:
        """POST to an agent under test; any transport failure is an ``OSError``."""
        try:
            response = httpx.post(url, json=body, headers=headers, timeout=timeout)
        except httpx.HTTPError as exc:
            raise OSError(str(exc) or type(exc).__name__) from exc
        try:
            return HttpReply(response.status_code, response.json())
        except ValueError:
            return HttpReply(response.status_code, response.text)

    def run_command(
        self, argv: list[str], stdin: str, env: dict[str, str], timeout: float
    ) -> CommandResult:
        """Run an agent under test once; a missing program or a timeout is an ``OSError``."""
        try:
            done = subprocess.run(
                argv,
                input=stdin,
                capture_output=True,
                text=True,
                timeout=timeout,
                env={**os.environ, **env},
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise OSError(f"timed out after {timeout:g} seconds") from exc
        return CommandResult(done.returncode, done.stdout, done.stderr)

    def cwd(self) -> str:
        return os.getcwd()

    def smoke_span(self, api_key: str, base_url: str) -> SmokeResult:
        from hiro_ai.healthcheck_cli.smoke import send_smoke_span

        return send_smoke_span(api_key, base_url)

    def sleep(self, seconds: float) -> None:
        time.sleep(seconds)

    def now(self) -> float:
        return time.time()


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
    if args and args[0] == TEST:
        return run_test_cli(args, io)
    if args and args[0] == TRACE:
        return run_trace(args, io)
    if args and args[0] == HEALTHCHECK:
        return run_healthcheck(args, io)
    io.log(USAGE)
    return EXIT_USAGE


if __name__ == "__main__":
    raise SystemExit(main())
