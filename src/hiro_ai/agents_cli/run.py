"""``hiro agents export | import | validate | sync`` without the process: argv in, exit code out.

Mirrors :mod:`hiro_ai.tools_cli.run`: the filesystem, the environment and the console arrive
as an :class:`AgentsIo`, and the API is reached through the ordinary
:class:`~hiro_ai.client.Client`, so every command is tested with a fake IO and a mocked
transport. The key in ``HIRO_API_KEY`` must be allowed to manage agents for ``import``.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from hiro_ai.agents_cli.args import AGENTS, EXPORT, IMPORT, USAGE, AgentsArgs, parse_args
from hiro_ai.agents_cli.codes import EXIT_FAILED, EXIT_OK, EXIT_USAGE
from hiro_ai.agents_cli.manifest import (
    ManifestError,
    load_manifest,
    manifest_path,
    save_manifest,
)
from hiro_ai.agents_cli.protocol import AgentsIo
from hiro_ai.agents_cli.publish import HANDLERS as PUBLISH_HANDLERS
from hiro_ai.agents_cli.sync import HANDLERS as SYNC_HANDLERS
from hiro_ai.base_url import MISSING_BASE_MESSAGE, configured_base_url
from hiro_ai.client import Client
from hiro_ai.constants import (
    API_BASE_ENV,
    API_KEY_ENV,
    DEFAULT_PRODUCT,
    PRODUCT_ENV,
    TRANSPORT_ERROR_CODE,
)
from hiro_ai.errors import HiroError
from hiro_ai.tools_cli.output import console_url, error_lines

MISSING_KEY = (
    f"Set {API_KEY_ENV} to an API key that may manage agents "
    "(create one under Settings > API keys in the console)."
)
AGENTS_CONSOLE_PATH = "/agents"

__all__ = ["AGENTS", "EXIT_FAILED", "EXIT_OK", "EXIT_USAGE", "USAGE", "AgentsIo", "run_agents"]


def _connect(io: AgentsIo) -> Client | None:
    environ = io.environ()
    key = environ.get(API_KEY_ENV, "").strip()
    if not key:
        io.log(MISSING_KEY)
        return None
    base_url = configured_base_url(environ.get(API_BASE_ENV))
    if base_url is None:
        io.log(MISSING_BASE_MESSAGE)
        return None
    return Client(
        api_key=key,
        base_url=base_url,
        product=environ.get(PRODUCT_ENV) or DEFAULT_PRODUCT,
    )


def _problem_lines(result: Mapping[str, Any]) -> list[str]:
    lines = [f"{item['path']}: {item['message']}" for item in result.get("issues") or []]
    lines += [f"{item['path']}: {item['reason']}" for item in result.get("findings") or []]
    return lines + list(result.get("warnings") or [])


def _export(args: AgentsArgs, io: AgentsIo, client: Client) -> int:
    exported = client.agent(args.target).spec.get(
        format=args.options.get("--format", "yaml"),
        source=args.options.get("--source", "draft"),
    )
    for warning in exported.get("warnings") or []:
        io.log(warning)
    out = args.options.get("--out")
    if out is None:
        io.log(str(exported["document"]).rstrip("\n"))
        return EXIT_OK
    document = str(exported["document"])
    io.write(out, document)
    io.log(f"Wrote {out} ({exported['content_hash']}).")
    tracking = manifest_path(args)
    manifest = load_manifest(io, tracking)
    manifest.record(out, args.target, str(exported["content_hash"]), document)
    save_manifest(io, tracking, manifest)
    io.log(f"Tracking it in {tracking}: hiro agents sync refreshes it after each publish.")
    return EXIT_OK


def _import(args: AgentsArgs, io: AgentsIo, client: Client) -> int:
    result = client.agent_specs.import_spec(
        io.read(args.target), include_sample_documents=not args.no_sample_documents
    )
    agent = result.get("agent")
    base = console_url(io.environ(), client.config.base_url)
    if agent:
        io.log(f"Imported agent {agent['name']} ({agent['id']}).")
        io.log(f"Open it: {base}{AGENTS_CONSOLE_PATH}/{agent['id']}")
    for tool in result.get("tools") or []:
        io.log(f"Created tool {tool['key']} (off until you test it).")
    for item in result.get("checklist") or []:
        io.log(f"- {item['label']}: {item['detail']}".rstrip(": "))
    for warning in result.get("warnings") or []:
        io.log(warning)
    return EXIT_OK


def _validate(args: AgentsArgs, io: AgentsIo, client: Client) -> int:
    result = client.agent_specs.validate(io.read(args.target))
    for line in _problem_lines(result):
        io.log(line)
    if result.get("valid"):
        io.log(f"Valid {result.get('kind')} spec ({result.get('content_hash')}).")
        return EXIT_OK
    return EXIT_FAILED


def run_agents(argv: list[str], io: AgentsIo) -> int:
    """Parse, connect and run one ``hiro agents`` command."""
    try:
        args = parse_args(argv)
    except ValueError as exc:
        io.log(str(exc))
        return EXIT_USAGE
    client = _connect(io)
    if client is None:
        return EXIT_FAILED
    handlers = {EXPORT: _export, IMPORT: _import, **PUBLISH_HANDLERS, **SYNC_HANDLERS}
    try:
        with client:
            return handlers.get(args.command, _validate)(args, io, client)
    except HiroError as error:
        if error.code == TRANSPORT_ERROR_CODE and args.command in PUBLISH_HANDLERS:
            io.log(error.message)
            return EXIT_USAGE
        for line in error_lines(error):
            io.log(line)
        return EXIT_FAILED
    except ManifestError as error:
        io.log(str(error))
        return EXIT_FAILED
    except OSError as error:
        io.log(f"Could not read or write the file: {error}")
        return EXIT_FAILED
