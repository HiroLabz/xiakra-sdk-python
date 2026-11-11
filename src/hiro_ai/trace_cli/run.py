"""``hiro trace export | import``: runs out of a workspace as JSON, and back in.

``export`` is the run search with the filter you give it, written to a file or the screen.
``import`` reads that JSON and stores the runs; a run already stored is skipped, so the same
file can be imported twice. Exit 0 when it worked, 1 when the API refused or a run failed,
2 for a bad command line or file.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any, Protocol

from hiro_ai.agents_cli.codes import EXIT_FAILED, EXIT_OK, EXIT_USAGE
from hiro_ai.base_url import MISSING_BASE_MESSAGE, configured_base_url
from hiro_ai.client import Client
from hiro_ai.constants import API_BASE_ENV, API_KEY_ENV, DEFAULT_PRODUCT, PRODUCT_ENV
from hiro_ai.errors import HiroError
from hiro_ai.run_filters import FilterError, decode
from hiro_ai.tools_cli.output import error_lines
from hiro_ai.trace_cli.args import EXPORT, TRACE, USAGE, TraceArgs, parse_args

AGENT_ENV = "HIRO_AGENT_ID"
IMPORT_BATCH = 200
MISSING_KEY = (
    f"Set {API_KEY_ENV} to an API key (create one under Settings > API keys in the console)."
)
MISSING_AGENT = f"Name the agent with --agent ID or {AGENT_ENV}."
NOT_AN_EXPORT = '{path} is not a run export: expected a JSON object with a "runs" list.'

__all__ = ["EXIT_FAILED", "EXIT_OK", "EXIT_USAGE", "TRACE", "USAGE", "run_trace"]


class TraceIo(Protocol):
    def environ(self) -> dict[str, str]: ...

    def log(self, message: str) -> None: ...

    def read(self, path: str) -> str: ...

    def write(self, path: str, source: str) -> None: ...


def _client(io: TraceIo) -> Client | None:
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
        api_key=key, base_url=base_url, product=environ.get(PRODUCT_ENV) or DEFAULT_PRODUCT
    )


def _export(args: TraceArgs, io: TraceIo, client: Client) -> int:
    agent = args.options.get("--agent") or io.environ().get(AGENT_ENV, "").strip()
    if not agent:
        io.log(MISSING_AGENT)
        return EXIT_USAGE
    format_ = args.options.get("--format", "json")
    try:
        conditions = decode(args.options.get("--filter", ""))
    except FilterError as exc:
        io.log(str(exc))
        return EXIT_USAGE
    result = client.agent(agent).runs.export(
        conditions,
        run_ids=args.run_ids or None,
        steps="--steps" in args.switches or "--payloads" in args.switches,
        payloads="--payloads" in args.switches,
        format=format_,
    )
    text = result if isinstance(result, str) else json.dumps(result, indent=2)
    target = args.options.get("--out")
    if target:
        io.write(target, text)
        count = "" if isinstance(result, str) else f" {len(result.get('runs', []))} run(s)"
        io.log(f"Wrote{count} to {target}.")
    else:
        io.log(text)
    if isinstance(result, Mapping) and result.get("truncated"):
        io.log("The export hit the server's row limit. Narrow --filter to get the rest.")
    return EXIT_OK


def _document(path: str, io: TraceIo) -> list[dict[str, Any]]:
    try:
        parsed = json.loads(io.read(path))
    except (OSError, ValueError) as exc:
        raise ValueError(f"Could not read {path}: {exc}") from exc
    runs = parsed.get("runs") if isinstance(parsed, dict) else None
    if not isinstance(runs, list) or not all(isinstance(run, dict) for run in runs):
        raise ValueError(NOT_AN_EXPORT.format(path=path))
    return runs


def _import(args: TraceArgs, io: TraceIo, client: Client) -> int:
    target = args.options.get("--agent")
    runs: list[dict[str, Any]] = []
    for path in args.paths:
        runs += _document(path, io)
    if not runs:
        io.log("The file holds no runs.")
        return EXIT_OK
    if target:
        runs = [{**run, "agent_id": target} for run in runs]
    gateway = target or str(runs[0].get("agent_id") or "")
    if not gateway:
        io.log("A run in the file has no agent_id. Pass --agent ID.")
        return EXIT_USAGE
    imported = skipped = 0
    failed: list[Mapping[str, Any]] = []
    for start in range(0, len(runs), IMPORT_BATCH):
        answer = client.agent(gateway).runs.import_({"runs": runs[start : start + IMPORT_BATCH]})
        imported += len(answer["imported"])
        skipped += len(answer["skipped"])
        failed += answer["failed"]
    io.log(f"Imported {imported} run(s), skipped {skipped} already stored, {len(failed)} failed.")
    for item in failed:
        io.log(f"  {item['run_id']}: {item['reason']}")
    return EXIT_FAILED if failed else EXIT_OK


def run_trace(argv: list[str], io: TraceIo) -> int:
    """Run one ``hiro trace`` command line; returns the exit code."""
    try:
        args = parse_args(argv)
    except ValueError as exc:
        io.log(str(exc))
        return EXIT_USAGE
    client = _client(io)
    if client is None:
        return EXIT_USAGE
    try:
        with client:
            return (_export if args.command == EXPORT else _import)(args, io, client)
    except ValueError as exc:
        io.log(str(exc))
        return EXIT_USAGE
    except HiroError as exc:
        for line in error_lines(exc):
            io.log(line)
        return EXIT_FAILED
