"""``hiro tools init | pull | run | push`` without the process: argv in, exit code out.

Mirrors :mod:`hiro_ai.mcp.run`: the filesystem, the environment, the console and the local
tool runner arrive as a :class:`ToolsIo`, and the API is reached through the ordinary
:class:`~hiro_ai.client.Client`, so every command is tested with a fake IO and a mocked
transport. Secrets for local runs come from ``HIRO_TOOL_SECRET_<NAME>`` or the project's
``.env``, which is hidden and therefore never pushed.
"""

from __future__ import annotations

import json
import posixpath
import re
from typing import Any, Protocol

from hiro_ai.base_url import MISSING_BASE_MESSAGE, configured_base_url
from hiro_ai.client import Client
from hiro_ai.constants import API_BASE_ENV, API_KEY_ENV, DEFAULT_PRODUCT, PRODUCT_ENV
from hiro_ai.errors import HiroError
from hiro_ai.tools_cli.args import INIT, PULL, PUSH, TOOLS, USAGE, ToolsArgs, parse_args
from hiro_ai.tools_cli.output import console_link, error_lines, issue_lines, run_lines
from hiro_ai.tools_cli.state import (
    STATE_FILE,
    STATE_GITIGNORE,
    STATE_GITIGNORE_TEXT,
    ProjectState,
    StateError,
)
from hiro_ai.tools_cli.sync import (
    DOTENV_FILE,
    apply_push,
    conflict_lines,
    local_secrets,
    parse_dotenv,
    plan_pull,
    plan_push,
    split_paths,
)
from hiro_ai.types import JsonObject

EXIT_OK = 0
EXIT_FAILED = 1
EXIT_USAGE = 2

DEFAULT_TEMPLATE = "blank"
ENTRY_FILE = "main.py"
PROJECT_GITIGNORE = ".gitignore"
PROJECT_GITIGNORE_TEXT = ".env\n__pycache__/\n"
FALLBACK_DIR = "hiro-tool"

MISSING_KEY = (
    f"Set {API_KEY_ENV} to an API key with the devspace:write scope "
    "(create one under Settings > API keys in the console)."
)
NOT_A_PROJECT = "{directory} is not a Dev space folder. Run hiro tools init first."
LOCAL_NOTE = (
    "Running locally: web requests go straight from this machine, still only to the hosts "
    "declared in @tool(hosts=...). Hiro checks the standard-library-only import rule when "
    "you push and on server test runs."
)
PULL_FIRST = "Nothing was pushed. Run hiro tools pull, merge, then push again."


class ToolsIo(Protocol):
    """Everything the commands touch outside themselves, besides the API."""

    def environ(self) -> dict[str, str]: ...

    def log(self, message: str) -> None: ...

    def read(self, path: str) -> str: ...

    def write(self, path: str, source: str) -> None: ...

    def exists(self, path: str) -> bool: ...

    def remove(self, path: str) -> None: ...

    def list_files(self, root: str) -> list[str]: ...

    def run_local(
        self, project_dir: str, arguments: JsonObject, secrets: dict[str, str]
    ) -> dict[str, Any]: ...


def _join(directory: str, path: str) -> str:
    return posixpath.join(directory, path)


def _slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-") or FALLBACK_DIR


def _connect(io: ToolsIo, base_url: str | None) -> Client | None:
    environ = io.environ()
    key = environ.get(API_KEY_ENV, "").strip()
    if not key:
        io.log(MISSING_KEY)
        return None
    base = configured_base_url(environ.get(API_BASE_ENV), base_url)
    if base is None:
        io.log(MISSING_BASE_MESSAGE)
        return None
    return Client(
        api_key=key,
        base_url=base,
        product=environ.get(PRODUCT_ENV) or DEFAULT_PRODUCT,
    )


def _load_state(io: ToolsIo, directory: str) -> ProjectState | None:
    path = _join(directory, STATE_FILE)
    if not io.exists(path):
        io.log(NOT_A_PROJECT.format(directory=directory))
        return None
    return ProjectState.from_json(io.read(path))


def _save_state(io: ToolsIo, directory: str, state: ProjectState) -> None:
    io.write(_join(directory, STATE_FILE), state.to_json())


def _init(args: ToolsArgs, io: ToolsIo) -> int:
    project_id = args.options.get("--project")
    directory = args.directory or (_slug(args.name) if args.name else None)
    if directory is not None and io.exists(_join(directory, STATE_FILE)):
        io.log(f"{directory} is already a Dev space folder ({STATE_FILE}).")
        return EXIT_FAILED
    if project_id is None and directory and io.exists(_join(directory, ENTRY_FILE)):
        io.log(f"{directory} already has a {ENTRY_FILE}. Pick an empty folder with --dir.")
        return EXIT_FAILED
    client = _connect(io, None)
    if client is None:
        return EXIT_FAILED
    with client:
        if project_id is None:
            template = args.options.get("--template", DEFAULT_TEMPLATE)
            project = client.dev_space.create_project(str(args.name), template)
        else:
            project = client.dev_space.project(project_id)
        listing = client.dev_space.files(project["id"], include_content=True)
        base_url = client.config.base_url
    directory = directory or _slug(project["name"])
    if project_id is not None and io.exists(_join(directory, STATE_FILE)):
        io.log(f"{directory} is already a Dev space folder ({STATE_FILE}).")
        return EXIT_FAILED
    state = ProjectState(str(project["id"]), base_url, int(listing["revision"]))
    kept: list[str] = []
    for entry in listing["files"]:
        path, target = entry["path"], _join(directory, entry["path"])
        state.record(path, int(entry["revision"]), str(entry["sha256"]))
        if io.exists(target) and io.read(target) != entry["content"]:
            kept.append(path)
            continue
        io.write(target, entry["content"])
    _save_state(io, directory, state)
    io.write(_join(directory, STATE_GITIGNORE), STATE_GITIGNORE_TEXT)
    if not io.exists(_join(directory, PROJECT_GITIGNORE)):
        io.write(_join(directory, PROJECT_GITIGNORE), PROJECT_GITIGNORE_TEXT)
    verb = "Attached" if project_id else "Created"
    io.log(f"{verb} Dev space project {project['name']} ({project['id']}) in {directory}")
    io.log(f"  {len(listing['files'])} file(s) at revision {state.revision}")
    for path in kept:
        io.log(f"  Kept your local {path}; hiro tools push will upload it.")
    io.log(f"Next: cd {directory} && hiro tools run --args '{{...}}'")
    io.log(f"Console: {console_link(io.environ(), base_url, state.project_id)}")
    return EXIT_OK


def _pull(args: ToolsArgs, io: ToolsIo, directory: str) -> int:
    state = _load_state(io, directory)
    client = _connect(io, state.base_url) if state else None
    if state is None or client is None:
        return EXIT_FAILED
    with client:
        answer = client.dev_space.changes(state.project_id, since=state.revision)
    changes: list[dict[str, Any]] = list(answer["changes"])
    local = {
        str(change["path"]): _read_if_present(io, _join(directory, str(change["path"])))
        for change in changes
    }
    plan = plan_pull(changes, local, state, force=args.force)
    if plan.blocked:
        io.log("These files changed here and on the server since your last sync:")
        io.log("\n".join(f"  {path}" for path in plan.blocked))
        io.log(
            "Nothing was written. Copy your edits somewhere safe, run hiro tools pull "
            "--force to take the server's version, merge, then push."
        )
        return EXIT_FAILED
    for path, content in plan.writes.items():
        io.write(_join(directory, path), content)
    for path in plan.deletes:
        io.remove(_join(directory, path))
    for change in changes:
        state.apply_change(change)
    state.revision = int(answer["revision"])
    _save_state(io, directory, state)
    if not plan.writes and not plan.deletes:
        io.log(f"Already up to date at revision {state.revision}.")
        return EXIT_OK
    written, deleted = len(plan.writes), len(plan.deletes)
    io.log(f"Pulled revision {state.revision}: {written} written, {deleted} deleted.")
    for path in sorted(plan.writes):
        io.log(f"  {path}")
    for path in plan.deletes:
        io.log(f"  {path} (deleted)")
    return EXIT_OK


def _read_if_present(io: ToolsIo, path: str) -> str | None:
    return io.read(path) if io.exists(path) else None


def _push_files(
    client: Client, io: ToolsIo, directory: str, state: ProjectState, force: bool
) -> bool:
    """Send every changed file with its base revision; ``False`` when the server refused."""
    paths, skipped = split_paths(io.list_files(directory))
    if skipped:
        io.log(
            "Stays on this machine (only .py, .md, .txt and .json files with plain names "
            f"are pushed): {', '.join(skipped)}"
        )
    local = {path: io.read(_join(directory, path)) for path in paths}
    plan = plan_push(local, state)
    if plan.empty:
        io.log(f"Nothing to push; the project is at revision {state.revision}.")
        return True
    try:
        answer = client.dev_space.push(state.project_id, plan.files, plan.delete, force)
    except HiroError as error:
        if error.status != 409:
            raise
        io.log("Push refused. These files changed on the server since your last sync:")
        io.log("\n".join(conflict_lines(error.details if isinstance(error.details, dict) else {})))
        io.log(PULL_FIRST)
        return False
    apply_push(state, answer)
    _save_state(io, directory, state)
    io.log(
        f"Pushed {len(plan.files)} file(s) and deleted {len(plan.delete)} "
        f"at revision {answer['revision']}."
    )
    for entry in plan.files:
        io.log(f"  {entry['path']}")
    for entry in plan.delete:
        io.log(f"  {entry['path']} (deleted)")
    return True


def _report_manifest(client: Client, io: ToolsIo, state: ProjectState) -> None:
    detail = client.dev_space.project(state.project_id)
    issues = detail.get("issues") or []
    if issues:
        io.log("Hiro can't use this tool until these are fixed:")
        io.log("\n".join(issue_lines(issues)))
    elif detail.get("tool_name"):
        io.log(f"Tool {detail['tool_name']} is ready to test in the console.")


def _push(args: ToolsArgs, io: ToolsIo, directory: str) -> int:
    state = _load_state(io, directory)
    client = _connect(io, state.base_url) if state else None
    if state is None or client is None:
        return EXIT_FAILED
    with client:
        if not _push_files(client, io, directory, state, args.force):
            return EXIT_FAILED
        _report_manifest(client, io, state)
        base_url = client.config.base_url
    io.log(
        "Set secrets, save a version and turn the tool on in the console: "
        f"{console_link(io.environ(), base_url, state.project_id)}"
    )
    return EXIT_OK


def _arguments(args: ToolsArgs, io: ToolsIo) -> JsonObject:
    if "--args-file" in args.options:
        text = io.read(args.options["--args-file"])
    else:
        text = args.options.get("--args", "{}")
    try:
        value = json.loads(text)
    except ValueError as exc:
        raise ValueError(f"The arguments are not valid JSON: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError('The arguments must be a JSON object, for example {"city": "Manila"}.')
    return value


def _run(args: ToolsArgs, io: ToolsIo, directory: str) -> int:
    try:
        arguments = _arguments(args, io)
    except (OSError, ValueError) as error:
        io.log(str(error))
        return EXIT_USAGE
    if args.remote:
        return _run_remote(io, directory, arguments)
    dotenv_path = _join(directory, DOTENV_FILE)
    dotenv = parse_dotenv(io.read(dotenv_path)) if io.exists(dotenv_path) else {}
    secrets = local_secrets(io.environ(), dotenv)
    io.log(LOCAL_NOTE)
    result = io.run_local(directory, arguments, secrets)
    io.log("\n".join(run_lines(result)))
    return EXIT_OK if result.get("ok") else EXIT_FAILED


def _run_remote(io: ToolsIo, directory: str, arguments: JsonObject) -> int:
    state = _load_state(io, directory)
    client = _connect(io, state.base_url) if state else None
    if state is None or client is None:
        return EXIT_FAILED
    with client:
        if not _push_files(client, io, directory, state, force=False):
            return EXIT_FAILED
        io.log("Running on Hiro in test mode...")
        result = client.dev_space.test(state.project_id, arguments)
    io.log("\n".join(run_lines(result)))
    return EXIT_OK if result.get("ok") else EXIT_FAILED


def run_tools(argv: list[str], io: ToolsIo) -> int:
    """Dispatch an ``hiro tools ...`` command line; the return value is the exit code."""
    try:
        args = parse_args(argv)
    except ValueError as error:
        io.log(str(error))
        return EXIT_USAGE
    directory = args.directory or "."
    try:
        if args.command == INIT:
            return _init(args, io)
        if args.command == PULL:
            return _pull(args, io, directory)
        if args.command == PUSH:
            return _push(args, io, directory)
        return _run(args, io, directory)
    except HiroError as error:
        io.log("\n".join(error_lines(error)))
        return EXIT_FAILED
    except StateError as error:
        io.log(str(error))
        return EXIT_FAILED


__all__ = [
    "EXIT_FAILED",
    "EXIT_OK",
    "EXIT_USAGE",
    "TOOLS",
    "USAGE",
    "ToolsArgs",
    "ToolsIo",
    "parse_args",
    "run_tools",
]
