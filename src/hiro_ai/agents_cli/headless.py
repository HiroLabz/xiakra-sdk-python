"""``hiro agents activate`` and ``hiro agents enable-tool``: the steps the console used to own.

An imported agent is a draft and its HTTP tools start off, so a deploy used to stop at the
console (ClickUp 14ze67xdcdc). These finish it from a terminal or CI, in the order the
server requires: a tool is turned on only after a passing test of its exact settings
(publishing refuses an agent whose chosen tools are off), then the agent is published, then
activated so a live key can run it.

A tool's ``identity_secret`` is read from an environment variable named on the command line,
never from an argument or a committed file, and is never printed. The server keeps it
encrypted and returns only a mask, which an update sends back unchanged to mean "keep".
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from typing import Any

from hiro_ai.agents_cli.args import AgentsArgs
from hiro_ai.agents_cli.codes import EXIT_FAILED, EXIT_OK, EXIT_USAGE
from hiro_ai.agents_cli.protocol import AgentsIo
from hiro_ai.client import Client
from hiro_ai.errors import HiroError
from hiro_ai.tools_cli.output import error_lines

ACTIVE = "active"
IDENTITY_SECRET = "identity_secret"
TOOL_ARGS_KEY = "args"
TOOL_SECRET_ENV_KEY = "secret_env"
NO_SUCH_TOOL = "No tool in this workspace has the key or id {tool!r}."
UNSET_SECRET = "{name} is not set, so there is no identity secret to give {tool}."
BAD_ARGS = '--args must be a JSON object of strings, like \'{"id": "42"}\'.'
BAD_TOOLS_FILE = (
    '{path} must be a JSON object of tool keys, each with optional "args" and "secret_env".'
)
TEST_FAILED = "The test of {tool} did not pass, so it stays off: {output}"


def _find_tool(client: Client, tool: str) -> Mapping[str, Any] | None:
    rows: list[Mapping[str, Any]] = client.tools.list()
    return next((row for row in rows if tool in (row.get("key"), row.get("id"))), None)


def parse_tool_args(raw: str | None) -> dict[str, str]:
    """``--args`` as a dict of strings; ``ValueError`` for anything else."""
    if not raw:
        return {}
    value = json.loads(raw)
    if not isinstance(value, dict) or not all(isinstance(v, str) for v in value.values()):
        raise ValueError(BAD_ARGS)
    return value


def enable_tool(
    client: Client, io: AgentsIo, tool: str, arguments: dict[str, str], secret_env: str | None
) -> int:
    """Set the tool's identity secret from ``secret_env``, test it, and turn it on."""
    row = _find_tool(client, tool)
    if row is None:
        io.log(NO_SUCH_TOOL.format(tool=tool))
        return EXIT_FAILED
    tool_id, key = str(row["id"]), str(row.get("key") or tool)
    if secret_env:
        secret = io.environ().get(secret_env, "").strip()
        if not secret:
            io.log(UNSET_SECRET.format(name=secret_env, tool=key))
            return EXIT_FAILED
        config = {**client.tools.get(tool_id)["config"], IDENTITY_SECRET: secret}
        client.tools.update(tool_id, {"config": config})
        io.log(f"Set the identity secret of {key} from {secret_env}.")
    result = client.tools.test_saved(tool_id, arguments)
    if not result.get("ok") or not result.get("test_attestation"):
        io.log(TEST_FAILED.format(tool=key, output=result.get("output", "")))
        return EXIT_FAILED
    client.tools.update(
        tool_id, {"is_active": True, "test_attestation": result["test_attestation"]}
    )
    io.log(f"Tested {key} and turned it on.")
    return EXIT_OK


def created_tool(key: str, created: Sequence[Mapping[str, Any]]) -> str:
    """The id of the tool a deploy made for spec ``key``, else ``key`` itself.

    An import renames a key that clashes with an existing tool to ``key_2`` .. ``key_20``, and
    the agent is granted the renamed tool, so turning on the workspace's older ``key`` would
    leave the agent's own tool off and its publish refused.
    """
    renamed = re.compile(rf"{re.escape(key)}_\d+")
    for matches in (lambda found: found == key, renamed.fullmatch):
        for row in created:
            if matches(str(row.get("key"))):
                return str(row["id"])
    return key


def enable_tools_from_file(
    client: Client, io: AgentsIo, path: str, created: Sequence[Mapping[str, Any]] = ()
) -> int:
    """Run :func:`enable_tool` for each tool a ``--tools`` file lists, stopping at a failure."""
    try:
        listed = json.loads(io.read(path))
    except ValueError:
        listed = None
    if not isinstance(listed, dict) or not all(isinstance(v, dict) for v in listed.values()):
        io.log(BAD_TOOLS_FILE.format(path=path))
        return EXIT_USAGE
    for tool, settings in listed.items():
        try:
            arguments = parse_tool_args(json.dumps(settings.get(TOOL_ARGS_KEY) or {}))
        except ValueError as error:
            io.log(f"{tool}: {error}")
            return EXIT_USAGE
        target = created_tool(tool, created)
        code = enable_tool(client, io, target, arguments, settings.get(TOOL_SECRET_ENV_KEY))
        if code != EXIT_OK:
            return code
    return EXIT_OK


def activate_agent(client: Client, io: AgentsIo, agent_id: str) -> int:
    """Set the agent active so a live key can run its published version."""
    try:
        agent = client.agents.update(agent_id, {"status": ACTIVE})
    except HiroError as error:
        for line in error_lines(error):
            io.log(line)
        return EXIT_FAILED
    io.log(f"Activated {agent.get('name') or agent_id}.")
    return EXIT_OK


def _activate(args: AgentsArgs, io: AgentsIo, client: Client) -> int:
    return activate_agent(client, io, args.target)


def _enable_tool(args: AgentsArgs, io: AgentsIo, client: Client) -> int:
    try:
        arguments = parse_tool_args(args.options.get("--args"))
    except ValueError:
        io.log(BAD_ARGS)
        return EXIT_USAGE
    return enable_tool(client, io, args.target, arguments, args.options.get("--secret-env"))


HANDLERS = {"activate": _activate, "enable-tool": _enable_tool}
