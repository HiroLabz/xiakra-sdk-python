"""``hiro agents publish`` and ``hiro agents deploy``: ship a draft, under its release rules.

Publishing follows what the console does. With no active release rule the draft is published
straight away. With rules, a release check of the current draft is started (or the finished
one reused), polled until it ends, and the publish follows; ``--override-reason`` is sent
along so a failed or missing check can still be published on purpose, and is saved on the
version. Exit codes match the other agents commands: 0 published, 1 refused by the release
rules or readiness, 2 a usage or network error.
"""

from __future__ import annotations

import time
from collections.abc import Mapping
from typing import Any

from hiro_ai.agents_cli.args import AgentsArgs
from hiro_ai.agents_cli.codes import EXIT_FAILED, EXIT_OK, EXIT_USAGE
from hiro_ai.agents_cli.headless import HANDLERS as HEADLESS_HANDLERS
from hiro_ai.agents_cli.headless import activate_agent, enable_tools_from_file
from hiro_ai.agents_cli.manifest import load_manifest, manifest_path, save_manifest
from hiro_ai.agents_cli.protocol import AgentsIo
from hiro_ai.client import Client
from hiro_ai.constants import TRANSPORT_ERROR_CODE
from hiro_ai.errors import HiroError
from hiro_ai.tools_cli.output import console_url, error_lines

AGENTS_CONSOLE_PATH = "/agents"
POLL_SECONDS = 2.0
MAX_WAIT_SECONDS = 900.0
RUNNING_STATUSES = frozenset({"queued", "running"})
COMPLETED = "completed"
RULE_REFUSALS = frozenset({"release_rules_failed", "release_check_required"})
TOOL_SPEC_PUBLISH = "A Tool document can't be published as an agent. Drop --publish."
CHECK_TIMEOUT = "The release check did not finish in time. Run the command again to keep waiting."

_sleep = time.sleep


def _failed_rule_lines(check: Mapping[str, Any]) -> list[str]:
    lines = []
    for result in check.get("results") or []:
        if result.get("on_fail") != "block" or result.get("passed") is True:
            continue
        reason = result.get("cannot_run_reason") or "did not pass"
        lines.append(f"- Blocking rule {result.get('rule_id')} ({result.get('kind')}): {reason}")
    return lines


def _wait_for(
    client: Client, agent_id: str, check: Mapping[str, Any], io: AgentsIo
) -> Mapping[str, Any]:
    waited = 0.0
    current = check
    while current.get("status") in RUNNING_STATUSES and waited < MAX_WAIT_SECONDS:
        io.log(f"Release check {current.get('done', 0)}/{current.get('total', 0)} rules scored...")
        _sleep(POLL_SECONDS)
        waited += POLL_SECONDS
        current = client.agent(agent_id).release_checks.get(str(current["id"]))
    return current


def _release_check(client: Client, agent_id: str, io: AgentsIo) -> Mapping[str, Any] | None:
    """The finished check of this draft, or ``None`` when no rule applies or it never ended."""
    resources = client.agent(agent_id).release_checks
    latest = resources.latest()
    if not latest.get("active_rules"):
        return None
    check = latest.get("check")
    usable = (
        check
        and check.get("is_current")
        and check.get("status")
        in {
            *RUNNING_STATUSES,
            COMPLETED,
        }
    )
    if not usable:
        rerun = bool(check and check.get("is_current"))
        io.log("Starting a release check of the draft.")
        check = resources.start(rerun=rerun)
    return _wait_for(client, agent_id, check, io)


def publish_agent(client: Client, io: AgentsIo, agent_id: str, override_reason: str | None) -> int:
    """Run the release check when rules exist, then publish; returns the exit code."""
    check = _release_check(client, agent_id, io)
    if check is not None:
        if check.get("status") in RUNNING_STATUSES:
            io.log(CHECK_TIMEOUT)
            return EXIT_FAILED
        for line in _failed_rule_lines(check):
            io.log(line)
        if check.get("status") != COMPLETED and not override_reason:
            io.log(f"The release check stopped ({check.get('error') or check.get('status')}).")
            return EXIT_FAILED
        if check.get("passed") is False and not override_reason:
            io.log("Release rules failed. Fix the draft, or pass --override-reason to publish.")
            return EXIT_FAILED
    try:
        version = client.agent(agent_id).publish(override_reason=override_reason)
    except HiroError as error:
        if error.code == TRANSPORT_ERROR_CODE:
            raise
        for line in error_lines(error):
            io.log(line)
        return EXIT_FAILED
    base = console_url(io.environ(), client.config.base_url)
    suffix = " with an override" if version.get("override_reason") else ""
    io.log(f"Published v{version.get('version')}{suffix}.")
    io.log(f"Open it: {base}{AGENTS_CONSOLE_PATH}/{agent_id}")
    return EXIT_OK


def _publish(args: AgentsArgs, io: AgentsIo, client: Client) -> int:
    return publish_agent(client, io, args.target, args.options.get("--override-reason"))


def _deployed_agent(
    args: AgentsArgs, io: AgentsIo, client: Client
) -> tuple[str | None, list[Mapping[str, Any]]]:
    """Save the file as a draft, of ``--agent``, of the agent it is tracked as, or a new one.

    Returns the agent id (``None`` for a Tool document) and the tools this deploy created,
    whose keys the import may have renamed to avoid a clash.

    The file is tracked afterwards, so the next deploy updates the same agent instead of
    importing a second copy, and ``sync`` can bring it back from the published version.
    """
    document = io.read(args.target)
    tracking = manifest_path(args)
    manifest = load_manifest(io, tracking)
    tracked = manifest.get(args.target)
    existing = args.options.get("--agent") or (tracked.agent if tracked else None)
    if existing:
        result = client.agent(existing).spec.save_draft(document)
        io.log(f"Updated the draft of agent {existing} ({result.get('content_hash')}).")
        for warning in result.get("warnings") or []:
            io.log(warning)
        manifest.record(args.target, existing, str(result.get("content_hash") or ""), document)
        save_manifest(io, tracking, manifest)
        return existing, list(result.get("tools") or [])
    result = client.agent_specs.import_spec(
        document, include_sample_documents=not args.no_sample_documents
    )
    for warning in result.get("warnings") or []:
        io.log(warning)
    agent = result.get("agent")
    if not agent:
        for tool in result.get("tools") or []:
            io.log(f"Created tool {tool['key']} (off until you test it).")
        return None, list(result.get("tools") or [])
    io.log(f"Imported agent {agent['name']} ({agent['id']}).")
    manifest.record(args.target, str(agent["id"]), str(result.get("content_hash") or ""), document)
    save_manifest(io, tracking, manifest)
    io.log(f"Tracking {args.target} in {tracking}.")
    return str(agent["id"]), list(result.get("tools") or [])


def _deploy(args: AgentsArgs, io: AgentsIo, client: Client) -> int:
    """Draft, then turn on the listed tools, then publish, then activate: the server's order."""
    agent_id, created = _deployed_agent(args, io, client)
    tools = args.options.get("--tools")
    if tools:
        code = enable_tools_from_file(client, io, tools, created)
        if code != EXIT_OK:
            return code
    if not args.publish:
        return EXIT_OK
    if agent_id is None:
        io.log(TOOL_SPEC_PUBLISH)
        return EXIT_USAGE
    code = publish_agent(client, io, agent_id, args.options.get("--override-reason"))
    if code != EXIT_OK or not args.activate:
        return code
    return activate_agent(client, io, agent_id)


HANDLERS = {"publish": _publish, "deploy": _deploy, **HEADLESS_HANDLERS}
