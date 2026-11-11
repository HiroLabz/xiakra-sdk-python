"""``hiro test run | validate`` without the process: argv in, exit code out.

Every test file is checked by the API's own validator, so the CLI never parses a test
differently from the console. ``run`` then saves each file on the agent (a test with the
same name is updated, otherwise one is created) and runs it:

- ``--driver hiro`` starts an ordinary hosted run and waits for it;
- ``openai`` / ``http`` / ``command`` open an external run and play it: Hiro hands back
  each turn, the driver sends it to the agent, the reply goes back, until Hiro says the
  run is over. Hiro does all the judging.

Exit 0 when every test passed (flaky counts as passing), 1 when one failed or errored,
2 for a bad command line, a missing key or agent, or an invalid test file.
"""

from __future__ import annotations

import posixpath
from collections.abc import Mapping
from typing import Any, NamedTuple, cast

from hiro_ai.agents_cli.codes import EXIT_FAILED, EXIT_OK, EXIT_USAGE
from hiro_ai.base_url import MISSING_BASE_MESSAGE, configured_base_url
from hiro_ai.client import Client
from hiro_ai.constants import API_BASE_ENV, API_KEY_ENV, DEFAULT_PRODUCT, PRODUCT_ENV
from hiro_ai.errors import HiroError
from hiro_ai.test_cli.args import (
    DEFAULT_TIMEOUT_S,
    DRIVER_HIRO,
    RUN,
    TEST,
    USAGE,
    TestArgs,
    parse_args,
)
from hiro_ai.test_cli.drivers import Driver, build_driver
from hiro_ai.test_cli.playground import Loop, serve
from hiro_ai.test_cli.protocol import TestIo
from hiro_ai.test_cli.report import Outcome, console_lines, ctrf_json, junit_xml
from hiro_ai.tools_cli.output import console_url, error_lines
from hiro_ai.types import AgentTestNextTurn, AgentTestReply

AGENT_ENV = "HIRO_AGENT_ID"
SUFFIXES = (".agenttest.yaml", ".agenttest.yml")
POLL_SECONDS = 2.0
FINISHED = {"pass", "flaky", "fail", "error"}
MISSING_KEY = (
    f"Set {API_KEY_ENV} to an API key that may manage agents "
    "(create one under Settings > API keys in the console)."
)
MISSING_AGENT = f"Name the agent to test with --agent ID or {AGENT_ENV}."
NO_FILES = "No test files found. Test files end in .agenttest.yaml or .agenttest.yml."
NO_TAGGED = "No test file has the tag {tag!r}."
TIMED_OUT = "The run did not finish within {seconds:g} seconds."
SERVING = "Answering Playground messages for agent {agent}. Stop with Ctrl-C."
QUALITY_PATH = "/console/agents/{agent}?tab=quality&check=tests"

__all__ = ["EXIT_FAILED", "EXIT_OK", "EXIT_USAGE", "TEST", "USAGE", "run_test_cli"]


def _client(io: TestIo) -> Client | None:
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


def test_files(paths: list[str], io: TestIo) -> list[str]:
    """Every test file named, or found under a named folder, in a stable order."""
    found: list[str] = []
    for path in paths:
        if not io.is_dir(path):
            found.append(path)
            continue
        found += [
            posixpath.join(path, name)
            for name in sorted(io.list_files(path))
            if name.endswith(SUFFIXES)
        ]
    return list(dict.fromkeys(found))


class _Session:
    """One command's API calls for one agent, through the typed ``agent_tests`` group."""

    def __init__(self, client: Client, agent: str) -> None:
        self.client = client
        self.tests = client.agent(agent).agent_tests

    def validate(self, source: str) -> Mapping[str, Any]:
        return self.tests.validate(source)

    def tests_by_name(self) -> dict[str, str]:
        return {str(test["name"]): str(test["id"]) for test in self.tests.list()}

    def save(self, existing: str | None, source: str) -> str:
        if existing is None:
            return str(self.tests.create(source)["id"])
        self.tests.update(existing, source)
        return existing

    def run_detail(self, run_id: str) -> Mapping[str, Any]:
        return self.tests.get_run(run_id)


class _TestFile(NamedTuple):
    path: str
    name: str
    source: str
    tags: list[str]


def _validated(session: _Session, files: list[str], io: TestIo) -> list[_TestFile]:
    """Every valid file with its name and tags; logs every problem of the invalid ones."""
    good: list[_TestFile] = []
    for path in files:
        source = io.read(path)
        result = session.validate(source)
        if result.get("valid"):
            spec = result.get("spec") or {}
            name = str(spec.get("test") or path)
            good.append(_TestFile(path, name, source, list(spec.get("tags") or [])))
            continue
        io.log(f"{path} is not a valid test:")
        for issue in result.get("errors") or []:
            line = f" (line {issue['line']})" if issue.get("line") else ""
            io.log(f"  {issue['path']}{line}: {issue['message']}")
    return good


def _hosted(session: _Session, test_id: str, args: TestArgs, io: TestIo) -> Mapping[str, Any]:
    started = session.tests.run(test_id)
    limit = args.seconds("--timeout", DEFAULT_TIMEOUT_S)
    deadline = io.now() + limit
    detail = session.run_detail(str(started["id"]))
    while detail.get("status") not in FINISHED:
        if io.now() > deadline:
            raise TimeoutError(TIMED_OUT.format(seconds=limit))
        io.sleep(POLL_SECONDS)
        detail = session.run_detail(str(started["id"]))
    return detail


def _external(session: _Session, test_id: str, driver: Driver) -> Mapping[str, Any]:
    started = session.tests.start_external_run(test_id)
    run_id = str(started["run"]["id"])

    def answer(turn: AgentTestNextTurn) -> AgentTestReply:
        return cast(AgentTestReply, driver.answer(turn, run_id))

    return session.tests.play_external_run(started, answer)


def _run_one(
    session: _Session, test_id: str, args: TestArgs, io: TestIo, driver: Driver | None
) -> Mapping[str, Any]:
    if driver is None:
        return _hosted(session, test_id, args, io)
    return _external(session, test_id, driver)


def _playground(args: TestArgs, io: TestIo, session: _Session, agent: str) -> int:
    driver = build_driver(args, io)
    playground = session.client.agent(agent).playground
    limit = args.options.get("--max-turns")
    seconds = args.options.get("--timeout")
    io.log(SERVING.format(agent=agent))

    def answer(turn: Mapping[str, Any]) -> Mapping[str, Any]:
        return driver.answer(turn, str(turn["turn_id"]))

    served = serve(
        playground,
        answer,
        Loop(io.sleep, io.now, io.log),
        max_turns=int(float(limit)) if limit else None,
        seconds=float(seconds) if seconds else None,
    )
    io.log(f"Answered {served} message(s).")
    return EXIT_OK


def _run(args: TestArgs, io: TestIo, session: _Session, agent: str) -> int:
    if args.playground:
        return _playground(args, io, session, agent)
    driver = None if args.driver == DRIVER_HIRO else build_driver(args, io)
    files = test_files(args.paths, io)
    if not files:
        io.log(NO_FILES)
        return EXIT_USAGE
    valid = _validated(session, files, io)
    if len(valid) != len(files):
        return EXIT_USAGE
    if args.command != RUN:
        io.log(f"{len(valid)} test file(s) are valid.")
        return EXIT_OK
    tag = args.options.get("--tag")
    existing = session.tests_by_name()
    started_ms = int(io.now() * 1000)
    outcomes: list[Outcome] = []
    for test in valid:
        if tag is not None and tag not in test.tags:
            continue
        test_id = session.save(existing.get(test.name), test.source)
        io.log(f"Running {test.name} ...")
        try:
            run = _run_one(session, test_id, args, io, driver)
            outcomes.append(Outcome(test.name, test.path, run=run))
        except (HiroError, TimeoutError) as exc:
            problem = " ".join(error_lines(exc)) if isinstance(exc, HiroError) else str(exc)
            outcomes.append(Outcome(test.name, test.path, problem=problem))
    url = console_url(io.environ(), session.client.config.base_url) + QUALITY_PATH.format(
        agent=agent
    )
    if not outcomes:
        io.log(NO_TAGGED.format(tag=tag))
        return EXIT_USAGE
    for line in console_lines(outcomes, url):
        io.log(line)
    if args.options.get("--junit"):
        io.write(args.options["--junit"], junit_xml(outcomes))
    if args.options.get("--ctrf"):
        io.write(args.options["--ctrf"], ctrf_json(outcomes, started_ms, int(io.now() * 1000)))
    return EXIT_OK if all(outcome.passed for outcome in outcomes) else EXIT_FAILED


def run_test_cli(argv: list[str], io: TestIo) -> int:
    """Run one ``hiro test`` command line; returns the exit code."""
    try:
        args = parse_args(argv)
    except ValueError as exc:
        io.log(str(exc))
        return EXIT_USAGE
    agent = args.options.get("--agent") or io.environ().get(AGENT_ENV, "").strip()
    if not agent:
        io.log(MISSING_AGENT)
        return EXIT_USAGE
    client = _client(io)
    if client is None:
        return EXIT_USAGE
    try:
        with client:
            return _run(args, io, _Session(client, agent), agent)
    except ValueError as exc:
        io.log(str(exc))
        return EXIT_USAGE
    except HiroError as exc:
        for line in error_lines(exc):
            io.log(line)
        return EXIT_FAILED
