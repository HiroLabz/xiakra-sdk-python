"""Agent tests: conversation tests written as ``.agenttest.yaml``, saved on an agent and run.

The same routes ``hiro test run`` drives, as a typed surface. Unlike the other groups this
one is written twice, a sync and an async class over one set of routes, because its
returns are typed: a :class:`~hiro_ai.resources.base.Namespace` hands back whatever its
transport does, and the type system has no way to say "a ``TestList``, or an
awaitable of one" with a single type parameter. The paths and bodies live in
:class:`AgentTestRoutes`, so the two classes differ only in ``await``.

A run is asynchronous on the server: :meth:`AgentTests.run` answers 202 with a ``queued``
run, and :meth:`AgentTests.get_run` is how a caller learns the verdict. An agent that runs
outside Hiro is tested with :meth:`AgentTests.run_external`, where Hiro hands back each
turn, the caller asks its own agent, and Hiro does all the judging.
"""

from __future__ import annotations

from collections.abc import Awaitable as AwaitableOf
from collections.abc import Callable
from typing import Any, cast

from hiro_ai.constants import HTTP_DELETE, HTTP_POST, HTTP_PUT, LIMIT_PARAM
from hiro_ai.http import RequestSpec
from hiro_ai.resources.base import Awaitable, Call, query, segment
from hiro_ai.types import (
    AgentTest,
    AgentTestDraftRequest,
    AgentTestDrafts,
    AgentTestExternalRun,
    AgentTestNextTurn,
    AgentTestOverrule,
    AgentTestPublishCheck,
    AgentTestReply,
    AgentTestReviewer,
    AgentTestRun,
    AgentTestRunAll,
    AgentTestRunDetail,
    AgentTestTool,
    AgentTestTurnAnswer,
    AgentTestValidation,
)

TESTS_PATH = "/agent-tests"
RUNS_PATH = "/agent-test-runs"
SOURCE_FIELD = "source"
TURN_KEYS = ("trial", "attempt", "turn")

type TestList = list[AgentTest]
"""Spelled once out here: inside the classes ``list`` names the method, not the builtin."""

type RunList = list[AgentTestRun]
type ToolList = list[AgentTestTool]

type Answer = Callable[[AgentTestNextTurn], AgentTestReply]
"""Asks the outside agent one turn and returns what it said."""

type AsyncAnswer = Callable[[AgentTestNextTurn], AwaitableOf[AgentTestReply]]


def _addressed(turn: AgentTestNextTurn, reply: AgentTestReply) -> AgentTestTurnAnswer:
    """The reply, stamped with the trial, attempt and turn it answers."""
    answer = cast(AgentTestTurnAnswer, dict(reply))
    for key in TURN_KEYS:
        answer[key] = turn[key]  # type: ignore[literal-required]
    return answer


class AgentTestRoutes:
    """Every agent-test request, described without performing it."""

    def __init__(self, base: str) -> None:
        self._tests = f"{base}{TESTS_PATH}"
        self._runs = f"{base}{RUNS_PATH}"

    def _test(self, test_id: str, suffix: str = "") -> str:
        return f"{self._tests}/{segment(test_id)}{suffix}"

    def _run(self, run_id: str, suffix: str = "") -> str:
        return f"{self._runs}/{segment(run_id)}{suffix}"

    def list(self) -> RequestSpec:
        return RequestSpec(self._tests)

    def create(self, source: str) -> RequestSpec:
        return RequestSpec(self._tests, method=HTTP_POST, json={SOURCE_FIELD: source})

    def validate(self, source: str) -> RequestSpec:
        return RequestSpec(f"{self._tests}:validate", method=HTTP_POST, json={SOURCE_FIELD: source})

    def get(self, test_id: str) -> RequestSpec:
        return RequestSpec(self._test(test_id))

    def update(self, test_id: str, source: str) -> RequestSpec:
        return RequestSpec(self._test(test_id), method=HTTP_PUT, json={SOURCE_FIELD: source})

    def delete(self, test_id: str) -> RequestSpec:
        return RequestSpec(self._test(test_id), method=HTTP_DELETE)

    def run(self, test_id: str, trials: int | None) -> RequestSpec:
        body = None if trials is None else {"trials": trials}
        return RequestSpec(self._test(test_id, "/runs"), method=HTTP_POST, json=body)

    def run_all(self, tag: str | None) -> RequestSpec:
        return RequestSpec(f"{self._tests}:run-all", method=HTTP_POST, json={"tag": tag})

    def runs(self, test_id: str, limit: int | None) -> RequestSpec:
        return RequestSpec(self._test(test_id, f"/runs{query({LIMIT_PARAM: limit})}"))

    def get_run(self, run_id: str) -> RequestSpec:
        return RequestSpec(self._run(run_id))

    def start_external_run(self, test_id: str) -> RequestSpec:
        return RequestSpec(self._test(test_id, "/runs:external"), method=HTTP_POST)

    def answer_turn(self, run_id: str, answer: AgentTestTurnAnswer) -> RequestSpec:
        return RequestSpec(self._run(run_id, "/turns"), method=HTTP_POST, json=answer)

    def draft(self, request: AgentTestDraftRequest) -> RequestSpec:
        return RequestSpec(f"{self._tests}:draft", method=HTTP_POST, json=request)

    def publish_check(self) -> RequestSpec:
        return RequestSpec(f"{self._tests}:publish-check")

    def tools(self) -> RequestSpec:
        return RequestSpec(f"{self._tests}:tools")

    def reviewer(self) -> RequestSpec:
        return RequestSpec(f"{self._tests}:reviewer")

    def overrule(self, run_id: str, overrule: AgentTestOverrule) -> RequestSpec:
        path = self._run(run_id, "/checks:overrule")
        return RequestSpec(path, method=HTTP_POST, json=overrule)


class AgentTests:
    """This agent's conversation tests: save, validate, run, and read the verdicts.

    Saving, deleting, running, drafting and overruling need ``manage_agents``; the reads
    and :meth:`validate` need only access to the agent.
    """

    def __init__(self, base: str, call: Call[Any]) -> None:
        self._routes = AgentTestRoutes(base)
        self._call = call

    def list(self) -> TestList:
        """The agent's tests, each with its newest run."""
        return cast(TestList, self._call(self._routes.list()))

    def create(self, source: str) -> AgentTest:
        """Save a new test from its YAML; an invalid one is a 422 ``agent_test_invalid``."""
        return cast(AgentTest, self._call(self._routes.create(source)))

    def validate(self, source: str) -> AgentTestValidation:
        """Check a source without saving it: every problem, and the spec it would become."""
        return cast(AgentTestValidation, self._call(self._routes.validate(source)))

    def get(self, test_id: str) -> AgentTest:
        return cast(AgentTest, self._call(self._routes.get(test_id)))

    def update(self, test_id: str, source: str) -> AgentTest:
        """Replace a test's source; validated like a new test."""
        return cast(AgentTest, self._call(self._routes.update(test_id, source)))

    def delete(self, test_id: str) -> None:
        """Delete a test and all its runs."""
        self._call(self._routes.delete(test_id))

    def run(self, test_id: str, *, trials: int | None = None) -> AgentTestRun:
        """Start a run on Hiro; it comes back ``queued``, so poll :meth:`get_run`.

        ``trials`` overrides the test's ``repeat`` (``must_pass`` is capped at it). A test
        written for an outside agent is a 409 ``agent_test_needs_cli``: use
        :meth:`run_external`.
        """
        return cast(AgentTestRun, self._call(self._routes.run(test_id, trials)))

    def run_all(self, *, tag: str | None = None) -> AgentTestRunAll:
        """Start one run of every test, or of every test tagged ``tag``."""
        return cast(AgentTestRunAll, self._call(self._routes.run_all(tag)))

    def runs(self, test_id: str, *, limit: int | None = None) -> RunList:
        """A test's runs, newest first; the API returns 10 unless ``limit`` says otherwise."""
        return cast(RunList, self._call(self._routes.runs(test_id, limit)))

    def get_run(self, run_id: str) -> AgentTestRunDetail:
        """One run with every trial's conversation, tool calls, checks and findings."""
        return cast(AgentTestRunDetail, self._call(self._routes.get_run(run_id)))

    def start_external_run(self, test_id: str) -> AgentTestExternalRun:
        """Open a run against an agent outside Hiro; ``next`` is the first turn to play.

        Hiro never calls that agent: send it ``next``, then post its reply with
        :meth:`answer_turn`. :meth:`run_external` does the whole loop.
        """
        return cast(AgentTestExternalRun, self._call(self._routes.start_external_run(test_id)))

    def answer_turn(self, run_id: str, answer: AgentTestTurnAnswer) -> AgentTestExternalRun:
        """Post the outside agent's reply to the turn the run waits on; returns the next.

        A reply to any other turn is a 409 ``agent_test_turn_mismatch``, and one to a run
        that ended is a 409 ``agent_test_run_ended``; neither records anything.
        """
        return cast(AgentTestExternalRun, self._call(self._routes.answer_turn(run_id, answer)))

    def run_external(self, test_id: str, answer: Answer) -> AgentTestRunDetail:
        """Play a whole external run: ``answer`` is asked each turn, until Hiro says done.

        Returns the finished run. ``answer`` should not raise for an agent that failed to
        reply; return ``{"error": "..."}`` so the trial is recorded as an error instead.
        """
        return self.play_external_run(self.start_external_run(test_id), answer)

    def play_external_run(
        self, started: AgentTestExternalRun, answer: Answer
    ) -> AgentTestRunDetail:
        """:meth:`run_external` for a run already opened, when the run id is needed first
        (``hiro test`` stamps it on every request it sends the agent)."""
        run_id = started["run"]["id"]
        response = started
        while (turn := response.get("next")) is not None:
            response = self.answer_turn(run_id, _addressed(turn, answer(turn)))
        return self.get_run(run_id)

    def draft(self, request: AgentTestDraftRequest) -> AgentTestDrafts:
        """Draft tests; every source returned is valid YAML, ready for :meth:`create`.

        ``{"from": "describe", "text": ...}`` drafts from what the agent should do and
        needs a model (422 ``agent_test_needs_model``); ``{"from": "conversation",
        "conversation_id": ...}`` replays a real chat; ``{"from": "suggest"}`` suggests
        tests for the agent as it is set up.
        """
        return cast(AgentTestDrafts, self._call(self._routes.draft(request)))

    def publish_check(self) -> AgentTestPublishCheck:
        """The tests that must pass before publishing, and where each stands for the draft."""
        return cast(AgentTestPublishCheck, self._call(self._routes.publish_check()))

    def tools(self) -> ToolList:
        """The tools a test can name; ``changes_things`` ones are held, not run, in a test."""
        return cast(ToolList, self._call(self._routes.tools()))

    def reviewer(self) -> AgentTestReviewer:
        """How many AI checks of the agent's recent runs people overruled."""
        return cast(AgentTestReviewer, self._call(self._routes.reviewer()))

    def overrule(self, run_id: str, overrule: AgentTestOverrule) -> AgentTestRunDetail:
        """Overrule a failed AI check (``right: True``) or restore it (``right: False``).

        Only ``strength: "ai"`` checks qualify (422 ``agent_test_check_not_ai``), of a
        finished run (409 ``agent_test_run_active``). Returns the run graded again.
        """
        spec = self._routes.overrule(run_id, overrule)
        return cast(AgentTestRunDetail, self._call(spec))


class AsyncAgentTests:
    """The awaitable twin of :class:`AgentTests`; see there for what each method does."""

    def __init__(self, base: str, call: Call[Awaitable]) -> None:
        self._routes = AgentTestRoutes(base)
        self._call = call

    async def list(self) -> TestList:
        return cast(TestList, await self._call(self._routes.list()))

    async def create(self, source: str) -> AgentTest:
        return cast(AgentTest, await self._call(self._routes.create(source)))

    async def validate(self, source: str) -> AgentTestValidation:
        return cast(AgentTestValidation, await self._call(self._routes.validate(source)))

    async def get(self, test_id: str) -> AgentTest:
        return cast(AgentTest, await self._call(self._routes.get(test_id)))

    async def update(self, test_id: str, source: str) -> AgentTest:
        return cast(AgentTest, await self._call(self._routes.update(test_id, source)))

    async def delete(self, test_id: str) -> None:
        await self._call(self._routes.delete(test_id))

    async def run(self, test_id: str, *, trials: int | None = None) -> AgentTestRun:
        return cast(AgentTestRun, await self._call(self._routes.run(test_id, trials)))

    async def run_all(self, *, tag: str | None = None) -> AgentTestRunAll:
        return cast(AgentTestRunAll, await self._call(self._routes.run_all(tag)))

    async def runs(self, test_id: str, *, limit: int | None = None) -> RunList:
        return cast(RunList, await self._call(self._routes.runs(test_id, limit)))

    async def get_run(self, run_id: str) -> AgentTestRunDetail:
        return cast(AgentTestRunDetail, await self._call(self._routes.get_run(run_id)))

    async def start_external_run(self, test_id: str) -> AgentTestExternalRun:
        spec = self._routes.start_external_run(test_id)
        return cast(AgentTestExternalRun, await self._call(spec))

    async def answer_turn(self, run_id: str, answer: AgentTestTurnAnswer) -> AgentTestExternalRun:
        spec = self._routes.answer_turn(run_id, answer)
        return cast(AgentTestExternalRun, await self._call(spec))

    async def run_external(self, test_id: str, answer: AsyncAnswer) -> AgentTestRunDetail:
        """Like :meth:`AgentTests.run_external`, with an ``async`` ``answer``."""
        return await self.play_external_run(await self.start_external_run(test_id), answer)

    async def play_external_run(
        self, started: AgentTestExternalRun, answer: AsyncAnswer
    ) -> AgentTestRunDetail:
        run_id = started["run"]["id"]
        response = started
        while (turn := response.get("next")) is not None:
            response = await self.answer_turn(run_id, _addressed(turn, await answer(turn)))
        return await self.get_run(run_id)

    async def draft(self, request: AgentTestDraftRequest) -> AgentTestDrafts:
        return cast(AgentTestDrafts, await self._call(self._routes.draft(request)))

    async def publish_check(self) -> AgentTestPublishCheck:
        return cast(AgentTestPublishCheck, await self._call(self._routes.publish_check()))

    async def tools(self) -> ToolList:
        return cast(ToolList, await self._call(self._routes.tools()))

    async def reviewer(self) -> AgentTestReviewer:
        return cast(AgentTestReviewer, await self._call(self._routes.reviewer()))

    async def overrule(self, run_id: str, overrule: AgentTestOverrule) -> AgentTestRunDetail:
        spec = self._routes.overrule(run_id, overrule)
        return cast(AgentTestRunDetail, await self._call(spec))
