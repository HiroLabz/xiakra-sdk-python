"""One agent's capability surface, bound to its id.

Every request carries ``id``. ``slug`` and ``name`` are kept for error messages and
generated doc comments only — resolving by slug would silently reach a different agent
when the same code runs against another workspace. What a run request *contains* lives in
:mod:`hiro_ai.run`; this module is the four handles that issue them.
"""

from __future__ import annotations

from typing import Any, Unpack, cast

from hiro_ai.agent_resources import AgentResources, agent_base_path
from hiro_ai.agent_stream import AgentStream, AsyncAgentStream
from hiro_ai.chat import AsyncChatControls, ChatControls
from hiro_ai.constants import (
    ENABLED_MODULES_FIELD,
    ENABLED_TOOLS_FIELD,
    HTTP_DELETE,
    HTTP_PATCH,
    INVOKE_PATH,
    RESUME_PATH,
    STREAM_PATH,
)
from hiro_ai.http import ClientConfig, RequestSpec, agent_config, arequest, request
from hiro_ai.output_schema import parse_output
from hiro_ai.resources.agent_tests import AgentTests, AsyncAgentTests
from hiro_ai.resources.base import Awaitable as _Awaitable
from hiro_ai.resources.base import query
from hiro_ai.run import (
    AgentIdentity,
    IsolatedRunOptions,
    ResumeTarget,
    RunOptions,
    idempotency_headers,
    resume_body,
    run_body,
    run_schema,
    run_spec,
    wand_spec,
)
from hiro_ai.types import AgentCapabilities, JsonObject, RunResult, RuntimeManifest

__all__ = [
    "Agent",
    "AgentIdentity",
    "AsyncAgent",
    "AsyncIsolatedAgent",
    "IsolatedAgent",
    "IsolatedRunOptions",
    "ResumeTarget",
    "RunOptions",
]


def _capability_changes(modules: list[str] | None, tools: list[str] | None) -> JsonObject:
    """The PATCH body for a capability change, omitting whichever list was not given.

    Sending ``enabled_tools: []`` where the caller meant "leave tools alone" would widen
    the agent to every tool, so an omitted argument must never reach the wire.
    """
    changes: JsonObject = {}
    if modules is not None:
        changes[ENABLED_MODULES_FIELD] = modules
    if tools is not None:
        changes[ENABLED_TOOLS_FIELD] = tools
    return changes


OUTPUT_FIELD = "output"
SCHEMAS_FIELD = "output_schemas"
DEFAULT_SCHEMA_FIELD = "default_output_schema"
USAGE_PATH = "/usage"
WAND_CONTENT_FIELD = "content"


class _Handle:
    """Identity shared by both agent handles.

    The config is narrowed to this agent rather than used as given, so every request a
    handle makes says which agent it came from — including ``fill`` and ``extract``,
    whose bodies have nowhere to put a selector and which therefore used to run and bill
    the API key's default agent whatever handle issued them. A workspace-level call goes
    through the client's own config and stays agentless.
    """

    def __init__(self, identity: AgentIdentity, config: ClientConfig) -> None:
        self.identity = identity
        self.id = identity.id
        self.slug = identity.slug
        self.name = identity.name
        self._config = agent_config(config, identity.id)
        self._base = agent_base_path(identity.id)

    def _output(self, result: RunResult, options: RunOptions) -> Any:
        """The run's ``output``, as a model instance when ``schema=`` was a model class."""
        return parse_output(result.get(OUTPUT_FIELD), run_schema(self.identity, options))


class IsolatedAgent[OutputT](_Handle, AgentResources[Any], ChatControls):
    """One isolated agent's surface: every run must name the end user it acts for.

    :class:`Agent` DERIVES from this and widens the requirement rather than the other
    way round. An override may accept more calls than the method it replaces, never
    fewer, so making ``user`` required in a subclass would not type-check while
    relaxing it in one does — which puts the isolated handle at the base of the
    hierarchy even though it is the narrower of the two.
    """

    def __init__(self, identity: AgentIdentity, config: ClientConfig) -> None:
        _Handle.__init__(self, identity, config)
        AgentResources.__init__(self, identity.id, self._call)
        self.agent_tests: AgentTests = AgentTests(self._base, self._call)
        """Conversation tests (``.agenttest.yaml``): save, validate, run, read the verdicts."""

    def _call(self, spec: RequestSpec) -> Any:
        return request(spec, self._config)

    def _turn(self, message: str, options: RunOptions) -> RunResult:
        body = run_body(self.identity, self._config, message, options)
        return cast(RunResult, self._call(run_spec(INVOKE_PATH, body, options)))

    def _resume(
        self, target: ResumeTarget, answer: JsonObject | str, options: RunOptions
    ) -> RunResult:
        body = resume_body(self.identity, self._config, target, answer, options)
        return cast(RunResult, self._call(run_spec(RESUME_PATH, body, options)))

    def _stream(self, message: str, options: RunOptions) -> AgentStream:
        body = run_body(self.identity, self._config, message, options)
        return AgentStream(STREAM_PATH, body, self._config, idempotency_headers(options))

    def ask(self, message: str, **options: Unpack[IsolatedRunOptions]) -> OutputT | None:
        """Run a turn and return only the structured output, parsed per ``schema=``.

        ``None`` when the run paused for human input or was blocked — both ordinary
        outcomes, and guaranteed for an approval-gated agent. The annotation says so,
        so a type checker objects to reading a field off a paused run; :meth:`run`
        returns the whole envelope when the status itself is what matters.
        """
        result = self._turn(message, cast(RunOptions, options))
        return cast(OutputT | None, self._output(result, cast(RunOptions, options)))

    def run(self, message: str, **options: Unpack[IsolatedRunOptions]) -> RunResult:
        """Run a turn and return the whole envelope — status, ids, interrupt, citations."""
        return self._turn(message, cast(RunOptions, options))

    def stream(self, message: str, **options: Unpack[IsolatedRunOptions]) -> AgentStream:
        """Run a turn and yield its frames as they arrive."""
        return self._stream(message, cast(RunOptions, options))

    def resume(
        self, target: ResumeTarget, answer: JsonObject | str, **options: Unpack[IsolatedRunOptions]
    ) -> RunResult:
        """Answer a human-in-the-loop pause a *tool* opened with a question.

        A pause on an approval gate is a different thing and this route refuses it
        with a 422: the graph waits on a decision only the approval link can make, so
        read ``interrupt["token"]`` off the paused result and call
        ``client.approvals.approve(token)`` instead.
        """
        return self._resume(target, answer, cast(RunOptions, options))

    def fill(self, field: str, prompt: str, context: JsonObject | None = None) -> str:
        """Draft one console field's value with a single model call."""
        result = self._call(wand_spec(field, prompt, context))
        return str(result.get(WAND_CONTENT_FIELD, ""))

    def config(self) -> Any:
        return self._call(RequestSpec(self._base))

    def configure(self, changes: JsonObject) -> Any:
        return self._call(RequestSpec(self._base, method=HTTP_PATCH, json=changes))

    def delete(self) -> Any:
        return self._call(RequestSpec(self._base, method=HTTP_DELETE))

    def usage(self, *, since: str | None = None) -> Any:
        return self._call(RequestSpec(f"{self._base}{USAGE_PATH}{query({'since': since})}"))

    def readiness(self) -> Any:
        """Explain every blocker and warning before this agent is published."""
        return self._call(RequestSpec(f"{self._base}/readiness"))

    def runtime_manifest(self, *, source: str = "published") -> RuntimeManifest:
        """Resolve the exact capabilities bound by a draft or published release.

        The only surface that reports both namespaces side by side: ``modules`` against
        ``requested_tools``/``resolved_tools``, plus the ``missing_tools`` that make
        ``publishable`` false.
        """
        return cast(
            RuntimeManifest,
            self._call(RequestSpec(f"{self._base}/runtime-manifest{query({'source': source})}")),
        )

    def capabilities(self) -> AgentCapabilities:
        """The MODULE keys and the TOOL keys this agent is pinned to, read as a pair.

        Like :meth:`output_schema` there is no route of its own — both lists live on the
        agent record — so reading is a :meth:`config` and writing is
        :meth:`set_capabilities`. Wrapping it here keeps callers off two field names
        that are trivially transposable and catastrophic when they are: the lists were
        one column until they were split, and the overlap silently stripped every
        built-in tool from any agent pinned to a module.

        The assignable values come from ``client.catalog.modules()`` and
        ``client.catalog.tools()``; an unknown key is refused with a 422.
        """
        agent = self.config()
        return AgentCapabilities(
            modules=list(agent.get(ENABLED_MODULES_FIELD) or []),
            tools=list(agent.get(ENABLED_TOOLS_FIELD) or []),
        )

    def set_capabilities(
        self, *, modules: list[str] | None = None, tools: list[str] | None = None
    ) -> Any:
        """Pin this agent's modules, its tools, or both; omitted lists are left alone.

        Keyword-only, and never one positional list: the two vocabularies are not
        interchangeable, and a positional signature is exactly how a MODULE key ends up
        in ``enabled_tools``. An empty ``tools`` list means "every tool"; to grant none,
        pass ``[NO_TOOLS_KEY]`` as the sole entry.
        """
        return self.configure(_capability_changes(modules, tools))

    def output_schema(self) -> Any:
        """This agent's structured output contracts.

        There is no ``/output-schema`` route: schemas live on the agent record as
        ``output_schemas`` + ``default_output_schema``, so reading one is a
        :meth:`config` and writing one is a :meth:`configure`. Wrapping that here keeps
        callers off the two field names, which are easy to get subtly wrong.
        """
        agent = self.config()
        return {"schemas": agent.get(SCHEMAS_FIELD), "default": agent.get(DEFAULT_SCHEMA_FIELD)}

    def set_output_schema(self, schemas: list[JsonObject], default: str | None = None) -> Any:
        changes: JsonObject = {SCHEMAS_FIELD: schemas}
        if default is not None:
            changes[DEFAULT_SCHEMA_FIELD] = default
        return self.configure(changes)


class Agent[OutputT](IsolatedAgent[OutputT]):
    """The full capability surface for one agent, with the end user optional."""

    def ask(self, message: str, **options: Unpack[RunOptions]) -> OutputT | None:
        """Run a turn and return only the structured output; ``None`` on a paused run."""
        return cast(OutputT | None, self._output(self._turn(message, options), options))

    def run(self, message: str, **options: Unpack[RunOptions]) -> RunResult:
        """Run a turn and return the whole envelope — status, ids, interrupt, citations."""
        return self._turn(message, options)

    def stream(self, message: str, **options: Unpack[RunOptions]) -> AgentStream:
        """Run a turn and yield its frames as they arrive."""
        return self._stream(message, options)

    def resume(
        self, target: ResumeTarget, answer: JsonObject | str, **options: Unpack[RunOptions]
    ) -> RunResult:
        """Answer a tool's question; an approval gate uses ``approvals.approve``.

        The token that route takes is ``interrupt["token"]`` on the paused result.
        """
        return self._resume(target, answer, options)


class AsyncIsolatedAgent[OutputT](_Handle, AgentResources[_Awaitable], AsyncChatControls):
    """The same surface as :class:`IsolatedAgent`, awaitable.

    The resource namespaces are parameterised with the coroutine they hand back, not
    with :data:`~typing.Any`: typed as ``Any``, a forgotten ``await`` on
    ``agent.memory.add(...)`` type-checks, drops the write, and only whispers a
    ``RuntimeWarning`` at exit while the sync twin performs it.
    """

    def __init__(self, identity: AgentIdentity, config: ClientConfig) -> None:
        _Handle.__init__(self, identity, config)
        AgentResources.__init__(self, identity.id, self._call)
        self.agent_tests: AsyncAgentTests = AsyncAgentTests(self._base, self._call)

    def _call(self, spec: RequestSpec) -> _Awaitable:
        return arequest(spec, self._config)

    async def _turn(self, message: str, options: RunOptions) -> RunResult:
        body = run_body(self.identity, self._config, message, options)
        return cast(RunResult, await self._call(run_spec(INVOKE_PATH, body, options)))

    async def _resume(
        self, target: ResumeTarget, answer: JsonObject | str, options: RunOptions
    ) -> RunResult:
        body = resume_body(self.identity, self._config, target, answer, options)
        return cast(RunResult, await self._call(run_spec(RESUME_PATH, body, options)))

    def _stream(self, message: str, options: RunOptions) -> AsyncAgentStream:
        body = run_body(self.identity, self._config, message, options)
        return AsyncAgentStream(STREAM_PATH, body, self._config, idempotency_headers(options))

    async def ask(self, message: str, **options: Unpack[IsolatedRunOptions]) -> OutputT | None:
        """Run a turn and return only the structured output; ``None`` on a paused run."""
        result = await self._turn(message, cast(RunOptions, options))
        return cast(OutputT | None, self._output(result, cast(RunOptions, options)))

    async def run(self, message: str, **options: Unpack[IsolatedRunOptions]) -> RunResult:
        """Run a turn and return the whole envelope — status, ids, interrupt, citations."""
        return await self._turn(message, cast(RunOptions, options))

    def stream(self, message: str, **options: Unpack[IsolatedRunOptions]) -> AsyncAgentStream:
        """Run a turn and yield its frames as they arrive."""
        return self._stream(message, cast(RunOptions, options))

    async def resume(
        self, target: ResumeTarget, answer: JsonObject | str, **options: Unpack[IsolatedRunOptions]
    ) -> RunResult:
        """Answer a tool's question; an approval gate uses ``approvals.approve``.

        The token that route takes is ``interrupt["token"]`` on the paused result.
        """
        return await self._resume(target, answer, cast(RunOptions, options))

    async def fill(self, field: str, prompt: str, context: JsonObject | None = None) -> str:
        """Draft one console field's value with a single model call."""
        result = await self._call(wand_spec(field, prompt, context))
        return str(result.get(WAND_CONTENT_FIELD, ""))

    async def config(self) -> Any:
        return await self._call(RequestSpec(self._base))

    async def configure(self, changes: JsonObject) -> Any:
        return await self._call(RequestSpec(self._base, method=HTTP_PATCH, json=changes))

    async def delete(self) -> Any:
        return await self._call(RequestSpec(self._base, method=HTTP_DELETE))

    async def usage(self, *, since: str | None = None) -> Any:
        return await self._call(RequestSpec(f"{self._base}{USAGE_PATH}{query({'since': since})}"))

    async def readiness(self) -> Any:
        """Explain every blocker and warning before this agent is published."""
        return await self._call(RequestSpec(f"{self._base}/readiness"))

    async def runtime_manifest(self, *, source: str = "published") -> RuntimeManifest:
        """The awaitable twin of :meth:`IsolatedAgent.runtime_manifest`."""
        return cast(
            RuntimeManifest,
            await self._call(
                RequestSpec(f"{self._base}/runtime-manifest{query({'source': source})}")
            ),
        )

    async def capabilities(self) -> AgentCapabilities:
        """The awaitable twin of :meth:`IsolatedAgent.capabilities`."""
        agent = await self.config()
        return AgentCapabilities(
            modules=list(agent.get(ENABLED_MODULES_FIELD) or []),
            tools=list(agent.get(ENABLED_TOOLS_FIELD) or []),
        )

    async def set_capabilities(
        self, *, modules: list[str] | None = None, tools: list[str] | None = None
    ) -> Any:
        """The awaitable twin of :meth:`IsolatedAgent.set_capabilities`."""
        return await self.configure(_capability_changes(modules, tools))

    async def output_schema(self) -> Any:
        """The awaitable twin of :meth:`IsolatedAgent.output_schema`."""
        agent = await self.config()
        return {"schemas": agent.get(SCHEMAS_FIELD), "default": agent.get(DEFAULT_SCHEMA_FIELD)}

    async def set_output_schema(self, schemas: list[JsonObject], default: str | None = None) -> Any:
        changes: JsonObject = {SCHEMAS_FIELD: schemas}
        if default is not None:
            changes[DEFAULT_SCHEMA_FIELD] = default
        return await self.configure(changes)


class AsyncAgent[OutputT](AsyncIsolatedAgent[OutputT]):
    """The same surface as :class:`Agent`, awaitable."""

    async def ask(self, message: str, **options: Unpack[RunOptions]) -> OutputT | None:
        """Run a turn and return only the structured output; ``None`` on a paused run."""
        result = await self._turn(message, options)
        return cast(OutputT | None, self._output(result, options))

    async def run(self, message: str, **options: Unpack[RunOptions]) -> RunResult:
        """Run a turn and return the whole envelope — status, ids, interrupt, citations."""
        return await self._turn(message, options)

    def stream(self, message: str, **options: Unpack[RunOptions]) -> AsyncAgentStream:
        """Run a turn and yield its frames as they arrive."""
        return self._stream(message, options)

    async def resume(
        self, target: ResumeTarget, answer: JsonObject | str, **options: Unpack[RunOptions]
    ) -> RunResult:
        """Answer a tool's question; an approval gate uses ``approvals.approve``.

        The token that route takes is ``interrupt["token"]`` on the paused result.
        """
        return await self._resume(target, answer, options)
