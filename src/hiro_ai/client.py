"""The workspace root.

The generated module re-exports this with one typed handle per agent; this module
provides the runtime accessor for agents that did not exist when the client was
generated, and the single place an API key is resolved.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import replace
from typing import Any, TypedDict, Unpack
from uuid import UUID

from hiro_ai.agent import Agent, AgentIdentity, AsyncAgent, AsyncIsolatedAgent, IsolatedAgent
from hiro_ai.base_url import require_base_url
from hiro_ai.constants import (
    AGENTS_PATH,
    ALERTS_PATH,
    API_BASE_ENV,
    API_KEY_ENV,
    APPROVALS_PATH,
    CONVERSATIONS_PATH,
    DEFAULT_PRODUCT,
    DOCUMENTS_PATH,
    FEEDBACK_PATH,
    INSTANCES_PATH,
    MANIFEST_PATH,
    MAX_RETRIES,
    PRODUCT_ENV,
    REQUEST_TIMEOUT_S,
    RETRY_BASE_DELAY_S,
    SKILLS_PATH,
    TENANT_PATH,
    TOOLS_PATH,
)
from hiro_ai.errors import AgentIdError
from hiro_ai.http import ClientConfig, RequestSpec, arequest, request
from hiro_ai.raw import Raw
from hiro_ai.resources.agent_spec import AGENT_SPECS_PATH, AgentSpecs
from hiro_ai.resources.base import Awaitable, Call
from hiro_ai.resources.connectors import CONNECTORS_PATH, Connectors
from hiro_ai.resources.dev_space import DEV_SPACE_PATH, DevSpace
from hiro_ai.resources.governance import Incidents, Operations, Policy, Receipts
from hiro_ai.resources.guardrails import Guardrails
from hiro_ai.resources.shared_context import SharedWorkspace
from hiro_ai.resources.templates import TEMPLATES_PATH, Templates
from hiro_ai.resources.workspace import (
    Agents,
    Alerts,
    Approvals,
    Catalog,
    CodeExec,
    Documents,
    Instances,
    Skills,
    Tools,
    WorkspaceConversations,
    WorkspaceFeedback,
    WorkspaceMemory,
)
from hiro_ai.retry import Jitter, full_jitter
from hiro_ai.transport import AnyHttpClient, ConnectionPool

MISSING_KEY_MESSAGE = (
    f"No API key. Set {API_KEY_ENV} in your environment, or pass api_key= to Client()."
)

AGENT_ID_MESSAGE = (
    "{value!r} is not an agent id. An agent is addressed by its id — a UUID like "
    "3f1a6c22-0f4e-4b5a-9c3d-2e6f8a1b4c5d — not by its slug or name. Look the id up by "
    "slug in client.manifest(), or run `hiro generate` and use the generated handle, "
    "which already has the id."
)

NO_BASE = ""
"""For a namespace whose routes are unrelated siblings, each addressed absolutely."""


class ClientOptions(TypedDict, total=False):
    """Anything a caller may override when building a config.

    ``http_client`` is the caller's own configured ``httpx`` client — proxies, mTLS, a
    custom or recorded transport. The SDK uses it as given and never closes it, because
    a client the caller built is a client the caller retires.
    """

    api_key: str
    base_url: str
    product: str
    timeout_s: float
    retry_delay_s: float
    max_retries: int
    headers: Mapping[str, str]
    jitter: Jitter
    http_client: AnyHttpClient


def resolve_config(**overrides: Unpack[ClientOptions]) -> ClientConfig:
    """Build a config from arguments, falling back to the environment."""
    api_key = overrides.get("api_key") or os.environ.get(API_KEY_ENV)
    if not api_key:
        raise RuntimeError(MISSING_KEY_MESSAGE)
    return ClientConfig(
        api_key=api_key,
        base_url=require_base_url(overrides.get("base_url"), os.environ.get(API_BASE_ENV)),
        product=overrides.get("product") or os.environ.get(PRODUCT_ENV) or DEFAULT_PRODUCT,
        timeout_s=overrides.get("timeout_s", REQUEST_TIMEOUT_S),
        retry_delay_s=overrides.get("retry_delay_s", RETRY_BASE_DELAY_S),
        max_retries=overrides.get("max_retries", MAX_RETRIES),
        headers=overrides.get("headers", {}),
        jitter=overrides.get("jitter", full_jitter),
        pool=ConnectionPool(overrides.get("http_client")),
    )


def _assert_agent_id(value: str) -> None:
    """Refuse anything that is not an agent id before it can be sent as one.

    The check exists because the argument is a bare string: a slug looks exactly like an
    id to the type checker, so nothing but its shape distinguishes the two. The API
    refuses a slug as well, but only after a round trip and only by naming a header the
    caller never wrote — so an identity that could not possibly resolve is never built.
    """
    try:
        UUID(value)
    except (AttributeError, TypeError, ValueError):
        raise AgentIdError(AGENT_ID_MESSAGE.format(value=value)) from None


def _identity(id_or_identity: str | AgentIdentity, *, isolated: bool = False) -> AgentIdentity:
    """An id alone still needs an identity; the id doubles as slug and name.

    Takes an id, never a slug: a slug is only meaningful inside one workspace, and
    resolving one here would reintroduce the ambiguity ``hiro generate`` removes. A
    generated :class:`AgentIdentity` is passed through unchecked — the generator wrote
    its id from the manifest, and re-validating it would only refuse an id the API
    minted in a form this SDK had not anticipated.

    ``isolated`` only ever turns the guard on, and does so on a copy: a generated
    identity handed to :meth:`Client.isolated_agent` must come back isolated, while the
    same identity handed to :meth:`Client.agent` keeps whatever the generator set —
    widening an isolated agent back to shared is the one direction that pools data.
    """
    if isinstance(id_or_identity, AgentIdentity):
        return replace(id_or_identity, isolated=True) if isolated else id_or_identity
    _assert_agent_id(id_or_identity)
    return AgentIdentity(
        id=id_or_identity, slug=id_or_identity, name=id_or_identity, isolated=isolated
    )


class _Workspace[R]:
    """The collections that hang off a client rather than off one agent.

    Assembled once for both clients so the sync and async surfaces cannot drift; the
    type parameter is what makes the async twin's methods awaitable.
    """

    def __init__(self, call: Call[R]) -> None:
        self._call_workspace = call
        self.agents: Agents[R] = Agents(AGENTS_PATH, call)
        self.skills: Skills[R] = Skills(SKILLS_PATH, call)
        self.tools: Tools[R] = Tools(TOOLS_PATH, call)
        self.agent_specs: AgentSpecs[R] = AgentSpecs(AGENT_SPECS_PATH, call)
        """The agent spec format: validate, import as a new draft agent, JSON Schema."""

        self.connectors: Connectors[R] = Connectors(CONNECTORS_PATH, call)
        """Team and workspace credentials and connections, shared by many agents."""

        self.templates: Templates[R] = Templates(TEMPLATES_PATH, call)
        """Workspace templates: list, save, install, delete."""

        self.catalog: Catalog[R] = Catalog(TENANT_PATH, call)
        """The MODULE and TOOL vocabularies an agent's capability fields are drawn from."""

        self.code_exec: CodeExec[R] = CodeExec("/v1/code-exec", call)
        self.alerts: Alerts[R] = Alerts(ALERTS_PATH, call)
        self.approvals: Approvals[R] = Approvals(APPROVALS_PATH, call)
        self.receipts: Receipts[R] = Receipts("/v1/receipts", call)
        """Action receipts: what agents did, across the workspace."""

        self.incidents: Incidents[R] = Incidents("/v1/incidents", call)
        """Incident records, notes, and the workspace pause and spend freeze."""

        self.operations: Operations[R] = Operations("/v1/operations", call)
        """Operations view, stop running jobs, and workspace tool switches."""

        self.policy: Policy[R] = Policy("/v1/policy", call)
        """Policy rules that allow, hold or deny tool calls."""

        self.guardrails: Guardrails[R] = Guardrails("/v1/guardrails", call)
        """Run text through the workspace's guardrail policies (``guardrails.check``)."""

        self.instances: Instances[R] = Instances(INSTANCES_PATH, call)
        self.documents: Documents[R] = Documents(DOCUMENTS_PATH, call)
        self.conversations: WorkspaceConversations[R] = WorkspaceConversations(
            CONVERSATIONS_PATH, call
        )
        self.feedback: WorkspaceFeedback[R] = WorkspaceFeedback(FEEDBACK_PATH, call)
        self.memory: WorkspaceMemory[R] = WorkspaceMemory(NO_BASE, call)
        self.workspace: SharedWorkspace[R] = SharedWorkspace(call)
        """The shared business context: knowledge, facts and tables every agent reads."""

        self.dev_space: DevSpace[R] = DevSpace(DEV_SPACE_PATH, call)
        """Custom Python tool projects: files, test runs and versions (``hiro tools``)."""

        self.raw: Raw[R] = Raw(call)
        """Any endpoint the API serves, including the ones this facade does not name."""

    def manifest(self) -> R:
        """What ``hiro generate`` reads to emit a typed client."""
        return self._call_workspace(RequestSpec(MANIFEST_PATH))


class Client(_Workspace[Any]):
    """Entry point for agents that are not in the generated client.

    Holds one pooled connection for its lifetime, so a script that makes a hundred calls
    pays one TLS handshake rather than a hundred. Use it as a context manager, or call
    :meth:`close`, to release that pool; an injected ``http_client`` is never closed.
    """

    def __init__(self, **overrides: Unpack[ClientOptions]) -> None:
        self.config = resolve_config(**overrides)
        super().__init__(self._call)

    def _call(self, spec: RequestSpec) -> Any:
        return request(spec, self.config)

    def close(self) -> None:
        """Release the pooled connections this client owns."""
        self.config.pool.close()

    def __enter__(self) -> Client:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def agent(self, id_or_identity: str | AgentIdentity) -> Agent[Any]:
        """One agent by id, or by a full identity from the generated client."""
        return Agent(_identity(id_or_identity), self.config)

    def isolated_agent(self, id_or_identity: str | AgentIdentity) -> IsolatedAgent[Any]:
        """The same handle for an agent that isolates data per end user.

        A bare id carries no isolation mode, so :meth:`agent` cannot know to demand an
        end user and its runtime guard stays dormant. Naming the mode here restores both
        halves: a type checker requires ``user=``, and the guard refuses a call that
        arrives without one anyway.
        """
        return IsolatedAgent(_identity(id_or_identity, isolated=True), self.config)


class AsyncClient(_Workspace[Awaitable]):
    """The same surface as :class:`Client`, awaitable.

    The workspace collections are parameterised with the coroutine they hand back, not
    with :data:`~typing.Any`: typed as ``Any``, a forgotten ``await`` on
    ``client.skills.create(...)`` type-checks, drops the write, and only whispers a
    ``RuntimeWarning`` at exit while the sync twin performs it.
    """

    def __init__(self, **overrides: Unpack[ClientOptions]) -> None:
        self.config = resolve_config(**overrides)
        super().__init__(self._call)

    def _call(self, spec: RequestSpec) -> Awaitable:
        return arequest(spec, self.config)

    async def aclose(self) -> None:
        """Release the pooled connections this client owns.

        Named for the ``httpx``/``asyncio`` convention rather than mirroring
        :meth:`Client.close`: closing an async pool has to be awaited, and a sync-looking
        ``close()`` that returns an un-awaited coroutine is how a pool silently leaks.
        """
        await self.config.pool.aclose()

    async def __aenter__(self) -> AsyncClient:
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.aclose()

    def agent(self, id_or_identity: str | AgentIdentity) -> AsyncAgent[Any]:
        """One agent by id, or by a full identity from the generated client."""
        return AsyncAgent(_identity(id_or_identity), self.config)

    def isolated_agent(self, id_or_identity: str | AgentIdentity) -> AsyncIsolatedAgent[Any]:
        """The awaitable twin of :meth:`Client.isolated_agent`."""
        return AsyncIsolatedAgent(_identity(id_or_identity, isolated=True), self.config)
