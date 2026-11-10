"""What one run request looks like on the wire.

Split from :mod:`hiro_ai.agent` so the handle classes stay readable: this half decides what
a turn *says* — which agent, which end user, which output schema, which tools — and the
handles decide how to send it. ``agent_id`` on the body is what selects the agent: the API
resolves the body's selector first, then the API key's binding, then the tenant default. So
one secret key drives every agent in a workspace, and a key bound to a single agent is still
confined to it — naming a sibling is refused as a 404.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TypedDict

from hiro_ai.constants import DEFAULT_PRINCIPAL_KIND, HTTP_POST, IDEMPOTENCY_HEADER, WAND_PATH
from hiro_ai.errors import IsolationError
from hiro_ai.http import ClientConfig, RequestSpec
from hiro_ai.output_schema import SchemaOption, schema_fields
from hiro_ai.types import Attachment, Channel, JsonObject, Principal

ISOLATION_MESSAGE = (
    "Agent {slug!r} isolates data per end user. Pass user='<your end user id>' to this "
    "call so it reads and writes only that user's data."
)


@dataclass(frozen=True, slots=True)
class AgentIdentity:
    """What the generator embeds about an agent; only ``id`` ever reaches the wire."""

    id: str
    slug: str
    name: str
    description: str | None = None
    default_output_schema: str | None = None
    isolated: bool = False
    """Set by the generator for an ``isolated`` agent; drives the runtime guard."""


class KnowledgeOptions(TypedDict, total=False):
    """One run's knowledge search choices; both only narrow what the agent is set to."""

    top_k: int
    """Passages per search, 1 to 25, for ``document_search`` and knowledge recall."""
    document_ids: list[str]
    """Search only these documents, within the agent's own document scope."""


@dataclass(frozen=True, slots=True)
class ResumeTarget:
    """How the API addresses a paused run: by conversation and thread, never by run."""

    conversation: str
    thread: str


class _RunOptionsBase(TypedDict, total=False):
    """Everything a run may carry beyond its message and the end user it acts for.

    Split out so ``user`` can be optional on :class:`RunOptions` and required on
    :class:`IsolatedRunOptions`: redeclaring an inherited key with a different
    totality is not sound, so the two variants are siblings rather than parent
    and child.
    """

    principal: Principal
    conversation: str
    session: str
    """The client session this turn belongs to; part of conversation resolution.

    Two sessions of one end user get two conversations, and a run naming no session only
    continues a conversation that named none either.
    """

    new_conversation: bool
    """Start a fresh conversation instead of rejoining the end user's current one.

    The "new chat" action. The conversation it replaces is closed, not erased — its
    transcript stays readable through ``client.conversations`` — so this is how a thread
    stops accumulating context forever rather than how history is destroyed. Mutually
    exclusive with ``conversation``: naming one to continue and asking for a new one are
    opposite instructions, and the API refuses the pair with a 422 rather than picking a
    silent winner.
    """

    channel: Channel
    store: bool
    """``False`` runs the turn without keeping its content (``POST /v1/agent/invoke`` only).

    No conversation or messages, no reply snippet on the run and spans without inputs or
    outputs; the run row keeps status, timings, tokens and cost. It runs in a conversation
    of its own, so it cannot be combined with ``conversation``, ``session``,
    ``new_conversation`` or ``idempotency_key``, and ``stream`` refuses it (422). The SDK
    sends no automatic idempotency key with it either, so a turn that fails in transit is
    not retried: nothing was kept, so call ``run`` again yourself if you want another try.
    """

    module: str
    schema: SchemaOption
    """The shape of ``output``: a saved schema's name, a JSON Schema ``dict``, or a Pydantic
    model class (``ask`` then returns an instance). A dict or class needs a secret key."""

    tools: list[str]
    """Tool names this run may use. Narrows the agent's own tools; never adds one."""

    knowledge: KnowledgeOptions
    model: str
    temperature: float
    system_prompt: str
    attachments: list[Attachment]
    idempotency_key: str


class RunOptions(_RunOptionsBase, total=False):
    """Everything a run may carry beyond its message."""

    user: str


class IsolatedRunOptions(_RunOptionsBase):
    """:class:`RunOptions` with the end user promoted from optional to required."""

    user: str


def _principal(options: RunOptions) -> Principal | None:
    given = options.get("principal")
    if given is not None:
        return given
    user = (options.get("user") or "").strip()
    return Principal(kind=DEFAULT_PRINCIPAL_KIND, id=user) if user else None


def _require_end_user(identity: AgentIdentity, options: RunOptions) -> None:
    """Belt and braces behind the type system: refuse an isolated run with no end user.

    The generated handle already makes this a type error, but a hand-built
    :class:`AgentIdentity`, an untyped call site or a ``dict`` splatted into
    ``**options`` all reach the wire otherwise — and the failure there is silent data
    pooling, not an exception.
    """
    if not identity.isolated:
        return
    principal = _principal(options)
    if principal is not None and (principal.get("id") or "").strip():
        return
    raise IsolationError(ISOLATION_MESSAGE.format(slug=identity.slug))


def _defined(body: JsonObject) -> JsonObject:
    return {key: value for key, value in body.items() if value is not None}


def run_schema(identity: AgentIdentity, options: RunOptions) -> SchemaOption | None:
    """The schema a turn is held to: the caller's, else the generated default name."""
    return options.get("schema") or identity.default_output_schema


def _run_options(identity: AgentIdentity, options: RunOptions) -> JsonObject:
    """The schema, tool and knowledge fields shared by a run and a resume."""
    tools = options.get("tools")
    return {
        **schema_fields(run_schema(identity, options)),
        "capabilities": list(tools) if tools is not None else None,
        "knowledge": options.get("knowledge"),
    }


def run_body(
    identity: AgentIdentity, config: ClientConfig, message: str, options: RunOptions
) -> JsonObject:
    """The ``InvokeRequest`` body for one turn."""
    _require_end_user(identity, options)
    return _defined(
        {
            "agent_id": identity.id,
            "product": config.product,
            "message": message,
            "module": options.get("module"),
            "principal": _principal(options),
            "channel": options.get("channel"),
            "conversation_id": options.get("conversation"),
            "session_id": options.get("session"),
            "new_conversation": options.get("new_conversation"),
            "store": options.get("store"),
            "model": options.get("model"),
            "temperature": options.get("temperature"),
            "system_prompt": options.get("system_prompt"),
            "attachments": options.get("attachments"),
            **_run_options(identity, options),
        }
    )


def resume_body(
    identity: AgentIdentity,
    config: ClientConfig,
    target: ResumeTarget,
    answer: JsonObject | str,
    options: RunOptions,
) -> JsonObject:
    """The ``ResumeRequest`` body; a string answer is a message, an object a payload."""
    _require_end_user(identity, options)
    reply = {"message": answer} if isinstance(answer, str) else {"resume_payload": answer}
    return _defined(
        {
            "agent_id": identity.id,
            "product": config.product,
            "module": options.get("module"),
            "conversation_id": target.conversation,
            "thread_id": target.thread,
            "principal": _principal(options),
            **_run_options(identity, options),
            **reply,
        }
    )


def idempotency_headers(options: RunOptions) -> dict[str, str] | None:
    """``Idempotency-Key`` when the caller supplied one, else nothing."""
    key = options.get("idempotency_key")
    return None if key is None else {IDEMPOTENCY_HEADER: key}


def run_spec(path: str, body: JsonObject, options: RunOptions) -> RequestSpec:
    """A run request, carrying ``Idempotency-Key`` when the caller supplied one."""
    return RequestSpec(path, method=HTTP_POST, json=body, headers=idempotency_headers(options))


def wand_spec(field: str, prompt: str, context: JsonObject | None) -> RequestSpec:
    """A single-field generation request."""
    body = _defined({"generation_type": field, "prompt": prompt, "context": context})
    return RequestSpec(WAND_PATH, method=HTTP_POST, json=body)
