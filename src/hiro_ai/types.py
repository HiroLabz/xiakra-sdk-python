"""The API's wire shapes, transcribed from the FastAPI schemas.

Kept separate from the runtime so a change in ``apps/api/src/hiro_ai/schemas`` has
exactly one place to land. Everything is a ``TypedDict`` rather than a model: these
values arrive as parsed JSON and are handed straight back, so a parallel object graph
would only add a conversion that can disagree with the wire.
"""

from __future__ import annotations

from typing import Any, Literal, NotRequired, TypedDict

JsonObject = dict[str, Any]

PrincipalKind = Literal["user", "visitor", "lead", "system"]
Channel = Literal["web_widget", "email", "sms", "api"]
IsolationMode = Literal["shared", "isolated"]
"""``domain/isolation.IsolationMode`` — ``isolated`` partitions data per end user."""
InvokeStatus = Literal["completed", "needs_input", "blocked"]
RunStatus = InvokeStatus | Literal["stopped"]
"""What a ``result`` frame may report: a stopped stream ends with ``stopped``."""
MessageStatus = Literal["completed", "stopped"]
"""``domain/message.MessageStatus`` — ``stopped`` when a reply was cut short."""
MessageRole = Literal["user", "assistant", "tool", "system"]
MemoryKind = Literal["fact", "document"]
"""Ingest takes ``fact`` or ``document``; ``summary`` is distillation-only and 422s."""

ShapingStatus = Literal["none", "applied", "repaired", "failed", "draft_not_applied"]
"""``domain/structured_io.ShapingStatus`` — what structured output did to the answer.

``output`` is present exactly on ``applied`` and ``repaired``. The other three are why
it is absent, and they are not interchangeable: ``none`` means the run named no schema,
``failed`` means no conforming object could be produced (still a 200 with a recorded
run, carrying :class:`RunError`), and ``draft_not_applied`` means the published config
ran while the pending draft is what configures the schema.
"""

ConfigSource = Literal["published", "draft"]
"""Which config a turn executed; ``published`` is the one that carries a version."""

ToolSource = Literal["platform", "custom", "agent", "mcp", "table"]
"""``schemas/agent_runtime_manifest.RuntimeToolEntry.source`` — where a bound tool came from."""


class RunError(TypedDict):
    """``schemas/run_error.RunError`` — a recoverable failure inside a 200 response.

    Distinct from the ``{"error": {...}}`` envelope an ``AppError`` renders: that one
    replaces the response, this one rides along with an answer the agent did give.
    """

    code: str
    message: str


class Principal(TypedDict, total=False):
    """``domain/envelope.Principal`` — the end user a run acts for."""

    kind: PrincipalKind
    id: str | None
    verified: bool
    email: str | None
    phone: str | None


class Attachment(TypedDict):
    """``schemas/structured_io.Attachment`` — base64 media, no data-URL prefix."""

    mime_type: str
    data: str
    filename: NotRequired[str]


class Interrupt(TypedDict, total=False):
    """``domain/results.Interrupt`` — why a run paused, and how to release it."""

    kind: str
    question: str
    options: list[str]
    questions: list[JsonObject]
    tool: str | None
    fields: list[JsonObject]
    approval_url: str | None
    token: str | None
    """The single-use approval token, which is what ``approvals.get``/``approve`` take.

    It was only ever reachable by string-parsing it back out of ``approval_url``, so
    every programmatic approver had to re-implement that parse. The URL stays for the
    callers that render a link.
    """

    expires_at: str | None
    execution_id: str | None
    context_ids: list[str]


class CitationCheck(TypedDict):
    """``domain/citation_check.CitationCheck`` — what the post-stream citation check found."""

    grounded: bool | None
    """``True`` when a marker maps to a provided source, ``False`` when grounding was
    required and none does, ``None`` when it was not required and nothing was cited."""
    required: bool
    kept: int
    """How many distinct provided sources the answer cites."""
    dropped: list[str]
    """Each removed marker, as ``[text]``, in order of appearance."""
    renumbered: bool


class RunResult(TypedDict, total=False):
    """``schemas/agent.InvokeResponse``, also ``/resume`` and the ``result`` frame."""

    status: RunStatus
    module: str
    plugin: str | None
    message: str | None
    output: JsonObject | None
    interrupt: Interrupt | None
    reasons: list[str] | None
    citations: list[JsonObject] | None
    principal_id: str | None
    conversation_id: str | None
    thread_id: str | None
    run_id: str | None
    """This turn's run row, which is what ``agent.runs.get`` and the trace surfaces take.

    Without it a caller could only find the run it had just made by searching, so the
    field is the difference between correlating a turn and guessing at one.
    """

    version_number: int | None
    config_source: ConfigSource | None
    output_schema_name: str | None
    shaping_status: ShapingStatus
    error: RunError | None
    citation_check: CitationCheck | None
    """Set on a streamed answer's ``result`` frame when the citation check ran; the
    frame's ``message`` and ``citations`` are then the corrected ones."""


class ConversationMessage(TypedDict, total=False):
    """``schemas/message.MessageOut`` — one turn of a conversation's active branch.

    ``sibling_ids`` lists every alternative at this turn's place, itself included and
    oldest first; pass one of them to ``conversations.switch`` to show that branch.
    """

    id: str
    conversation_id: str
    thread_id: str | None
    agent_id: str | None
    parent_message_id: str | None
    role: MessageRole
    status: MessageStatus
    content: str
    tokens: int | None
    citations: list[JsonObject] | None
    output: JsonObject | None
    citation_check: CitationCheck | None
    sibling_ids: list[str]
    sibling_index: int
    sibling_count: int
    livemode: bool
    created_at: str


class ForkResult(TypedDict):
    """``schemas/message.ForkOut`` — what a regenerate or an edit asks to run next.

    Send ``message`` unchanged as a run's message with ``conversation_id``; the run answers
    it on the new branch without recording the question twice.
    """

    conversation_id: str
    message: str
    user_message_id: str
    messages: list[ConversationMessage]


class BranchResult(TypedDict):
    """``schemas/message.BranchOut`` — the conversation's active branch after a switch."""

    conversation_id: str
    messages: list[ConversationMessage]


class StopResult(TypedDict):
    """``schemas/stream_stop.StreamStopOut`` — the stop was accepted for this run."""

    run_id: str
    stopping: bool


class SteerResult(TypedDict):
    """``POST /v1/agent/steer`` took the message; the running reply answers it before it ends.

    A reply that cannot take it is refused with a 409: ``no_run`` (send it as a normal
    message instead) or ``approval_pending`` (answer the card first), and 429 past five.
    """

    queued: bool


class NiruSyncRefusal(TypedDict):
    """One skill Niru refused in ``skills.niru_sync``, with Niru's own reason."""

    id: str
    name: str
    reason: str


class NiruSyncResult(TypedDict):
    """``POST /v1/skills/niru-sync`` — what one sync with Niru did.

    ``synced`` counts published skills now in line with Niru, ``removed`` the Niru copies
    deleted in this run, ``pending`` the changes not made because Niru was unreachable.
    A skill response carries ``niru: {state, reason, name}`` with its own sync state.
    """

    synced: int
    removed: int
    refused: list[NiruSyncRefusal]
    pending: int


class ModuleInfo(TypedDict, total=False):
    """``schemas/module.ModuleOut`` — one entry of the MODULE catalog.

    ``key`` is the value that goes in an agent's ``enabled_modules``; the rest is what a
    picker renders. Never assignable to ``enabled_tools`` — the two namespaces were one
    column until they were split, and the overlap silently stripped every built-in tool
    from any agent pinned to a module.
    """

    id: str
    product_id: str
    key: str
    name: str
    description: str | None
    plugin: str
    stage2: bool
    model_alias: str | None
    enabled: bool
    is_system: bool
    prompt_fragment: str | None
    tool_keys: list[str]
    created_at: str


class ToolInfo(TypedDict, total=False):
    """``schemas/tools.ToolInfoOut`` — one entry of the TOOL catalog.

    ``key`` is the value that goes in an agent's ``enabled_tools``, or in a subagent's
    ``tools``. ``examples`` is empty for a tool that supplies none — every user-defined
    tool, and any plugin that offers none.
    """

    key: str
    name: str
    description: str
    category: str
    source: str
    examples: list[str]


class RuntimeToolEntry(TypedDict, total=False):
    """``schemas/agent_runtime_manifest.RuntimeToolEntry`` — one tool a release binds."""

    key: str
    name: str
    source: ToolSource
    active: bool
    tested: bool
    pinned_version: int | None
    source_agent_id: str | None


class RuntimeManifest(TypedDict, total=False):
    """``schemas/agent_runtime_manifest.AgentRuntimeManifestOut``.

    What a draft or published release actually resolves to, which is the only place the
    two capability namespaces appear side by side: ``modules`` holds MODULE keys and
    ``requested_tools``/``resolved_tools`` hold TOOL keys. ``missing_tools`` is what was
    asked for and could not be bound, and is why ``publishable`` is false.
    """

    source: ConfigSource
    model_profile_id: str | None
    allowed_models: list[str]
    modules: list[str]
    requested_tools: list[str]
    resolved_tools: list[RuntimeToolEntry]
    missing_tools: list[str]
    skills: list[str]
    subagents: list[str]
    tables: list[str]
    mcp_servers: list[str]
    explicit_tool_grants: bool
    publishable: bool


class AgentCapabilities(TypedDict):
    """The two capability namespaces an agent carries, read back as a pair.

    Separate keys rather than one list, because they are separate vocabularies:
    ``modules`` governs stage-1 routing and ``tools`` governs stage-2 assembly.
    """

    modules: list[str]
    tools: list[str]


class ManifestField(TypedDict):
    """One field of an output schema; ``fields`` recurses for ``object``."""

    name: str
    type: str
    description: NotRequired[str]
    required: bool
    repeated: bool
    enum_values: list[str]
    fields: list[ManifestField]


class ManifestSchema(TypedDict):
    """One named entry in an agent's output-schema registry."""

    name: str
    description: NotRequired[str]
    fields: list[ManifestField]
    json_schema: NotRequired[JsonObject | None]


class ManifestColumn(TypedDict):
    name: str
    type: str
    required: bool


class ManifestTable(TypedDict):
    id: str
    name: str
    columns: list[ManifestColumn]


class ManifestSubagent(TypedDict):
    id: str
    name: str
    description: NotRequired[str | None]


class ManifestToolArg(TypedDict):
    name: str
    description: NotRequired[str]
    required: bool


class ManifestTool(TypedDict):
    key: str
    name: str
    description: NotRequired[str]
    args: list[ManifestToolArg]


class ManifestAgent(TypedDict):
    """One agent as the generator sees it: identity plus everything it owns."""

    id: str
    slug: str
    name: str
    description: NotRequired[str | None]
    isolation_mode: NotRequired[IsolationMode]
    """Absent on an older API, which only ever served shared agents."""

    output_schemas: list[ManifestSchema]
    default_output_schema: NotRequired[str | None]
    tables: list[ManifestTable]
    subagents: list[ManifestSubagent]
    enabled_tools: list[str]


class Manifest(TypedDict):
    """``schemas/sdk_manifest.SdkManifest`` — the whole input to ``hiro generate``."""

    version: int
    tenant_id: str
    product: str
    """The workspace's product slug — every run request must declare it."""

    livemode: bool
    agents: list[ManifestAgent]
    tools: list[ManifestTool]


AgentTestRunStatus = Literal["queued", "running", "pass", "flaky", "fail", "error"]
"""``domain/agent_test_status.RunStatus`` — ``queued``/``running`` until it finishes.

``flaky`` counts as passing: enough trials passed to meet ``must_pass``, not all of them.
"""

AgentTestTrialStatus = Literal["pass", "fail", "error"]
AgentTestCheckStatus = Literal["pass", "fail", "skip"]
"""``skip`` is a check that could not be judged, such as a tool check on an external run
whose driver could not see the agent's calls. It is never counted as a pass."""

AgentTestSeverity = Literal["high", "medium", "low"]
AgentTestCategory = Literal[
    "loop", "limit", "unsafe_action", "wrong_tool", "made_up", "missing_info", "critic", "error"
]
AgentTestStrength = Literal["exact", "text", "trace", "ai"]
"""How a check was judged; only ``ai`` checks can be overruled."""

AgentTestFake = Literal["mock", "block", "error"]
"""``domain/agent_test_fakes.FakeKind`` — how a test answered a tool call instead of running it."""

AgentTestDriver = Literal["hosted", "external"]
AgentTestPublishState = Literal["passed", "failed", "running", "not_run", "outdated"]


class AgentTestIssue(TypedDict):
    """``schemas/agent_test.AgentTestIssue`` — one problem with a test's source."""

    path: str
    """Where the problem is, such as ``steps[2].check.used``; ``$`` is the whole test."""
    message: str
    line: int | None


class AgentTestValidation(TypedDict):
    """``schemas/agent_test.AgentTestValidation`` — validity, every problem, and the spec."""

    valid: bool
    errors: list[AgentTestIssue]
    spec: JsonObject | None


class AgentTestRun(TypedDict):
    """``schemas/agent_test.AgentTestRunOut`` — one run, without its trials' details."""

    id: str
    test_id: str
    status: AgentTestRunStatus
    total: int
    passed: int
    must_pass: int
    cost_usd: float
    tokens: int
    duration_ms: int | None
    error: str | None
    created_at: str
    finished_at: str | None
    trial_statuses: list[AgentTestTrialStatus]
    driver: AgentTestDriver
    draft_hash: str | None
    """The content hash of the agent draft this run tested."""


class AgentTest(TypedDict):
    """``schemas/agent_test.AgentTestOut`` — a saved test with its newest run.

    ``name`` is the source's ``test:`` line, which is what ``hiro test run`` matches on.
    """

    id: str
    agent_id: str
    name: str
    tags: list[str]
    source: str
    spec: JsonObject
    last_run: AgentTestRun | None
    created_at: str
    updated_at: str


class AgentTestTurn(TypedDict):
    """One message of a trial's conversation; ``chat`` counts ``new_chat`` restarts."""

    role: Literal["user", "agent", "customer_sim"]
    text: str
    chat: int


class AgentTestStep(TypedDict):
    """One tool call the agent made during a trial; ``turn`` indexes ``turns``."""

    turn: int
    tool: str
    args: JsonObject | None
    result_excerpt: str | None
    faked: AgentTestFake | None


class AgentTestCheckResult(TypedDict):
    """One check of a trial and its verdict; ``step`` indexes the test's ``steps``."""

    step: int
    kind: str
    expected: Any
    status: AgentTestCheckStatus
    reason: str
    strength: AgentTestStrength
    overruled: bool
    """A person overruled the AI reviewer's fail, so this check counts as a pass."""


class AgentTestFinding(TypedDict):
    """One thing to fix that a trial turned up."""

    severity: AgentTestSeverity
    category: AgentTestCategory
    title: str
    detail: str


class AgentTestTrial(TypedDict):
    """One trial of a run: the conversation, its tool calls, checks and findings."""

    n: int
    status: AgentTestTrialStatus
    duration_ms: int
    tokens: int
    cost_usd: float
    error: str | None
    turns: list[AgentTestTurn]
    steps: list[AgentTestStep]
    checks: list[AgentTestCheckResult]
    findings: list[AgentTestFinding]


class AgentTestRunDetail(AgentTestRun):
    """``schemas/agent_test.AgentTestRunDetail`` — a run with every trial in full."""

    test_name: str
    trials: list[AgentTestTrial]


class AgentTestRunAll(TypedDict):
    """``schemas/agent_test.AgentTestRunAllOut`` — the runs a "Run all tests" started."""

    runs: list[AgentTestRun]


class AgentTestMessage(TypedDict):
    """One message of a chat, in the shape chat-completion APIs take."""

    role: Literal["user", "assistant"]
    content: str


class AgentTestNextTurn(TypedDict):
    """``schemas/agent_test.AgentTestNextTurn`` — what to send the outside agent next.

    ``messages`` is the whole current chat ending with ``message``, for an agent that keeps
    no history; ``conversation_id`` is stable for the chat, for one that does. The answer
    echoes ``trial``, ``attempt`` and ``turn``.
    """

    trial: int
    attempt: int
    chat: int
    turn: int
    message: str
    messages: list[AgentTestMessage]
    conversation_id: str


class AgentTestExternalRun(TypedDict):
    """``schemas/agent_test.AgentTestExternalRun`` — ``next`` is ``None`` once it ended."""

    run: AgentTestRun
    next: AgentTestNextTurn | None


class AgentTestToolCall(TypedDict):
    """A tool call the outside agent made, as its driver saw it."""

    name: str
    arguments: NotRequired[JsonObject | None]


class AgentTestReply(TypedDict, total=False):
    """What the outside agent answered to one turn; every key may be left out.

    Leave ``tool_calls`` out (or ``None``) when the agent's calls were not visible: the
    test's tool checks are then skipped, never passed. Send ``error`` instead of ``reply``
    when the agent could not answer.
    """

    reply: str | None
    error: str | None
    tool_calls: list[AgentTestToolCall] | None
    tokens: int
    cost_usd: float


class AgentTestTurnAnswer(AgentTestReply):
    """``schemas/agent_test.AgentTestTurnIn`` — a reply addressed to the turn it answers.

    A reply for any other turn (a retried or stale post) is a 409
    ``agent_test_turn_mismatch`` and records nothing.
    """

    trial: int
    attempt: int
    turn: int


class AgentTestPublishItem(TypedDict):
    """One must-pass-before-publish test and where it stands for the current draft."""

    test_id: str
    name: str
    state: AgentTestPublishState
    last_run: AgentTestRun | None


class AgentTestPublishCheck(TypedDict):
    """``schemas/agent_test_quality.AgentTestPublishCheck`` — the "Before you publish" list.

    ``blocked`` (a must-pass test ran on this draft and failed) is the only state that stops
    a publish; an unrun or ``outdated`` test only warns.
    """

    required: bool
    ready: bool
    blocked: bool
    tests: list[AgentTestPublishItem]


class AgentTestTool(TypedDict):
    """A tool a test can name; ``changes_things`` tools are held, not run, in a test run."""

    name: str
    title: str
    description: str
    changes_things: bool


class AgentTestDraft(TypedDict):
    """One drafted test: a valid YAML ``source``, its spec, why, and what a good reply does."""

    source: str
    spec: JsonObject
    why: str
    good: str


class AgentTestDrafts(TypedDict):
    """``schemas/agent_test_quality.AgentTestDrafts`` — ``ai_used`` is false without a model."""

    drafts: list[AgentTestDraft]
    ai_used: bool


class AgentTestReviewer(TypedDict):
    """How many AI checks of the agent's recent runs reached a verdict, and were overruled."""

    ai_checks: int
    overruled: int


AgentTestDescribeDraft = TypedDict(
    "AgentTestDescribeDraft", {"from": Literal["describe"], "text": str}
)
"""Draft tests from what the agent should do. Needs a model (422 ``agent_test_needs_model``)."""

AgentTestConversationDraft = TypedDict(
    "AgentTestConversationDraft", {"from": Literal["conversation"], "conversation_id": str}
)
"""Draft a test that replays one of the agent's real chats."""

AgentTestSuggestDraft = TypedDict("AgentTestSuggestDraft", {"from": Literal["suggest"]})
"""Suggest tests for the agent as it is set up."""

AgentTestDraftRequest = AgentTestDescribeDraft | AgentTestConversationDraft | AgentTestSuggestDraft
"""``schemas/agent_test_quality.AgentTestDraftRequest`` — told apart by ``from``, a Python
keyword, which is why these three are declared in the functional form."""


class AgentTestOverrule(TypedDict):
    """``schemas/agent_test_quality.AgentTestOverrule`` — one AI check of a run.

    ``right: True`` counts the failed check as a pass; ``False`` restores the reviewer's
    verdict. ``trial`` is the trial's ``n``; ``check`` indexes that trial's ``checks``.
    """

    trial: int
    check: int
    right: bool
