"""The control-plane half of an agent handle: everything under ``/v1/agents/{id}``.

Split from :mod:`hiro_ai.agent` so the run surface stays readable, and assembled here from
:mod:`hiro_ai.resources` so each capability group stays small enough to review. These paths
already carry the agent id in the URL and the API scopes them by it, so a handle built
from the wrong id cannot reach another agent's data.
"""

from __future__ import annotations

from hiro_ai.constants import HTTP_POST
from hiro_ai.http import RequestSpec
from hiro_ai.resources.activity import (
    Connections,
    Conversations,
    Customers,
    Feedback,
    Memory,
    Runs,
    Triggers,
)
from hiro_ai.resources.base import (
    Awaitable,
    Call,
    Collection,
    Namespace,
    ProviderConfig,
    QueryValue,
    agent_base_path,
    page,
    query,
    segment,
)
from hiro_ai.resources.control import (
    Draft,
    Environment,
    Keys,
    Lessons,
    Mcp,
    Model,
    Prompts,
    Publish,
    ReleaseChecks,
    Risk,
    SkillPins,
    Spec,
    Subagents,
    Variables,
    Version,
    Versions,
)
from hiro_ai.resources.knowledge import Knowledge
from hiro_ai.resources.lab import (
    AnnotationQueues,
    Datasets,
    Evaluators,
    Ledger,
    Plans,
    Scenarios,
    Workflow,
)
from hiro_ai.resources.playground import Playground
from hiro_ai.resources.shared_context import AgentSharedContext
from hiro_ai.resources.tables import Rows, Tables
from hiro_ai.resources.workspace import Agents, Alerts, Approvals, Instances, Skills, Tools

__all__ = [
    "AgentResources",
    "Agents",
    "Alerts",
    "Approvals",
    "Awaitable",
    "Call",
    "Collection",
    "Connections",
    "Conversations",
    "Customers",
    "AnnotationQueues",
    "Datasets",
    "Draft",
    "Evaluators",
    "Environment",
    "Feedback",
    "Instances",
    "Keys",
    "Knowledge",
    "Ledger",
    "Lessons",
    "Mcp",
    "Memory",
    "Model",
    "Namespace",
    "Plans",
    "Prompts",
    "ProviderConfig",
    "Publish",
    "ReleaseChecks",
    "QueryValue",
    "Rows",
    "Risk",
    "Playground",
    "Runs",
    "Scenarios",
    "SkillPins",
    "Skills",
    "Subagents",
    "Tables",
    "Tools",
    "Triggers",
    "Variables",
    "Version",
    "Versions",
    "Workflow",
    "Spec",
    "agent_base_path",
    "page",
    "query",
    "segment",
]


class AgentResources[R]:
    """Every control-plane group an agent handle carries."""

    def __init__(self, agent_id: str, call: Call[R]) -> None:
        base = agent_base_path(agent_id)
        self._resources_base = base
        self._resources_call = call
        self.knowledge: Knowledge[R] = Knowledge(base, call)
        self.tables: Tables[R] = Tables(base, call)
        self.memory: Memory[R] = Memory(base, call)
        self.conversations: Conversations[R] = Conversations(base, call)
        self.connections: Connections[R] = Connections(base, call)
        self.triggers: Triggers[R] = Triggers(base, call)
        self.runs: Runs[R] = Runs(base, call)
        self.shared_context: AgentSharedContext[R] = AgentSharedContext(base, call)
        self.feedback: Feedback[R] = Feedback(base, call)
        self.customers: Customers[R] = Customers(base, call)

        self.model: Model[R] = Model(base, call)
        self.keys: Keys[R] = Keys(base, call)
        self.versions: Versions[R] = Versions(base, call)
        self.draft: Draft[R] = Draft(base, call)
        self.spec: Spec[R] = Spec(base, call)
        self.publish: Publish[R] = Publish(base, call)
        self.release_checks: ReleaseChecks[R] = ReleaseChecks(base, call)
        self.risk: Risk[R] = Risk(base, call)
        self.subagents: Subagents[R] = Subagents(base, call)
        self.skill_pins: SkillPins[R] = SkillPins(base, call)
        self.prompts: Prompts[R] = Prompts(base, call)
        self.mcp: Mcp[R] = Mcp(base, call)
        self.environment: Environment[R] = Environment(base, call)
        self.lessons: Lessons[R] = Lessons(base, call)
        self.variables: Variables[R] = Variables(base, call)

        self.evaluators: Evaluators[R] = Evaluators(base, call)
        self.datasets: Datasets[R] = Datasets(base, call)
        self.annotation_queues: AnnotationQueues[R] = AnnotationQueues(base, call)
        self.scenarios: Scenarios[R] = Scenarios(base, call)
        self.plans: Plans[R] = Plans(base, call)
        self.workflow: Workflow[R] = Workflow(base, call)
        self.playground: Playground[R] = Playground(base, call)

    def duplicate(self) -> R:
        """Copy this agent's setup into a new draft named "<name> copy".

        No credential, knowledge content or end-user data comes across. Returns the setup
        checklist, like an import. Needs ``manage_agents``.
        """
        return self._resources_call(
            RequestSpec(f"{self._resources_base}/duplicate", method=HTTP_POST)
        )
