"""Measuring and planning: evaluators, datasets, scenarios, plans and the workflow graph.

Several routes here answer 200 where the verb suggests 201 or 204 — ``evaluate``,
``Workflow.execute`` and ``Ledger.reset`` all return a body — so each returns its
payload rather than nothing.
"""

from __future__ import annotations

from collections.abc import Sequence

from hiro_ai.constants import HTTP_POST, IDEMPOTENCY_HEADER, LIMIT_PARAM
from hiro_ai.http import RequestSpec
from hiro_ai.resources.base import Call, Namespace, page, query, segment
from hiro_ai.types import JsonObject

EVALUATORS_PATH = "/evaluators"
TEMPLATES_PATH = "/evaluator-templates"


class Evaluators[R](Namespace[R]):
    """Scorers that judge this agent's answers, online or against a dataset.

    Based on the agent rather than on ``/evaluators`` because the template catalogue is
    a sibling route (``/evaluator-templates``), not a child of the collection.
    """

    def list(self) -> R:
        return self._get(EVALUATORS_PATH)

    def get(self, evaluator_id: str) -> R:
        return self._get(f"{EVALUATORS_PATH}/{segment(evaluator_id)}")

    def create(self, spec: JsonObject) -> R:
        return self._post(EVALUATORS_PATH, spec)

    def update(self, evaluator_id: str, changes: JsonObject) -> R:
        return self._patch(f"{EVALUATORS_PATH}/{segment(evaluator_id)}", changes)

    def delete(self, evaluator_id: str) -> R:
        return self._delete(f"{EVALUATORS_PATH}/{segment(evaluator_id)}")

    def evaluate(self, evaluator_id: str, spec: JsonObject) -> R:
        """Score one output now; ``spec["output"]`` is the only required field."""
        return self._post(f"{EVALUATORS_PATH}/{segment(evaluator_id)}/evaluate", spec)

    def run(self, evaluator_id: str, spec: JsonObject) -> R:
        """Score a whole dataset; ``spec["dataset_id"]`` is required."""
        return self._post(f"{EVALUATORS_PATH}/{segment(evaluator_id)}/run", spec)

    def shadow_run(self, evaluator_id: str, spec: JsonObject) -> R:
        """Compare immutable champion and candidate versions over one dataset."""
        return self._post(f"{EVALUATORS_PATH}/{segment(evaluator_id)}/shadow-run", spec)

    def runs(self, evaluator_id: str, *, limit: int | None = None) -> R:
        """List reproducibility and aggregate evidence for prior evaluator runs."""
        page_query = query({LIMIT_PARAM: limit})
        return self._get(f"{EVALUATORS_PATH}/{segment(evaluator_id)}/evaluation-runs{page_query}")

    def summary(self, evaluator_id: str) -> R:
        return self._get(f"{EVALUATORS_PATH}/{segment(evaluator_id)}/summary")

    def evaluations(self, evaluator_id: str, *, limit: int | None = None) -> R:
        page_query = query({LIMIT_PARAM: limit})
        return self._get(f"{EVALUATORS_PATH}/{segment(evaluator_id)}/evaluations{page_query}")

    def attempts(self, evaluator_id: str, *, limit: int | None = None) -> R:
        """Every scoring attempt this evaluator made, failures included.

        Distinct from :meth:`evaluations`, which lists only what it successfully *scored*.
        An evaluator whose judge credentials were revoked has an empty ``evaluations`` list
        and a full ``attempts`` list — the second is what tells the two apart.
        """
        page_query = query({LIMIT_PARAM: limit})
        return self._get(f"{EVALUATORS_PATH}/{segment(evaluator_id)}/attempts{page_query}")

    def health(self, evaluator_id: str) -> R:
        """Whether this evaluator is working: outcome counts and its failure streak."""
        return self._get(f"{EVALUATORS_PATH}/{segment(evaluator_id)}/health")

    def templates(self) -> R:
        return self._get(TEMPLATES_PATH)


class Datasets[R](Namespace[R]):
    """Labelled examples an evaluator runs against."""

    def __init__(self, base: str, call: Call[R]) -> None:
        super().__init__(f"{base}/datasets", call)

    def list(self) -> R:
        return self._get()

    def create(self, spec: JsonObject) -> R:
        return self._post(body=spec)

    def delete(self, dataset_id: str) -> R:
        return self._delete(f"/{segment(dataset_id)}")

    def examples(self, dataset_id: str) -> R:
        return self._get(f"/{segment(dataset_id)}/examples")

    def add_example(self, dataset_id: str, example: JsonObject) -> R:
        return self._post(f"/{segment(dataset_id)}/examples", example)


class Scenarios[R](Namespace[R]):
    """Rehearsed conversations, replayed against the live agent."""

    def __init__(self, base: str, call: Call[R]) -> None:
        super().__init__(f"{base}/scenarios", call)

    def list(self) -> R:
        return self._get()

    def create(self, spec: JsonObject) -> R:
        return self._post(body=spec)

    def run(self, scenario_id: str) -> R:
        """A failing agent is reported as ``status: "error"`` inside a 200, not a 4xx."""
        return self._post(f"/{segment(scenario_id)}/run")

    def delete(self, scenario_id: str) -> R:
        return self._delete(f"/{segment(scenario_id)}")


class Ledger[R](Namespace[R]):
    """Per-step execution state for one plan."""

    def get(self, plan_id: str) -> R:
        return self._get(f"/{segment(plan_id)}/ledger")

    def seed(self, plan_id: str) -> R:
        """Idempotent: seeding a ledger that already exists returns the existing one."""
        return self._post(f"/{segment(plan_id)}/ledger")

    def reset(self, plan_id: str) -> R:
        """Answers 200 with the emptied ledger rather than a 204."""
        return self._delete(f"/{segment(plan_id)}/ledger")


class Plans[R](Namespace[R]):
    """Multi-step plans this agent drafts and then executes."""

    def __init__(self, base: str, call: Call[R]) -> None:
        super().__init__(f"{base}/plans", call)
        self.ledger: Ledger[R] = Ledger(f"{base}/plans", call)

    def list(self) -> R:
        return self._get()

    def get(self, plan_id: str) -> R:
        return self._get(f"/{segment(plan_id)}")

    def create(self, spec: JsonObject) -> R:
        """Draft a plan from a goal; ``spec["goal"]`` is required."""
        return self._post(body=spec)

    def update(self, plan_id: str, changes: JsonObject) -> R:
        """409s once a ledger exists — edit the plan before you start executing it."""
        return self._patch(f"/{segment(plan_id)}", changes)

    def execute(self, plan_id: str, options: JsonObject | None = None) -> R:
        return self._post(f"/{segment(plan_id)}/execute", options or {})

    def continue_in_background(self, plan_id: str, options: JsonObject | None = None) -> R:
        """Continue durably until the plan completes, blocks or escalates."""
        return self._post(f"/{segment(plan_id)}/continue", options or {})

    def delete(self, plan_id: str) -> R:
        return self._delete(f"/{segment(plan_id)}")

    def estimate(self, plan_id: str) -> R:
        """What running every step of the plan is expected to cost. An estimate, not a quote."""
        return self._get(f"/{segment(plan_id)}/estimate")


class Workflow[R](Namespace[R]):
    """The agent's visual graph, and the executions of it."""

    def __init__(self, base: str, call: Call[R]) -> None:
        super().__init__(f"{base}/workflow", call)
        self._agent_base = base

    def graph(self) -> R:
        return self._get("/graph")

    def set_graph(self, graph: JsonObject) -> R:
        """``version`` is optimistic concurrency; a stale one is a ``GRAPH_VERSION_CONFLICT``."""
        return self._put("/graph", graph)

    def validate(self) -> R:
        return self._post("/validate")

    def from_template(self, template_id: str) -> R:
        """Replace the draft canvas with a workflow template's. Needs ``manage_agents``."""
        return self._call(
            RequestSpec(
                f"{self._agent_base}/workflow-from-template/{segment(template_id)}",
                method=HTTP_POST,
            )
        )

    def estimate(self) -> R:
        """What one run of the canvas is expected to cost. An estimate, not a quote."""
        return self._get("/estimate")

    def execute(
        self, request: JsonObject | None = None, *, idempotency_key: str | None = None
    ) -> R:
        """Run the published canvas. Retried safely: the API replays a repeated key.

        Pass ``idempotency_key`` to choose the key yourself (the SDK stamps one when you
        do not). A request with ``"store": false`` refuses a key (422), so none is added.
        """
        headers = None if idempotency_key is None else {IDEMPOTENCY_HEADER: idempotency_key}
        return self._call(
            RequestSpec(
                f"{self._base}/execute", method=HTTP_POST, json=request or {}, headers=headers
            )
        )

    def executions(self, *, limit: int | None = None, offset: int | None = None) -> R:
        return self._get(f"/executions{page(limit, offset)}")

    def execution(self, execution_id: str) -> R:
        return self._get(f"/executions/{segment(execution_id)}")

    def cancel(self, execution_id: str) -> R:
        return self._post(f"/executions/{segment(execution_id)}/cancel")

    def resume(self, execution_id: str, spec: JsonObject) -> R:
        """Answer a paused block; ``spec["context_id"]`` names which one."""
        return self._post(f"/executions/{segment(execution_id)}/resume", spec)


class AnnotationQueues[R](Namespace[R]):
    """Human review queues: assign runs to reviewers and collect typed labels.

    Configuration and progress only. ``claim`` and ``submit`` are deliberately absent: both
    record *who* reviewed an item, and an API key has no reviewer identity — an assignment
    attributed to nobody cannot support the inter-rater agreement that multi-annotator queues
    exist to measure. Those two are console-session routes.
    """

    def __init__(self, base: str, call: Call[R]) -> None:
        super().__init__(f"{base}/annotation-queues", call)

    def list(self) -> R:
        return self._get()

    def create(self, spec: JsonObject) -> R:
        """Create a queue; ``spec["name"]`` is required.

        ``feedback_tags`` must name dimensions the agent already defines, and
        ``annotators_per_item`` above 1 is what turns a worklist into an agreement measurement.
        """
        return self._post("", spec)

    def get(self, queue_id: str) -> R:
        return self._get(f"/{segment(queue_id)}")

    def update(self, queue_id: str, changes: JsonObject) -> R:
        return self._patch(f"/{segment(queue_id)}", changes)

    def delete(self, queue_id: str) -> R:
        return self._delete(f"/{segment(queue_id)}")

    def add_items(self, queue_id: str, run_ids: Sequence[str]) -> R:
        """Queue runs for review. Runs already queued are skipped, so re-adding is safe."""
        return self._post(f"/{segment(queue_id)}/items", {"run_ids": list(run_ids)})

    def progress(self, queue_id: str) -> R:
        """How much of the queue is fully reviewed, and who has done the work."""
        return self._get(f"/{segment(queue_id)}/progress")

    def assignments(self, queue_id: str, item_id: str) -> R:
        """Who has reviewed one item — the raw material for an agreement calculation."""
        return self._get(f"/{segment(queue_id)}/items/{segment(item_id)}/assignments")
