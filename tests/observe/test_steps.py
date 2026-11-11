"""The decorator, steps, manual client, update helpers and trace propagation."""

from __future__ import annotations

import asyncio
import json
from typing import Any, cast

import pytest
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode

from hiro_ai import observe
from hiro_ai.observe import Client, step
from observe.support import BASE_URL, RUNTIME_KEY


def start() -> None:
    assert observe.init(api_key=RUNTIME_KEY, base_url=BASE_URL) is True


def by_name(memory: InMemorySpanExporter) -> dict[str, ReadableSpan]:
    return {span.name: span for span in memory.get_finished_spans()}


def attrs(span: ReadableSpan) -> dict[str, Any]:
    return dict(span.attributes or {})


def test_nested_decorators_build_one_tree(exported: InMemorySpanExporter) -> None:
    start()

    @observe.observe(name="lookup", kind="tool")
    def lookup(order: str) -> dict[str, str]:
        return {"order": order, "state": "shipped"}

    @observe.observe
    def answer(question: str, *, tone: str = "plain") -> str:
        return lookup("A1")["state"]

    assert answer("where?", tone="short") == "shipped"

    spans = by_name(exported)
    root, child = spans[answer.__qualname__], spans["lookup"]
    assert child.parent is not None and child.parent.span_id == root.context.span_id
    assert child.context.trace_id == root.context.trace_id
    assert attrs(root)["hiro.trace"] is True
    assert json.loads(attrs(root)["input.value"]) == {"question": "where?", "tone": "short"}
    assert attrs(root)["output.value"] == "shipped"
    assert attrs(child)["openinference.span.kind"] == "TOOL"
    assert json.loads(attrs(child)["output.value"])["state"] == "shipped"


def test_a_method_records_its_arguments_without_self(exported: InMemorySpanExporter) -> None:
    start()

    class Agent:
        @observe.observe(name="m")
        def run(self, text: str) -> str:
            return text

    Agent().run("hi")
    assert json.loads(attrs(by_name(exported)["m"])["input.value"]) == {"text": "hi"}


def test_capture_flags_leave_the_payloads_out(exported: InMemorySpanExporter) -> None:
    start()

    @observe.observe(name="quiet", capture_input=False, capture_output=False)
    def quiet(secret: str) -> str:
        return secret

    quiet("value")
    assert "input.value" not in attrs(by_name(exported)["quiet"])
    assert "output.value" not in attrs(by_name(exported)["quiet"])


def test_an_async_function_is_traced_across_its_awaits(exported: InMemorySpanExporter) -> None:
    start()

    @observe.observe(name="inner")
    async def inner() -> int:
        await asyncio.sleep(0)
        return 1

    @observe.observe(name="outer")
    async def outer() -> int:
        return await inner()

    assert asyncio.run(outer()) == 1
    spans = by_name(exported)
    assert spans["inner"].parent is not None
    assert spans["inner"].parent.span_id == spans["outer"].context.span_id
    assert attrs(spans["outer"])["output.value"] == "1"


def test_a_generator_span_lasts_until_it_is_exhausted(exported: InMemorySpanExporter) -> None:
    start()

    @observe.observe(name="stream")
    def stream() -> Any:
        with step("chunk", kind="tool"):
            yield 1
        yield 2

    produced = stream()
    assert next(produced) == 1
    assert exported.get_finished_spans() == ()
    with step("caller") as caller:
        assert caller is not None
        assert caller.parent is None
    assert list(produced) == [2]
    spans = by_name(exported)
    assert spans["chunk"].parent is not None
    assert spans["chunk"].parent.span_id == spans["stream"].context.span_id


def test_an_async_generator_span_closes_with_the_stream(exported: InMemorySpanExporter) -> None:
    start()

    @observe.observe(name="astream")
    async def astream() -> Any:
        yield 1
        yield 2

    async def consume() -> list[int]:
        return [item async for item in astream()]

    assert asyncio.run(consume()) == [1, 2]
    assert "astream" in by_name(exported)


def test_a_step_exports_what_it_was_given(exported: InMemorySpanExporter) -> None:
    start()
    with step(
        "search",
        kind="retrieval",
        input={"q": "hi"},
        output=["doc"],
        metadata={"source": "kb"},
        tags=["a", "b"],
        cost_usd=0.0279,
    ):
        pass

    found = attrs(by_name(exported)["search"])
    assert found["openinference.span.kind"] == "RETRIEVER"
    assert json.loads(found["input.value"]) == {"q": "hi"}
    assert json.loads(found["output.value"]) == ["doc"]
    assert json.loads(found["hiro.metadata"]) == {"source": "kb"}
    assert list(found["hiro.tags"]) == ["a", "b"]
    assert found["hiro.cost_usd"] == 0.0279


def test_an_unknown_kind_warns_and_the_step_still_runs(
    exported: InMemorySpanExporter, caplog: pytest.LogCaptureFixture
) -> None:
    start()
    with step("s", kind="teleport"):
        pass
    assert "openinference.span.kind" not in attrs(by_name(exported)["s"])
    assert "teleport" in caplog.text


def test_a_bad_cost_is_ignored_with_a_warning(
    exported: InMemorySpanExporter, caplog: pytest.LogCaptureFixture
) -> None:
    start()
    with step("s", cost_usd=-1):
        pass
    assert "hiro.cost_usd" not in attrs(by_name(exported)["s"])
    assert "cost" in caplog.text


def test_an_exception_marks_the_step_and_still_raises(exported: InMemorySpanExporter) -> None:
    start()
    with pytest.raises(ValueError), step("boom"):
        raise ValueError("nope")

    span = by_name(exported)["boom"]
    assert span.status.status_code is StatusCode.ERROR
    assert span.events[0].name == "exception"
    assert (span.events[0].attributes or {})["exception.type"] == "ValueError"


def test_an_unserializable_value_never_breaks_the_call(exported: InMemorySpanExporter) -> None:
    start()
    loop: dict[str, Any] = {}
    loop["self"] = loop
    with step("s", input=loop):
        pass
    assert attrs(by_name(exported)["s"])["input.value"] == "<unserializable>"


def test_update_helpers_reach_the_step_and_the_run(exported: InMemorySpanExporter) -> None:
    start()
    with (
        step("run", tags=["first"], metadata={"a": 1}),
        step("child", kind="tool", tags=["t1"]),
    ):
        observe.update_current_step(output="done", tags=["t2"], cost_usd=1.5, name="renamed")
        observe.update_current_run(
            output="final",
            tags=["second"],
            metadata={"b": 2},
            session_id="c_9",
            user_id="u_9",
        )

    spans = by_name(exported)
    child, run = attrs(spans["renamed"]), attrs(spans["run"])
    assert list(child["hiro.tags"]) == ["t1", "t2"]
    assert child["output.value"] == "done"
    assert child["hiro.cost_usd"] == 1.5
    assert list(run["hiro.tags"]) == ["first", "second"]
    assert json.loads(run["hiro.metadata"]) == {"a": 1, "b": 2}
    assert run["output.value"] == "final"
    assert run["session.id"] == "c_9"
    assert run["user.id"] == "u_9"


def test_update_run_inside_trace_lands_on_the_turn(exported: InMemorySpanExporter) -> None:
    start()
    with observe.trace("turn", session_id="c_1"), step("child"):
        observe.update_current_run(tags=["t"])
    assert list(attrs(by_name(exported)["turn"])["hiro.tags"]) == ["t"]


def test_environment_is_stamped_on_every_span_until_cleared(
    exported: InMemorySpanExporter,
) -> None:
    start()
    observe.set_environment("staging")
    with step("a"):
        pass
    observe.set_environment(None)
    with step("b"):
        pass

    spans = by_name(exported)
    assert attrs(spans["a"])["hiro.environment"] == "staging"
    assert "hiro.environment" not in attrs(spans["b"])


def test_log_flow_is_written_on_the_run_span_as_json(exported: InMemorySpanExporter) -> None:
    start()
    graph = {"nodes": [{"id": "start"}], "edges": []}
    with step("run"), step("child"):
        observe.log_flow(graph)
        observe.log_flow(cast(Any, ["not", "a", "mapping"]))

    assert json.loads(attrs(by_name(exported)["run"])["hiro.flow"]) == graph
    assert "hiro.flow" not in attrs(by_name(exported)["child"])


def test_the_manual_client_builds_a_tree_without_context(
    exported: InMemorySpanExporter,
) -> None:
    start()
    client = Client()
    run = client.run("job", input="go", tags=["manual"], session_id="c_2")
    child = client.step(run, "fetch", kind="tool", input={"id": 1})
    grandchild = child.step("parse", kind="model")
    grandchild.end(output="ok")
    child.update(tags=["x"])
    child.end(output={"rows": 2})
    child.end(output="ignored")
    run.end(output="finished")

    spans = by_name(exported)
    assert spans["job"].parent is None
    assert spans["fetch"].parent is not None
    assert spans["fetch"].parent.span_id == spans["job"].context.span_id
    assert spans["parse"].parent is not None
    assert spans["parse"].parent.span_id == spans["fetch"].context.span_id
    assert attrs(spans["job"])["session.id"] == "c_2"
    assert attrs(spans["job"])["output.value"] == "finished"
    assert json.loads(attrs(spans["fetch"])["output.value"]) == {"rows": 2}
    assert run.trace_id == format(spans["job"].context.trace_id, "032x")
    assert len(exported.get_finished_spans()) == 3


def test_a_manual_step_used_as_a_context_manager_records_the_error(
    exported: InMemorySpanExporter,
) -> None:
    start()
    with pytest.raises(RuntimeError), Client().run("job"):
        raise RuntimeError("bad")
    assert by_name(exported)["job"].status.status_code is StatusCode.ERROR


def test_traceparent_round_trips_across_a_process_boundary(
    exported: InMemorySpanExporter,
) -> None:
    start()
    with step("caller") as caller:
        headers = dict(observe.inject({}))
    assert headers["traceparent"].split("-")[1] == format(
        caller.get_span_context().trace_id, "032x"
    )

    with observe.continue_trace({"Traceparent": headers["traceparent"]}), step("callee"):
        pass
    remote = Client().run("manual", headers=headers)
    remote.end()

    spans = by_name(exported)
    assert spans["callee"].context.trace_id == spans["caller"].context.trace_id
    assert spans["callee"].parent is not None
    assert spans["callee"].parent.span_id == spans["caller"].context.span_id
    assert spans["manual"].context.trace_id == spans["caller"].context.trace_id


def test_every_call_is_harmless_without_init() -> None:
    @observe.observe
    def plain(value: int) -> int:
        return value + 1

    assert plain(1) == 2
    with step("s") as span:
        assert span is None
    observe.update_current_step(output="x")
    observe.update_current_run(tags=["x"])
    observe.log_flow({"nodes": []})
    observe.set_environment("dev")
    assert observe.attach(b"bytes", mime="image/png") is False
    assert Client().run("r").step("s").trace_id is None
    assert observe.inject({}) == {}
    assert observe.flush().ok
