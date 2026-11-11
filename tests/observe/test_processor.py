"""What leaves the process: disable, capture off, anonymizers and the flush report."""

from __future__ import annotations

import json
import threading
from collections.abc import Iterator, Sequence
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, ClassVar

import pytest
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export import (
    SimpleSpanProcessor,
    SpanExporter,
    SpanExportResult,
)
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from hiro_ai import observe
from hiro_ai.observe import FlushReport, step
from hiro_ai.observe._processor import partial_success_of
from hiro_ai.observe._state import ExportCounts
from observe.support import BASE_URL, RUNTIME_KEY

EMAIL = "someone@example.test"


def attrs(span: ReadableSpan) -> dict[str, Any]:
    return dict(span.attributes or {})


def test_the_environment_flag_exports_nothing(
    monkeypatch: pytest.MonkeyPatch, exported: InMemorySpanExporter
) -> None:
    monkeypatch.setenv("HIRO_OBSERVE_DISABLED", "true")

    assert observe.init(api_key=RUNTIME_KEY, base_url=BASE_URL) is False
    with step("s") as span:
        assert span is None
    assert exported.get_finished_spans() == ()


def test_a_false_value_does_not_disable(
    monkeypatch: pytest.MonkeyPatch, exported: InMemorySpanExporter
) -> None:
    monkeypatch.setenv("HIRO_OBSERVE_DISABLED", "0")
    assert observe.init(api_key=RUNTIME_KEY, base_url=BASE_URL) is True


def test_disable_and_enable_toggle_at_runtime(exported: InMemorySpanExporter) -> None:
    observe.init(api_key=RUNTIME_KEY, base_url=BASE_URL)

    observe.disable()
    with step("off") as span:
        assert span is None
    observe.enable()
    with step("on"):
        pass

    assert [span.name for span in exported.get_finished_spans()] == ["on"]


def test_a_span_ending_while_disabled_is_not_exported(exported: InMemorySpanExporter) -> None:
    observe.init(api_key=RUNTIME_KEY, base_url=BASE_URL)
    with step("midway"):
        observe.disable()
    assert exported.get_finished_spans() == ()


def test_enable_overrides_the_environment_flag(
    monkeypatch: pytest.MonkeyPatch, exported: InMemorySpanExporter
) -> None:
    monkeypatch.setenv("HIRO_OBSERVE_DISABLED", "1")
    observe.enable()
    assert observe.init(api_key=RUNTIME_KEY, base_url=BASE_URL) is True


def test_capture_off_strips_payloads_and_exception_text(exported: InMemorySpanExporter) -> None:
    observe.init(api_key=RUNTIME_KEY, base_url=BASE_URL, capture_content=False)

    with (
        pytest.raises(ValueError),
        step("s", input=EMAIL, output=EMAIL, tags=["kept"], metadata={"kept": 1}),
    ):
        raise ValueError(f"failed for {EMAIL}")

    span = exported.get_finished_spans()[0]
    assert "input.value" not in attrs(span)
    assert "output.value" not in attrs(span)
    assert list(attrs(span)["hiro.tags"]) == ["kept"]
    assert span.status.description is None
    event = dict(span.events[0].attributes or {})
    assert event["exception.type"] == "ValueError"
    assert "exception.message" not in event
    assert "exception.stacktrace" not in event


def test_named_fields_are_replaced_in_attributes_and_inside_json(
    exported: InMemorySpanExporter,
) -> None:
    observe.init(api_key=RUNTIME_KEY, base_url=BASE_URL, anonymize_fields=["Email", "token"])

    with step(
        "s",
        input={"email": EMAIL, "nested": [{"token": "t1", "keep": 1}]},
        metadata={"email": EMAIL, "plan": "pro"},
    ):
        observe.update_current_step(output="plain text stays")

    found = attrs(exported.get_finished_spans()[0])
    assert EMAIL not in json.dumps(found)
    assert json.loads(found["input.value"]) == {
        "email": "[redacted]",
        "nested": [{"token": "[redacted]", "keep": 1}],
    }
    assert json.loads(found["hiro.metadata"]) == {"email": "[redacted]", "plan": "pro"}
    assert found["output.value"] == "plain text stays"


def test_a_field_matches_the_last_segment_of_an_attribute_key() -> None:
    from hiro_ai.observe._config import AnonymizerRules
    from hiro_ai.observe._processor import anonymized_attributes

    rules = AnonymizerRules(fields=frozenset({"email"}))
    kept = anonymized_attributes({"hiro.metadata.email": EMAIL, "user.id": "u"}, rules)
    assert kept == {"hiro.metadata.email": "[redacted]", "user.id": "u"}


def test_the_hook_sees_every_attribute_and_can_drop_one(exported: InMemorySpanExporter) -> None:
    def hook(key: str, value: Any) -> Any:
        if key == "input.value":
            return None
        return value.replace("secret", "***") if isinstance(value, str) else value

    observe.init(api_key=RUNTIME_KEY, base_url=BASE_URL, anonymize=hook)
    with step("s", input="gone", output="a secret b"):
        pass

    found = attrs(exported.get_finished_spans()[0])
    assert "input.value" not in found
    assert found["output.value"] == "a *** b"


def test_a_failing_hook_redacts_rather_than_leaks(
    exported: InMemorySpanExporter, caplog: pytest.LogCaptureFixture
) -> None:
    def hook(key: str, value: Any) -> Any:
        raise RuntimeError(value)

    observe.init(api_key=RUNTIME_KEY, base_url=BASE_URL, anonymize=hook)
    with step("s", input=EMAIL):
        pass

    assert attrs(exported.get_finished_spans()[0])["input.value"] == "[redacted]"
    assert EMAIL not in caplog.text


def test_the_hook_scrubs_the_status_text(exported: InMemorySpanExporter) -> None:
    observe.init(
        api_key=RUNTIME_KEY,
        base_url=BASE_URL,
        anonymize=lambda key, value: value.replace(EMAIL, "x") if isinstance(value, str) else value,
    )
    with pytest.raises(ValueError), step("s"):
        raise ValueError(EMAIL)

    span = exported.get_finished_spans()[0]
    assert EMAIL not in (span.status.description or "")
    assert EMAIL not in str(dict(span.events[0].attributes or {}))


class _Failing(SpanExporter):
    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        return SpanExportResult.FAILURE

    def shutdown(self) -> None:
        return None


def test_flush_reports_spans_a_failing_exporter_dropped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(observe, "_exporter", lambda settings: _Failing())
    monkeypatch.setattr(observe, "_span_processor", lambda exporter: SimpleSpanProcessor(exporter))
    observe.init(api_key=RUNTIME_KEY, base_url=BASE_URL)

    with step("a"), step("b"):
        pass
    report = observe.flush()

    assert report == FlushReport(exported=0, dropped=2)
    assert not report
    assert observe.flush() == FlushReport()


def test_flush_counts_what_was_exported(exported: InMemorySpanExporter) -> None:
    observe.init(api_key=RUNTIME_KEY, base_url=BASE_URL)
    with step("a"):
        pass

    report = observe.flush()
    assert report == FlushReport(exported=1, dropped=0)
    assert report


def test_a_span_lost_before_the_exporter_counts_as_dropped() -> None:
    counts = ExportCounts()
    counts.handed_off()
    counts.handed_off()
    counts.settled(1, ok=True)

    report = counts.report(handed_before_flush=counts.pending(), timed_out=False)
    assert report == FlushReport(exported=1, dropped=1)


def test_a_timed_out_flush_does_not_guess_at_losses() -> None:
    counts = ExportCounts()
    counts.handed_off()

    report = counts.report(handed_before_flush=counts.pending(), timed_out=True)
    assert report == FlushReport(exported=0, dropped=0, timed_out=True)
    assert not report


def test_partial_success_is_read_from_json_and_protobuf() -> None:
    body = json.dumps({"partialSuccess": {"rejectedSpans": 2, "errorMessage": "bad"}}).encode()
    assert partial_success_of(body, "application/json") == (2, "bad")
    assert partial_success_of(b"", "application/json") == (0, None)

    from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import (
        ExportTracePartialSuccess,
        ExportTraceServiceResponse,
    )

    reply = ExportTraceServiceResponse(
        partial_success=ExportTracePartialSuccess(rejected_spans=3, error_message="why")
    )
    assert partial_success_of(reply.SerializeToString(), "application/x-protobuf") == (3, "why")


class _PartialCollector(BaseHTTPRequestHandler):
    body: ClassVar[bytes] = json.dumps(
        {"partialSuccess": {"rejectedSpans": 1, "errorMessage": "span too old"}}
    ).encode()

    def do_POST(self) -> None:
        self.rfile.read(int(self.headers.get("content-length", "0")))
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(self.body)))
        self.end_headers()
        self.wfile.write(self.body)

    def log_message(self, *args: Any) -> None:
        return None


@pytest.fixture
def partial_collector() -> Iterator[str]:
    server = ThreadingHTTPServer(("127.0.0.1", 0), _PartialCollector)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()
    thread.join()


def test_flush_surfaces_a_real_partial_success_response(
    partial_collector: str, caplog: pytest.LogCaptureFixture
) -> None:
    observe.init(api_key=RUNTIME_KEY, base_url=partial_collector)
    with step("a"), step("b"):
        pass

    report = observe.flush()

    assert report.exported == 1
    assert report.dropped == 1
    assert report.rejection == "span too old"
    assert "span too old" in caplog.text
    assert RUNTIME_KEY not in caplog.text


def test_a_span_that_cannot_be_prepared_is_dropped_and_counted(
    monkeypatch: pytest.MonkeyPatch, exported: InMemorySpanExporter
) -> None:
    from hiro_ai.observe import _processor

    def broken(span: ReadableSpan, rules: Any) -> ReadableSpan:
        raise RuntimeError("no")

    monkeypatch.setattr(_processor, "anonymize_span", broken)
    observe.init(api_key=RUNTIME_KEY, base_url=BASE_URL, anonymize_fields=["x"])
    with step("s"):
        pass

    assert exported.get_finished_spans() == ()
    assert observe.flush().dropped == 1
