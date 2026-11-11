"""The healthcheck's smoke span goes through the real observe path."""

from __future__ import annotations

from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from hiro_ai.healthcheck_cli.smoke import send_smoke_span
from observe.support import BASE_URL, RUNTIME_KEY


def test_one_run_with_one_tagged_step_is_exported(exported: InMemorySpanExporter) -> None:
    result = send_smoke_span(RUNTIME_KEY, BASE_URL)

    assert result.ok, result.detail
    spans = {span.name: dict(span.attributes or {}) for span in exported.get_finished_spans()}
    assert set(spans) == {"hiro healthcheck", "smoke"}
    assert spans["hiro healthcheck"]["hiro.trace"] is True
    assert list(spans["smoke"]["hiro.tags"]) == ["healthcheck"]


def test_a_rejected_export_is_reported_with_its_reason(
    exported: InMemorySpanExporter, monkeypatch
) -> None:
    from hiro_ai import observe

    real = observe.flush

    def rejecting(timeout_millis: int = 5000) -> observe.FlushReport:
        real(timeout_millis)
        return observe.FlushReport(exported=0, dropped=1, rejection="no agent")

    monkeypatch.setattr(observe, "flush", rejecting)
    result = send_smoke_span(RUNTIME_KEY, BASE_URL)

    assert not result.ok and "no agent" in result.detail
