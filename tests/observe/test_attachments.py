"""Attachments reach the route P04 shipped, off the app's thread, and fail quietly."""

from __future__ import annotations

from email.parser import BytesParser
from email.policy import HTTP
from pathlib import Path
from typing import Any

import httpx
import pytest
import respx
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from hiro_ai import observe
from hiro_ai.observe import Client, step
from hiro_ai.observe._attachments import MAX_ATTACHMENT_BYTES
from observe.support import BASE_URL, RUNTIME_KEY

ROUTE = f"{BASE_URL}/v1/otlp/v1/attachments"
PNG = b"\x89PNG\r\n\x1a\nbytes"


def _form(request: httpx.Request) -> dict[str, Any]:
    head = b"content-type: " + request.headers["content-type"].encode() + b"\r\n\r\n"
    message = BytesParser(policy=HTTP).parsebytes(head + request.content)
    parts: dict[str, Any] = {}
    for part in message.iter_parts():
        name = part.get_param("name", header="content-disposition")
        parts[name] = part
    return parts


def _text(part: Any) -> str:
    return bytes(part.get_payload(decode=True)).decode()


@respx.mock
def test_attach_uploads_against_the_current_step(exported: InMemorySpanExporter) -> None:
    route = respx.post(ROUTE).mock(return_value=httpx.Response(201, json={}))
    observe.init(api_key=RUNTIME_KEY, base_url=BASE_URL)

    with step("s") as span:
        assert observe.attach(PNG, name="shot.png", mime="image/png", agent_id="a-1") is True
    observe.flush()

    request = route.calls[0].request
    parts = _form(request)
    context = span.get_span_context()
    assert request.headers["authorization"] == f"Bearer {RUNTIME_KEY}"
    assert _text(parts["trace_id"]) == format(context.trace_id, "032x")
    assert _text(parts["span_id"]) == format(context.span_id, "016x")
    assert _text(parts["name"]) == "shot.png"
    assert _text(parts["agent_id"]) == "a-1"
    assert parts["file"].get_content_type() == "image/png"
    assert bytes(parts["file"].get_payload(decode=True)) == PNG


@respx.mock
def test_a_file_path_is_read_and_its_type_guessed(
    exported: InMemorySpanExporter, tmp_path: Path
) -> None:
    route = respx.post(ROUTE).mock(return_value=httpx.Response(201, json={}))
    observe.init(api_key=RUNTIME_KEY, base_url=BASE_URL)
    path = tmp_path / "report.pdf"
    path.write_bytes(b"%PDF")

    with step("s"):
        observe.attach(path)
    observe.flush()

    parts = _form(route.calls[0].request)
    assert _text(parts["name"]) == "report.pdf"
    assert parts["file"].get_content_type() == "application/pdf"


@respx.mock
def test_text_defaults_to_text_plain(exported: InMemorySpanExporter) -> None:
    route = respx.post(ROUTE).mock(return_value=httpx.Response(201, json={}))
    observe.init(api_key=RUNTIME_KEY, base_url=BASE_URL)

    with step("s"):
        observe.attach("some text")
    observe.flush()

    assert _form(route.calls[0].request)["file"].get_content_type() == "text/plain"


@respx.mock
def test_a_manual_step_can_attach(exported: InMemorySpanExporter) -> None:
    route = respx.post(ROUTE).mock(return_value=httpx.Response(201, json={}))
    observe.init(api_key=RUNTIME_KEY, base_url=BASE_URL)

    run = Client().run("job")
    assert run.attach(PNG, mime="image/png") is True
    run.end()
    observe.flush()

    assert _text(_form(route.calls[0].request)["span_id"]) == run.span_id


@respx.mock
def test_capture_off_sends_no_attachment(exported: InMemorySpanExporter) -> None:
    route = respx.post(ROUTE).mock(return_value=httpx.Response(201, json={}))
    observe.init(api_key=RUNTIME_KEY, base_url=BASE_URL, capture_content=False)

    with step("s"):
        assert observe.attach(PNG, mime="image/png") is False
    observe.flush()

    assert route.call_count == 0


def test_attach_outside_a_step_warns(
    exported: InMemorySpanExporter, caplog: pytest.LogCaptureFixture
) -> None:
    observe.init(api_key=RUNTIME_KEY, base_url=BASE_URL)
    assert observe.attach(PNG, mime="image/png") is False
    assert "outside any step" in caplog.text


def test_an_oversize_empty_or_missing_attachment_is_skipped(
    exported: InMemorySpanExporter, tmp_path: Path
) -> None:
    observe.init(api_key=RUNTIME_KEY, base_url=BASE_URL)
    with step("s"):
        assert observe.attach(b"x" * (MAX_ATTACHMENT_BYTES + 1)) is False
        assert observe.attach(b"") is False
        assert observe.attach(tmp_path / "missing.png") is False


@respx.mock
def test_a_refused_upload_warns_and_never_raises(
    exported: InMemorySpanExporter, caplog: pytest.LogCaptureFixture
) -> None:
    respx.post(ROUTE).mock(return_value=httpx.Response(415, json={}))
    observe.init(api_key=RUNTIME_KEY, base_url=BASE_URL)

    with step("s"):
        assert observe.attach(PNG, mime="image/png") is True
    observe.flush()

    assert "415" in caplog.text
    assert RUNTIME_KEY not in caplog.text


@respx.mock
def test_a_network_error_warns_and_never_raises(
    exported: InMemorySpanExporter, caplog: pytest.LogCaptureFixture
) -> None:
    respx.post(ROUTE).mock(side_effect=httpx.ConnectError("down"))
    observe.init(api_key=RUNTIME_KEY, base_url=BASE_URL)

    with step("s"):
        observe.attach(PNG, mime="image/png")
    assert observe.flush().ok

    assert "ConnectError" in caplog.text
