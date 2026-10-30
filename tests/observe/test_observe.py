"""hiro_ai.observe: never breaks the app, groups turns, exports only GenAI spans."""

from __future__ import annotations

import gzip
import json
import logging
import os
import subprocess
import sys
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import httpx2
import pytest
from openai import OpenAI
from opentelemetry import trace as otel_trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from hiro_ai import observe
from hiro_ai.observe._config import read_env_file, resolve_settings
from hiro_ai.observe._processor import HiroSpanProcessor

OPENAI_BASE = "https://openai.test/v1"
RUNTIME_KEY = "hiro_sk_runtime_7f3c9e1d5b2a4680"
SECRET = "zebra-quartz"
COMPLETION: dict[str, Any] = {
    "id": "c1",
    "object": "chat.completion",
    "created": 1,
    "model": "gpt-4o-mini-2024-07-18",
    "choices": [
        {
            "index": 0,
            "finish_reason": "stop",
            "message": {"role": "assistant", "content": "It ships tomorrow."},
        }
    ],
    "usage": {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18},
}
SECRET_COMPLETION: dict[str, Any] = {
    **COMPLETION,
    "choices": [
        {
            "index": 0,
            "finish_reason": "tool_calls",
            "message": {
                "role": "assistant",
                "content": f"reply {SECRET}",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": "lookup_order",
                            "arguments": json.dumps({"order": f"arg {SECRET}"}),
                        },
                    }
                ],
            },
        }
    ],
}
SECRET_MESSAGES: list[Any] = [
    {"role": "system", "content": f"system {SECRET}"},
    {"role": "user", "content": f"prompt {SECRET}"},
    {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": "call_0",
                "type": "function",
                "function": {"name": "lookup_order", "arguments": f'{{"q": "{SECRET}"}}'},
            }
        ],
    },
    {"role": "tool", "tool_call_id": "call_0", "content": f"tool result {SECRET}"},
]


def fake_openai(body: dict[str, Any]) -> OpenAI:
    """An OpenAI client whose transport answers every chat call with ``body``."""
    transport = httpx2.MockTransport(lambda request: httpx2.Response(200, json=body))
    return OpenAI(
        api_key="sk-test", base_url=OPENAI_BASE, http_client=httpx2.Client(transport=transport)
    )


def llm_span(memory: InMemorySpanExporter) -> ReadableSpan:
    return next(
        span
        for span in memory.get_finished_spans()
        if (span.attributes or {}).get("openinference.span.kind") == "LLM"
    )


def every_exported_value(spans: tuple[ReadableSpan, ...]) -> list[str]:
    values: list[str] = []
    for span in spans:
        values.append(span.name)
        values.extend(f"{key}={value}" for key, value in (span.attributes or {}).items())
        values.extend(f"{key}={value}" for key, value in span.resource.attributes.items())
        for event in span.events:
            values.append(event.name)
            values.extend(f"{key}={value}" for key, value in (event.attributes or {}).items())
    return values


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[None]:
    monkeypatch.delenv("HIRO_OBSERVE_KEY", raising=False)
    monkeypatch.delenv("HIRO_API_BASE", raising=False)
    monkeypatch.chdir(tmp_path)
    observe._reset_for_tests()
    yield
    observe._reset_for_tests()


@pytest.fixture
def exported(monkeypatch: pytest.MonkeyPatch) -> InMemorySpanExporter:
    """A provider whose Hiro processor feeds an in-memory exporter instead of the network."""
    memory = InMemorySpanExporter()
    monkeypatch.setattr(observe, "_exporter", lambda settings: memory)
    monkeypatch.setattr(observe, "_span_processor", lambda exporter: SimpleSpanProcessor(exporter))
    return memory


def test_init_without_a_key_is_a_quiet_no_op(caplog: pytest.LogCaptureFixture, tmp_path: Path):
    assert observe.init() is False
    with observe.trace(session_id="c_1") as span:
        assert span is None
    assert "HIRO_OBSERVE_KEY" in caplog.text
    assert "Run `hiro-wizard`" in caplog.text
    assert str(tmp_path) in caplog.text


def test_a_chat_call_inside_trace_is_exported_with_its_grouping(exported: InMemorySpanExporter):
    assert observe.init(api_key=RUNTIME_KEY, base_url="https://api.test") is True
    with observe.trace(session_id="c_81", user_id="u_42"):
        fake_openai(COMPLETION).chat.completions.create(
            model="gpt-4o-mini", messages=[{"role": "user", "content": "Where is my order?"}]
        )
    observe.flush()

    spans = {span.name: span for span in exported.get_finished_spans()}
    assert (spans["hiro.trace"].attributes or {})["session.id"] == "c_81"
    chat = llm_span(exported).attributes or {}
    assert chat["session.id"] == "c_81"
    assert chat["user.id"] == "u_42"
    assert chat["llm.input_messages.0.message.content"] == "Where is my order?"
    assert chat["llm.output_messages.0.message.content"] == "It ships tomorrow."


def test_capture_content_false_keeps_every_message_out(exported: InMemorySpanExporter):
    assert observe.init(api_key=RUNTIME_KEY, base_url="https://api.test", capture_content=False)
    with observe.trace(session_id="c_2"):
        fake_openai(SECRET_COMPLETION).chat.completions.create(
            model="gpt-4o-mini", messages=SECRET_MESSAGES
        )
    observe.flush()

    spans = exported.get_finished_spans()
    assert not [value for value in every_exported_value(spans) if SECRET in value]
    chat = llm_span(exported).attributes or {}
    assert chat["llm.token_count.prompt"] == 11
    assert chat["llm.model_name"] == "gpt-4o-mini-2024-07-18"


def test_capture_content_true_keeps_the_same_messages(exported: InMemorySpanExporter):
    assert observe.init(api_key=RUNTIME_KEY, base_url="https://api.test")
    fake_openai(SECRET_COMPLETION).chat.completions.create(
        model="gpt-4o-mini", messages=SECRET_MESSAGES
    )
    observe.flush()

    leaked = [
        value for value in every_exported_value(exported.get_finished_spans()) if SECRET in value
    ]
    assert any("llm.input_messages.1.message.content" in value for value in leaked)
    assert any("llm.output_messages.0.message.content" in value for value in leaked)


def test_the_processor_strips_content_attributes_when_capture_is_off():
    memory = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(
        HiroSpanProcessor(SimpleSpanProcessor(memory), capture_content=False)
    )
    content = {
        "input.value": SECRET,
        "output.value": SECRET,
        "llm.input_messages.0.message.content": SECRET,
        "llm.output_messages.0.message.tool_calls.0.tool_call.function.arguments": SECRET,
        "gen_ai.prompt": SECRET,
        "gen_ai.prompt.0.content": SECRET,
        "gen_ai.completion.0.content": SECRET,
        "gen_ai.input.messages": SECRET,
        "gen_ai.output.messages": SECRET,
    }
    kept = {"gen_ai.request.model": "gpt-4o-mini", "gen_ai.usage.input_tokens": 3}

    with provider.get_tracer("some.genai.lib").start_as_current_span(
        "chat", attributes={**content, **kept}
    ) as span:
        span.add_event("gen_ai.choice", attributes={"gen_ai.completion": SECRET, "index": 0})

    (exported,) = memory.get_finished_spans()
    assert dict(exported.attributes or {}) == kept
    assert dict(exported.events[0].attributes or {}) == {"index": 0}


def test_capture_off_marks_every_exported_span_with_a_non_content_fact(
    exported: InMemorySpanExporter,
):
    assert observe.init(api_key=RUNTIME_KEY, base_url="https://api.test", capture_content=False)
    with observe.trace(session_id="c_3"):
        fake_openai(COMPLETION).chat.completions.create(
            model="gpt-4o-mini", messages=[{"role": "user", "content": "hi"}]
        )
    observe.flush()

    spans = exported.get_finished_spans()
    assert spans
    assert all(span.resource.attributes.get("hiro.capture_content") is False for span in spans)


def test_capture_on_adds_no_capture_fact(exported: InMemorySpanExporter):
    assert observe.init(api_key=RUNTIME_KEY, base_url="https://api.test")
    with observe.trace(session_id="c_4"):
        pass
    observe.flush()

    (span,) = exported.get_finished_spans()
    assert "hiro.capture_content" not in span.resource.attributes


def test_capture_off_marks_spans_on_a_provider_the_app_already_had(
    exported: InMemorySpanExporter, monkeypatch: pytest.MonkeyPatch
):
    existing = TracerProvider(resource=Resource.create({"service.name": "checkout"}))
    monkeypatch.setattr(otel_trace, "get_tracer_provider", lambda: existing)
    monkeypatch.setattr(otel_trace, "set_tracer_provider", lambda provider: None)

    assert observe.init(api_key=RUNTIME_KEY, base_url="https://api.test", capture_content=False)
    with observe.trace(name="joined"):
        pass

    (span,) = exported.get_finished_spans()
    assert span.resource.attributes.get("hiro.capture_content") is False
    assert span.resource.attributes.get("service.name") == "checkout"


def test_the_processor_drops_non_genai_spans():
    memory = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(HiroSpanProcessor(SimpleSpanProcessor(memory)))
    tracer = provider.get_tracer("my.app")

    with tracer.start_as_current_span("GET /health"):
        pass
    with tracer.start_as_current_span("hiro.trace", attributes={"hiro.trace": True}):
        pass

    assert [span.name for span in memory.get_finished_spans()] == ["hiro.trace"]


def test_init_joins_an_existing_provider(
    exported: InMemorySpanExporter, monkeypatch: pytest.MonkeyPatch
):
    existing = TracerProvider()
    replaced: list[object] = []
    monkeypatch.setattr(otel_trace, "get_tracer_provider", lambda: existing)
    monkeypatch.setattr(otel_trace, "set_tracer_provider", replaced.append)

    assert observe.init(api_key=RUNTIME_KEY, base_url="https://api.test") is True
    assert replaced == []
    with observe.trace(name="joined"):
        pass
    assert [span.name for span in exported.get_finished_spans()] == ["joined"]


def test_calling_init_twice_keeps_one_processor(exported: InMemorySpanExporter):
    assert observe.init(api_key=RUNTIME_KEY, base_url="https://api.test") is True
    assert observe.init(api_key=RUNTIME_KEY, base_url="https://api.test") is True
    with observe.trace(name="once"):
        pass
    assert [span.name for span in exported.get_finished_spans()] == ["once"]


def test_trace_is_also_a_decorator(exported: InMemorySpanExporter):
    observe.init(api_key=RUNTIME_KEY, base_url="https://api.test")

    @observe.trace(name="triage", session_id="c_9")
    def triage() -> str:
        return "done"

    assert triage() == "done"
    observe.flush()
    assert any(span.name == "triage" for span in exported.get_finished_spans())


def test_init_never_raises_into_the_app(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    def broken(settings: object) -> None:
        raise RuntimeError(RUNTIME_KEY)

    monkeypatch.setattr(observe, "_exporter", broken)

    assert observe.init(api_key=RUNTIME_KEY, base_url="https://api.test") is False
    assert "RuntimeError" in caplog.text
    assert RUNTIME_KEY not in caplog.text
    with observe.trace() as span:
        assert span is None
    assert observe.flush() is True


def test_init_without_the_observe_extra_warns_instead_of_raising(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    monkeypatch.setitem(sys.modules, "opentelemetry.sdk.trace", None)

    assert observe.init(api_key=RUNTIME_KEY, base_url="https://api.test") is False
    assert "hiro-ai[observe]" in caplog.text


def test_environ_key_wins_over_dotenv(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    (tmp_path / ".env").write_text("HIRO_OBSERVE_KEY=from_file\nHIRO_API_BASE=https://file.test\n")
    monkeypatch.setenv("HIRO_OBSERVE_KEY", "from_environ")
    monkeypatch.setenv("HIRO_API_BASE", "https://environ.test")

    settings = resolve_settings(
        os.environ,
        api_key=None,
        base_url=None,
        service_name=None,
        capture_content=True,
        env_file=tmp_path / ".env",
    )

    assert settings is not None
    assert settings.api_key == "from_environ"
    assert settings.endpoint == "https://environ.test/v1/otlp/v1/traces"


def test_an_argument_wins_over_environ(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    monkeypatch.setenv("HIRO_OBSERVE_KEY", "from_environ")

    settings = resolve_settings(
        os.environ,
        api_key="from_argument",
        base_url="https://arg.test/",
        service_name=None,
        capture_content=True,
        env_file=tmp_path / ".env",
    )

    assert settings is not None
    assert settings.api_key == "from_argument"
    assert settings.endpoint == "https://arg.test/v1/otlp/v1/traces"


def test_a_key_only_in_dotenv_turns_tracing_on(
    exported: InMemorySpanExporter, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    (tmp_path / ".env").write_text(
        "# written by hiro-wizard\n"
        f'export HIRO_OBSERVE_KEY="{RUNTIME_KEY}"\n'
        "HIRO_API_BASE='https://eu.api.test'  # region\n"
    )
    seen: list[Any] = []
    monkeypatch.setattr(observe, "_exporter", lambda settings: seen.append(settings) or exported)

    assert observe.init() is True
    assert seen[0].api_key == RUNTIME_KEY
    assert seen[0].endpoint == "https://eu.api.test/v1/otlp/v1/traces"


def test_other_dotenv_variables_are_not_exported(tmp_path: Path):
    (tmp_path / ".env").write_text(
        f"HIRO_OBSERVE_KEY={RUNTIME_KEY}\nHIRO_API_BASE=https://api.test\n"
        "OPENAI_API_KEY=sk-live\nDATABASE_URL=postgres://x\n"
    )
    before = dict(os.environ)

    assert observe.init() is True
    assert dict(os.environ) == before
    assert "OPENAI_API_KEY" not in os.environ
    assert "HIRO_OBSERVE_KEY" not in os.environ


def test_a_key_without_a_host_stays_off_and_sends_nothing(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, exported: InMemorySpanExporter
):
    (tmp_path / ".env").write_text(f"HIRO_OBSERVE_KEY={RUNTIME_KEY}\n")

    assert observe.init() is False
    assert "HIRO_API_BASE" in caplog.text
    assert RUNTIME_KEY not in caplog.text


def test_an_unreadable_dotenv_does_not_raise(tmp_path: Path, caplog: pytest.LogCaptureFixture):
    (tmp_path / ".env").mkdir()

    assert observe.init() is False
    assert "Run `hiro-wizard`" in caplog.text


def test_undecodable_dotenv_does_not_raise(tmp_path: Path):
    (tmp_path / ".env").write_bytes(b"HIRO_OBSERVE_KEY=\xff\xfe\n")

    assert read_env_file(tmp_path / ".env") == {}


def test_the_dotenv_parser_reads_only_the_two_names(tmp_path: Path):
    (tmp_path / ".env").write_text(
        '\n# comment\nexport HIRO_API_BASE = "https://q.test" # note\n'
        "HIRO_OBSERVE_KEY=abc#def\nOTHER=1\nnot a line\n"
    )

    assert read_env_file(tmp_path / ".env") == {
        "HIRO_API_BASE": "https://q.test",
        "HIRO_OBSERVE_KEY": "abc#def",
    }


class _Collector(BaseHTTPRequestHandler):
    requests: list[tuple[dict[str, str], bytes]] = []

    def do_POST(self) -> None:
        body = self.rfile.read(int(self.headers.get("Content-Length", "0")))
        if self.headers.get("Content-Encoding") == "gzip":
            body = gzip.decompress(body)
        type(self).requests.append((dict(self.headers.items()), body))
        self.send_response(200)
        self.send_header("Content-Type", "application/x-protobuf")
        self.send_header("Content-Length", "0")
        self.end_headers()

    def log_message(self, format: str, *args: Any) -> None:
        return None


@pytest.fixture
def collector() -> Iterator[str]:
    _Collector.requests = []
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Collector)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


def test_the_key_travels_only_in_the_authorization_header(
    collector: str, caplog: pytest.LogCaptureFixture
):
    caplog.set_level(logging.DEBUG)

    assert observe.init(api_key=RUNTIME_KEY, base_url=collector)
    with observe.trace(session_id="c_5", user_id="u_5"):
        fake_openai(COMPLETION).chat.completions.create(
            model="gpt-4o-mini", messages=[{"role": "user", "content": "hi"}]
        )
    assert observe.flush() is True

    assert _Collector.requests
    for headers, body in _Collector.requests:
        lowered = {name.lower(): value for name, value in headers.items()}
        assert lowered["authorization"] == f"Bearer {RUNTIME_KEY}"
        assert [name for name, value in lowered.items() if RUNTIME_KEY in value] == [
            "authorization"
        ]
        assert b"c_5" in body
        assert RUNTIME_KEY.encode() not in body
    assert RUNTIME_KEY not in caplog.text


def test_plain_http_to_a_remote_host_warns_without_the_key(
    exported: InMemorySpanExporter, caplog: pytest.LogCaptureFixture
):
    assert observe.init(api_key=RUNTIME_KEY, base_url="http://api.example.test") is True
    assert "api.example.test" in caplog.text
    assert "unencrypted" in caplog.text
    assert RUNTIME_KEY not in caplog.text


@pytest.mark.parametrize(
    "base_url",
    ["http://localhost:8000", "http://127.0.0.1:8000", "http://[::1]:8000", "https://api.test"],
)
def test_https_and_local_http_do_not_warn(
    exported: InMemorySpanExporter, caplog: pytest.LogCaptureFixture, base_url: str
):
    assert observe.init(api_key=RUNTIME_KEY, base_url=base_url) is True
    assert "unencrypted" not in caplog.text


@pytest.mark.parametrize(
    "base_url", ["file:///etc/hosts", "ftp://api.test", "not a url", "://", "https://"]
)
def test_an_unsupported_base_turns_tracing_off(
    exported: InMemorySpanExporter, caplog: pytest.LogCaptureFixture, base_url: str
):
    assert observe.init(api_key=RUNTIME_KEY, base_url=base_url) is False
    assert "not an http:// or https:// URL" in caplog.text
    assert RUNTIME_KEY not in caplog.text
    with observe.trace() as span:
        assert span is None


def test_the_exit_flush_is_registered_once(
    exported: InMemorySpanExporter, monkeypatch: pytest.MonkeyPatch
):
    registered: list[Any] = []
    monkeypatch.setattr(observe.atexit, "register", registered.append)

    assert observe.init(api_key=RUNTIME_KEY, base_url="https://api.test") is True
    assert observe.init(api_key=RUNTIME_KEY, base_url="https://api.test") is True

    assert registered == [observe._flush_at_exit]


def test_the_exit_flush_never_raises(monkeypatch: pytest.MonkeyPatch):
    def broken(timeout_millis: int = 5000) -> bool:
        raise RuntimeError("export failed")

    monkeypatch.setattr(observe, "flush", broken)

    observe._flush_at_exit()


EXIT_SCRIPT = """
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider

trace.set_tracer_provider(TracerProvider(shutdown_on_exit=False))

from hiro_ai import observe

assert observe.init()
with observe.trace(name="left-unflushed", session_id="c_exit"):
    pass
"""


def test_a_span_is_exported_when_the_process_exits_without_flush(collector: str, tmp_path: Path):
    environment = {
        **os.environ,
        "HIRO_OBSERVE_KEY": RUNTIME_KEY,
        "HIRO_API_BASE": collector,
    }
    script = tmp_path / "app.py"
    script.write_text(EXIT_SCRIPT)

    finished = subprocess.run(
        [sys.executable, str(script)],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        timeout=60,
        check=False,
    )

    assert finished.returncode == 0
    assert RUNTIME_KEY.encode() not in finished.stderr
    assert any(b"left-unflushed" in body for _, body in _Collector.requests)
