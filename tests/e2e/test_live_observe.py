"""The phase 1 gate: a connected agent's traces reach the console shape on a live stack.

Two ways in are checked. ``observe.init()`` plus one OpenAI call, with the key read from a
``.env`` file in the working directory as the installer writes it. And the LangSmith drop-in:
an OTLP protobuf export to ``/v1/otel/v1/traces`` that authenticates with ``x-api-key``.

The OpenAI call is answered by a mock transport, so no model provider is needed. The trace
export is not mocked and reaches the live stack. Skipped unless ``HIRO_E2E_BASE_URL`` and
``HIRO_API_KEY`` are both set.
"""

from __future__ import annotations

import logging
import os
import time
import uuid
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx
import httpx2
import pytest
from openai import OpenAI
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest
from opentelemetry.proto.common.v1.common_pb2 import AnyValue, KeyValue

from e2e.live_support import API_KEY, BASE_URL, LIVE, SKIP_REASON
from hiro_ai import Client, observe
from hiro_ai.constants import API_BASE_ENV
from hiro_ai.observe._config import ENV_FILE_NAME, LOCAL_HOSTS, OBSERVE_KEY_ENV, PLAIN_SCHEME

pytestmark = pytest.mark.skipif(not LIVE, reason=SKIP_REASON)

OPENAI_BASE = "https://openai.test/v1"
MODEL = "gpt-4o-mini"
REPLY = "It ships tomorrow."
COMPLETION: dict[str, Any] = {
    "id": "c1",
    "object": "chat.completion",
    "created": 1,
    "model": MODEL,
    "choices": [
        {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": REPLY}}
    ],
    "usage": {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18},
}
SESSION_ID = "c_gate"
USER_ID = "u_gate"
LANGSMITH_SESSION_ID = "c_langsmith"
OTEL_ALIAS_PATH = "/v1/otel/v1/traces"
PROTOBUF = "application/x-protobuf"
PLAIN_HTTP_MARKER = "over plain http"
POLL_SECONDS = 30
POLL_INTERVAL_SECONDS = 1.0
NANOS_PER_SECOND = 1_000_000_000


@pytest.fixture
def workspace_client() -> Client:
    return Client(api_key=API_KEY, base_url=BASE_URL)


@pytest.fixture
def connected_agent(workspace_client: Client) -> Iterator[dict[str, Any]]:
    agent: dict[str, Any] = workspace_client.agents.create(
        {"name": f"Observe gate {uuid.uuid4().hex[:8]}", "kind": "connected"}
    )
    try:
        yield agent
    finally:
        workspace_client.agent(agent["id"]).delete()


@pytest.fixture
def runtime_key(workspace_client: Client, connected_agent: dict[str, Any]) -> str:
    return str(workspace_client.agent(connected_agent["id"]).keys.create({"name": "gate"})["key"])


@pytest.fixture
def clean_observe() -> Iterator[None]:
    observe._reset_for_tests()
    yield
    observe._reset_for_tests()


def _eventually[T](read: Callable[[], T], done: Callable[[T], bool]) -> T:
    deadline = time.monotonic() + POLL_SECONDS
    value = read()
    while not done(value) and time.monotonic() < deadline:
        time.sleep(POLL_INTERVAL_SECONDS)
        value = read()
    return value


def _check_states(runtime: Client, agent_id: str) -> dict[str, str]:
    status = runtime.raw.get(f"/v1/agents/{agent_id}/observe/status")
    return {check["key"]: check["state"] for check in status["checks"]}


def _runs(runtime: Client, agent_id: str) -> list[dict[str, Any]]:
    return list(runtime.raw.get(f"/v1/agents/{agent_id}/runs")["items"])


def _plain_http_to_a_remote_host(base: str) -> bool:
    parts = urlsplit(base)
    return parts.scheme == PLAIN_SCHEME and parts.hostname not in LOCAL_HOSTS


def _mocked_openai() -> OpenAI:
    transport = httpx2.MockTransport(lambda request: httpx2.Response(200, json=COMPLETION))
    return OpenAI(
        api_key="sk-test", base_url=OPENAI_BASE, http_client=httpx2.Client(transport=transport)
    )


def test_a_traced_openai_call_passes_the_checklist(
    connected_agent: dict[str, Any],
    runtime_key: str,
    clean_observe: None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.delenv(OBSERVE_KEY_ENV, raising=False)
    monkeypatch.delenv(API_BASE_ENV, raising=False)
    (tmp_path / ENV_FILE_NAME).write_text(
        f"{OBSERVE_KEY_ENV}={runtime_key}\n{API_BASE_ENV}={BASE_URL}\n", encoding="utf-8"
    )
    monkeypatch.chdir(tmp_path)
    caplog.set_level(logging.WARNING, logger="hiro_ai.observe")

    assert observe.init()
    assert OBSERVE_KEY_ENV not in os.environ
    warned = any(PLAIN_HTTP_MARKER in record.getMessage() for record in caplog.records)
    assert warned is _plain_http_to_a_remote_host(BASE_URL)
    key_logged = runtime_key in caplog.text
    assert not key_logged

    with observe.trace(session_id=SESSION_ID, user_id=USER_ID):
        _mocked_openai().chat.completions.create(
            model=MODEL, messages=[{"role": "user", "content": "Where is my order?"}]
        )
    assert observe.flush()

    runtime = Client(api_key=runtime_key, base_url=BASE_URL)
    agent_id = connected_agent["id"]
    states = _eventually(
        lambda: _check_states(runtime, agent_id),
        lambda found: found.get("trace_received") == "pass",
    )

    assert states["trace_received"] == "pass"
    assert states["model_captured"] == "pass"
    assert states["io_captured"] == "pass"
    assert states["sessions_grouped"] == "pass"
    assert states["users_identified"] == "pass"
    assert states["cost_computed"] in {"pass", "warn"}


def _string(key: str, value: str) -> KeyValue:
    return KeyValue(key=key, value=AnyValue(string_value=value))


def _integer(key: str, value: int) -> KeyValue:
    return KeyValue(key=key, value=AnyValue(int_value=value))


def _langsmith_export() -> bytes:
    """One llm span shaped like the langsmith 0.14.x OTel exporter's output."""
    request = ExportTraceServiceRequest()
    scope_spans = request.resource_spans.add().scope_spans.add()
    scope_spans.scope.name = "langsmith"
    span = scope_spans.spans.add()
    span.trace_id = os.urandom(16)
    span.span_id = os.urandom(8)
    span.name = "ChatOpenAI"
    start = time.time_ns()
    span.start_time_unix_nano = start
    span.end_time_unix_nano = start + NANOS_PER_SECOND
    span.attributes.extend(
        [
            _string("langsmith.span.kind", "llm"),
            _string("langsmith.trace.name", "ChatOpenAI"),
            _string("langsmith.metadata.session_id", LANGSMITH_SESSION_ID),
            _string("gen_ai.system", "openai"),
            _string("gen_ai.request.model", MODEL),
            _integer("gen_ai.usage.input_tokens", 11),
            _integer("gen_ai.usage.output_tokens", 7),
        ]
    )
    return bytes(request.SerializeToString())


def test_a_langsmith_otel_export_with_x_api_key_lands_as_a_run(
    connected_agent: dict[str, Any], runtime_key: str
) -> None:
    sent = httpx.post(
        f"{BASE_URL}{OTEL_ALIAS_PATH}",
        content=_langsmith_export(),
        headers={"x-api-key": runtime_key, "content-type": PROTOBUF},
    )
    assert sent.status_code == 200, sent.status_code

    runtime = Client(api_key=runtime_key, base_url=BASE_URL)
    agent_id = connected_agent["id"]
    runs = _eventually(lambda: _runs(runtime, agent_id), bool)

    assert len(runs) == 1, runs
    assert runs[0]["source"] == "otlp"
    assert runs[0]["session_ref"] == LANGSMITH_SESSION_ID
