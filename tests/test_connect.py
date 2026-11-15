"""``hiro_ai.connect()``: served instructions, ETag polling, disk cache and code fallback."""

from __future__ import annotations

import json
import logging
import threading
from collections.abc import Callable
from pathlib import Path

import httpx
import pytest

import hiro_ai
from hiro_ai.connect._agent import ConnectedAgent
from hiro_ai.connect._cache import cache_path

AGENT = "agent_123"
BASE = "https://api.example.test"
ETAG_1 = 'W/"cfg:1"'
ETAG_2 = 'W/"cfg:2"'

Handler = Callable[[httpx.Request], httpx.Response]


def _served(version: int, text: str, etag: str) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "agent_id": AGENT,
            "version": version,
            "instructions": text,
            "variables": {"tone": "warm"},
            "gateway": {"enabled": False},
        },
        headers={"ETag": etag},
    )


def _agent(tmp_path: Path, handler: Handler, *, fallback: str = "From code.") -> ConnectedAgent:
    return ConnectedAgent(
        agent_id=AGENT,
        api_key="sk_test",
        base_url=BASE,
        fallback_instructions=fallback,
        poll_seconds=30,
        cache_dir=tmp_path,
        transport=httpx.MockTransport(handler),
        start_polling=False,
    )


def test_live_fetch_sets_instructions_and_version(tmp_path: Path) -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return _served(1, "Be kind.", ETAG_1)

    agent = _agent(tmp_path, handler)

    assert (agent.instructions, agent.version, agent.source) == ("Be kind.", 1, "live")
    assert agent.variables == {"tone": "warm"}
    assert seen[0].url.path == f"/v1/connected/{AGENT}/config"
    assert seen[0].headers["authorization"] == "Bearer sk_test"


def test_304_keeps_current_and_sends_the_etag(tmp_path: Path) -> None:
    responses = iter([_served(1, "Be kind.", ETAG_1), httpx.Response(304)])
    sent: list[str | None] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(request.headers.get("if-none-match"))
        return next(responses)

    agent = _agent(tmp_path, handler)
    changed = agent.refresh()

    assert changed is False
    assert sent == [None, ETAG_1]
    assert (agent.instructions, agent.version) == ("Be kind.", 1)


def test_a_new_version_is_picked_up_on_refresh(tmp_path: Path) -> None:
    responses = iter([_served(1, "v1", ETAG_1), _served(2, "v2", ETAG_2)])
    agent = _agent(tmp_path, lambda request: next(responses))

    assert agent.refresh() is True
    assert (agent.instructions, agent.version) == ("v2", 2)


def test_unreachable_on_start_uses_cache(tmp_path: Path) -> None:
    _agent(tmp_path, lambda request: _served(3, "Cached text.", ETAG_1)).close()

    def down(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("down", request=request)

    agent = _agent(tmp_path, down)

    assert (agent.instructions, agent.version, agent.source) == ("Cached text.", 3, "cache")


def test_404_uses_fallback_and_reports_it(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.WARNING, logger="hiro_ai.connect")

    agent = _agent(
        tmp_path,
        lambda request: httpx.Response(
            404, json={"error": {"code": "no_published_config", "message": "x"}}
        ),
    )
    agent.refresh()

    assert (agent.instructions, agent.version, agent.source) == ("From code.", None, "fallback")
    warnings = [r for r in caplog.records if "fallback" in r.getMessage()]
    assert len(warnings) == 1


def test_corrupt_cache_is_ignored(tmp_path: Path) -> None:
    cache_path(tmp_path, AGENT).write_text("{not json", encoding="utf-8")

    def down(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("down", request=request)

    agent = _agent(tmp_path, down)

    assert (agent.instructions, agent.source) == ("From code.", "fallback")


def test_cache_for_another_agent_is_ignored(tmp_path: Path) -> None:
    cache_path(tmp_path, AGENT).write_text(
        json.dumps(
            {
                "agent_id": "someone_else",
                "version": 9,
                "etag": "x",
                "instructions": "Not mine.",
                "variables": {},
                "fetched_at": "",
            }
        ),
        encoding="utf-8",
    )

    def down(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("down", request=request)

    agent = _agent(tmp_path, down)

    assert agent.instructions == "From code."


def test_cache_is_written_atomically_without_leftovers(tmp_path: Path) -> None:
    _agent(tmp_path, lambda request: _served(1, "Be kind.", ETAG_1))

    written = json.loads(cache_path(tmp_path, AGENT).read_text(encoding="utf-8"))

    assert (written["agent_id"], written["version"], written["etag"]) == (AGENT, 1, ETAG_1)
    assert sorted(p.name for p in tmp_path.iterdir()) == [f"{AGENT}.json"]


def test_background_poll_never_raises(tmp_path: Path) -> None:
    calls = threading.Event()
    responses = iter([_served(1, "v1", ETAG_1)])

    def handler(request: httpx.Request) -> httpx.Response:
        try:
            return next(responses)
        except StopIteration:
            calls.set()
            raise httpx.ConnectError("down", request=request) from None

    agent = ConnectedAgent(
        agent_id=AGENT,
        api_key="sk_test",
        base_url=BASE,
        fallback_instructions="",
        poll_seconds=1,
        cache_dir=tmp_path,
        transport=httpx.MockTransport(handler),
    )
    try:
        assert calls.wait(timeout=5)
        assert agent._thread is not None and agent._thread.is_alive()
        assert (agent.instructions, agent.version) == ("v1", 1)
    finally:
        agent.close()


def test_connect_reads_key_and_agent_from_the_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HIRO_OBSERVE_KEY", "sk_env")
    monkeypatch.setenv("HIRO_AGENT_ID", AGENT)
    monkeypatch.setenv("HIRO_API_BASE", BASE)
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return _served(1, "Be kind.", ETAG_1)

    with hiro_ai.connect(
        cache_dir=tmp_path, transport=httpx.MockTransport(handler), poll_seconds=60
    ) as agent:
        assert agent.instructions == "Be kind."
    assert seen[0].headers["authorization"] == "Bearer sk_env"


def test_connect_without_a_key_says_what_to_set(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("HIRO_OBSERVE_KEY", raising=False)
    monkeypatch.setenv("HIRO_AGENT_ID", AGENT)

    with pytest.raises(ValueError, match="HIRO_OBSERVE_KEY"):
        hiro_ai.connect()


def test_new_spans_carry_the_config_version(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from opentelemetry import trace
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    from hiro_ai.connect import CONFIG_VERSION_ATTR, _stamp_spans

    provider = TracerProvider()
    memory = InMemorySpanExporter()
    provider.add_span_processor(SimpleSpanProcessor(memory))
    monkeypatch.setattr(trace, "get_tracer_provider", lambda: provider)
    agent = _agent(tmp_path, lambda request: _served(4, "v4", ETAG_1))

    _stamp_spans(agent)
    with provider.get_tracer("t").start_as_current_span("llm"):
        pass

    assert memory.get_finished_spans()[0].attributes[CONFIG_VERSION_ATTR] == 4
