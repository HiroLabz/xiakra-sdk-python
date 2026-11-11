"""Each framework instruments when its package is present and is skipped otherwise."""

from __future__ import annotations

import importlib
import sys
import types
from typing import Any

import pytest
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from hiro_ai import observe
from hiro_ai.observe._integrations import INTEGRATIONS, instrument_frameworks, trace_config
from observe.support import BASE_URL, RUNTIME_KEY


class _Fake:
    instrumented: bool = False
    calls: list[dict[str, Any]] = []

    @property
    def is_instrumented_by_opentelemetry(self) -> bool:
        return type(self).instrumented

    def instrument(self, **kwargs: Any) -> None:
        type(self).instrumented = True
        type(self).calls.append(kwargs)

    def uninstrument(self) -> None:
        type(self).instrumented = False


def _install(monkeypatch: pytest.MonkeyPatch, module: str, attribute: str, cls: type) -> None:
    fake = types.ModuleType(module)
    setattr(fake, attribute, cls)
    monkeypatch.setitem(sys.modules, module, fake)


def test_a_present_package_is_instrumented_once(monkeypatch: pytest.MonkeyPatch) -> None:
    integration = INTEGRATIONS[0]

    class Fake(_Fake):
        calls: list[dict[str, Any]] = []
        instrumented = False

    _install(monkeypatch, integration.module, integration.attribute, Fake)
    provider = object()

    assert integration.name in instrument_frameworks(provider, True)
    assert integration.name in instrument_frameworks(provider, True)
    assert len(Fake.calls) == 1
    assert Fake.calls[0]["tracer_provider"] is provider


def test_capture_off_hides_content_in_the_instrumentor_config(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    integration = INTEGRATIONS[1]

    class Fake(_Fake):
        calls: list[dict[str, Any]] = []
        instrumented = False

    _install(monkeypatch, integration.module, integration.attribute, Fake)
    instrument_frameworks(object(), False)

    assert Fake.calls[0]["config"].hide_inputs is True
    assert trace_config(True).hide_inputs is False


def test_an_absent_package_is_skipped_quietly(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    for integration in INTEGRATIONS:
        monkeypatch.setitem(sys.modules, integration.module, None)
    monkeypatch.setitem(sys.modules, "pydantic_ai", None)

    assert instrument_frameworks(object(), True) == []
    assert caplog.text == ""


def test_one_failing_instrumentor_does_not_stop_the_others(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    first, second = INTEGRATIONS[2], INTEGRATIONS[3]

    class Broken(_Fake):
        instrumented = False

        def instrument(self, **kwargs: Any) -> None:
            raise RuntimeError("no")

    class Works(_Fake):
        calls: list[dict[str, Any]] = []
        instrumented = False

    for integration in INTEGRATIONS:
        monkeypatch.setitem(sys.modules, integration.module, None)
    monkeypatch.setitem(sys.modules, "pydantic_ai", None)
    _install(monkeypatch, first.module, first.attribute, Broken)
    _install(monkeypatch, second.module, second.attribute, Works)

    assert instrument_frameworks(object(), True) == [second.name]
    assert first.name in caplog.text


def test_init_turns_on_whatever_is_installed(
    monkeypatch: pytest.MonkeyPatch, exported: InMemorySpanExporter
) -> None:
    integration = INTEGRATIONS[4]

    class Fake(_Fake):
        calls: list[dict[str, Any]] = []
        instrumented = False

    _install(monkeypatch, integration.module, integration.attribute, Fake)

    assert observe.init(api_key=RUNTIME_KEY, base_url=BASE_URL) is True
    assert len(Fake.calls) == 1


@pytest.mark.parametrize("integration", INTEGRATIONS, ids=lambda item: item.name)
def test_the_real_instrumentor_exists_where_we_look_for_it(integration: Any) -> None:
    module = pytest.importorskip(integration.module)
    assert hasattr(importlib.import_module(module.__name__), integration.attribute)


def test_the_real_pydantic_ai_is_switched_on_through_its_own_setting() -> None:
    pytest.importorskip("pydantic_ai")
    from opentelemetry.sdk.trace import TracerProvider
    from pydantic_ai import Agent

    assert instrument_frameworks(TracerProvider(), True).count("pydantic-ai") == 1
    Agent.instrument_all(False)
