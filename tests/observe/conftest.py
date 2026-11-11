"""Shared fixtures for the observe tests: a clean process and an in-memory exporter."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from hiro_ai import observe


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[None]:
    monkeypatch.delenv("HIRO_OBSERVE_KEY", raising=False)
    monkeypatch.delenv("HIRO_API_BASE", raising=False)
    monkeypatch.delenv("HIRO_OBSERVE_DISABLED", raising=False)
    monkeypatch.chdir(tmp_path)
    observe._reset_for_tests()
    yield
    observe._reset_for_tests()


@pytest.fixture
def exported(monkeypatch: pytest.MonkeyPatch) -> InMemorySpanExporter:
    memory = InMemorySpanExporter()
    monkeypatch.setattr(observe, "_exporter", lambda settings: memory)
    monkeypatch.setattr(observe, "_span_processor", lambda exporter: SimpleSpanProcessor(exporter))
    return memory
