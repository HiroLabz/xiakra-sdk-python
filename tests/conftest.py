"""Fixtures and plumbing shared by the generator tests."""

from __future__ import annotations

import importlib.util
import os
import pathlib
import subprocess
import sys
import tempfile
from collections.abc import Iterator
from types import ModuleType
from typing import Any

import pytest

from hiro_ai.types import Manifest, ManifestAgent

AGENT_ID = "3f1a6c22-0000-4000-8000-000000000001"
SECOND_AGENT_ID = "3f1a6c22-0000-4000-8000-000000000002"
MODULE_NAME = "hiro_generated"
BASE_URL = "https://api.test"


def write_module(source: str) -> Iterator[pathlib.Path]:
    """The emitted source on disk, as the file ``hiro generate`` would have written."""
    with tempfile.TemporaryDirectory() as directory:
        path = pathlib.Path(directory) / f"{MODULE_NAME}.py"
        path.write_text(source, encoding="utf-8")
        yield path


def import_module(path: pathlib.Path) -> ModuleType:
    """Load the emitted file exactly as ``import hiro_generated`` would."""
    spec = importlib.util.spec_from_file_location(MODULE_NAME, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[MODULE_NAME] = module
    try:
        spec.loader.exec_module(module)
    finally:
        sys.modules.pop(MODULE_NAME, None)
    return module


def run_mypy(directory: pathlib.Path, *files: pathlib.Path) -> subprocess.CompletedProcess[str]:
    """Type-check the emitted module against the real SDK, in strict mode."""
    root = pathlib.Path(__file__).resolve().parents[1]
    environment = {**os.environ, "MYPYPATH": str(root / "src")}
    return subprocess.run(
        [sys.executable, "-m", "mypy", "--strict", "--no-incremental", *map(str, files)],
        capture_output=True,
        text=True,
        cwd=directory,
        env=environment,
        check=False,
    )


def run_ruff(*files: pathlib.Path) -> subprocess.CompletedProcess[str]:
    """Lint the emitted module under the SDK's own ruff configuration.

    The file lands in a temp directory where ruff would find no configuration and fall
    back to its defaults, so the project's ``pyproject.toml`` is named explicitly: the
    claim being checked is that generated code passes the settings this SDK is held to.
    """
    config = pathlib.Path(__file__).resolve().parents[1] / "pyproject.toml"
    command = [sys.executable, "-m", "ruff", "check", "--config", str(config)]
    return subprocess.run(
        [*command, *map(str, files)],
        capture_output=True,
        text=True,
        check=False,
    )


def skip_without_mypy() -> None:
    if importlib.util.find_spec("mypy") is None:  # pragma: no cover - dev extra is installed
        pytest.skip("mypy is not installed in this environment")


def skip_without_ruff() -> None:
    if importlib.util.find_spec("ruff") is None:  # pragma: no cover - dev extra is installed
        pytest.skip("ruff is not installed in this environment")


def field(name: str, kind: str = "string", **overrides: Any) -> dict[str, Any]:
    """One manifest field, with the registry's own defaults filled in."""
    return {
        "name": name,
        "type": kind,
        "required": True,
        "repeated": False,
        "enum_values": [],
        "fields": [],
        **overrides,
    }


def agent(**overrides: Any) -> ManifestAgent:
    """One manifest agent; every key the SDK reads is present."""
    base: dict[str, Any] = {
        "id": AGENT_ID,
        "slug": "support-bot",
        "name": "Support Agent",
        "description": "Answers billing questions.",
        "output_schemas": [{"name": "reply", "fields": [field("answer")]}],
        "default_output_schema": "reply",
        "tables": [],
        "subagents": [],
        "enabled_tools": [],
    }
    base.update(overrides)
    return base  # type: ignore[return-value]


def manifest(*agents: ManifestAgent) -> Manifest:
    """A whole manifest wrapping the given agents."""
    return {
        "version": 1,
        "tenant_id": "tnt_1",
        "product": "acme-app",
        "livemode": True,
        "tools": [],
        "agents": list(agents) or [agent()],
    }
