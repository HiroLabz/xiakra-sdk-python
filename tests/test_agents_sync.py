"""``hiro agents sync``, and the ``hiro.agents.json`` tracking ``export`` and ``deploy`` write."""

from __future__ import annotations

import json

import httpx
import pytest
import respx

from hiro_ai.agents_cli.manifest import MANIFEST_FILE, content_sha256
from hiro_ai.agents_cli.run import EXIT_FAILED, EXIT_OK, EXIT_USAGE, run_agents
from tools_cli_support import API, FakeIo

AGENT = "11111111-0000-4000-8000-000000000001"
OTHER = "22222222-0000-4000-8000-000000000002"
OLD = '{\n  "apiVersion": "hiro.ai/v1",\n  "kind": "Agent"\n}\n'
NEW = '{\n  "apiVersion": "hiro.ai/v1",\n  "kind": "Agent",\n  "agent": {}\n}\n'
PATH = "agents/summarizer.json"


def _exported(document: str, content_hash: str = "sha256:new", fmt: str = "json") -> dict:
    return {
        "document": document,
        "format": fmt,
        "content_hash": content_hash,
        "source": "live",
        "version": 3,
        "filename": "a.agent.json",
        "warnings": [],
    }


def _tracked(*entries: tuple[str, str, str]) -> str:
    agents = {
        path: {"agent": agent, "content_hash": "sha256:old", "sha256": content_sha256(text)}
        for path, agent, text in entries
    }
    return json.dumps({"agents": agents}, indent=2) + "\n"


def _manifest(io: FakeIo) -> dict:
    return json.loads(io.files[MANIFEST_FILE])["agents"]


@respx.mock
def test_export_to_a_file_starts_tracking_it() -> None:
    respx.get(f"{API}/v1/agents/{AGENT}/spec").mock(
        return_value=httpx.Response(200, json=_exported(OLD, "sha256:old"))
    )
    io = FakeIo()
    assert run_agents(["agents", "export", AGENT, "--format", "json", "--out", PATH], io) == EXIT_OK
    assert _manifest(io)[PATH] == {
        "agent": AGENT,
        "content_hash": "sha256:old",
        "sha256": content_sha256(OLD),
    }
    assert any("hiro agents sync" in line for line in io.lines)


@respx.mock
def test_sync_rewrites_a_file_whose_published_agent_changed() -> None:
    route = respx.get(f"{API}/v1/agents/{AGENT}/spec").mock(
        return_value=httpx.Response(200, json=_exported(NEW))
    )
    io = FakeIo(files={PATH: OLD, MANIFEST_FILE: _tracked((PATH, AGENT, OLD))})
    assert run_agents(["agents", "sync"], io) == EXIT_OK
    assert io.files[PATH] == NEW
    assert route.calls[0].request.url.params["source"] == "live"
    assert route.calls[0].request.url.params["format"] == "json"
    assert _manifest(io)[PATH]["sha256"] == content_sha256(NEW)
    assert _manifest(io)[PATH]["content_hash"] == "sha256:new"
    assert f"Updated {PATH} from v3." in io.lines


@respx.mock
def test_the_format_follows_the_file_extension() -> None:
    route = respx.get(f"{API}/v1/agents/{AGENT}/spec").mock(
        return_value=httpx.Response(200, json=_exported("kind: Agent\n", fmt="yaml"))
    )
    io = FakeIo(files={"a.agent.yml": OLD, MANIFEST_FILE: _tracked(("a.agent.yml", AGENT, OLD))})
    assert run_agents(["agents", "sync"], io) == EXIT_OK
    assert route.calls[0].request.url.params["format"] == "yaml"


@respx.mock
def test_an_unchanged_agent_leaves_the_file_alone() -> None:
    respx.get(f"{API}/v1/agents/{AGENT}/spec").mock(
        return_value=httpx.Response(200, json=_exported(OLD))
    )
    io = FakeIo(files={PATH: OLD, MANIFEST_FILE: _tracked((PATH, AGENT, OLD))})
    assert run_agents(["agents", "sync"], io) == EXIT_OK
    assert io.files[PATH] == OLD
    assert f"{PATH} is up to date (v3)." in io.lines


@respx.mock
def test_a_file_edited_locally_is_not_overwritten_without_force() -> None:
    respx.get(f"{API}/v1/agents/{AGENT}/spec").mock(
        return_value=httpx.Response(200, json=_exported(NEW))
    )
    edited = OLD.replace("Agent", "Agent ")
    io = FakeIo(files={PATH: edited, MANIFEST_FILE: _tracked((PATH, AGENT, OLD))})
    assert run_agents(["agents", "sync"], io) == EXIT_FAILED
    assert io.files[PATH] == edited
    assert any("edited since the last sync" in line for line in io.lines)

    assert run_agents(["agents", "sync", "--force"], io) == EXIT_OK
    assert io.files[PATH] == NEW


@respx.mock
def test_check_reports_drift_without_writing() -> None:
    respx.get(f"{API}/v1/agents/{AGENT}/spec").mock(
        return_value=httpx.Response(200, json=_exported(NEW))
    )
    manifest = _tracked((PATH, AGENT, OLD))
    io = FakeIo(files={PATH: OLD, MANIFEST_FILE: manifest})
    assert run_agents(["agents", "sync", "--check"], io) == EXIT_FAILED
    assert io.files[PATH] == OLD
    assert io.files[MANIFEST_FILE] == manifest
    assert f"{PATH} is behind v3. Run hiro agents sync to update it." in io.lines


@respx.mock
def test_one_failing_agent_does_not_stop_the_others() -> None:
    respx.get(f"{API}/v1/agents/{AGENT}/spec").mock(
        return_value=httpx.Response(
            404, json={"error": {"code": "not_found", "message": "This agent has no live version."}}
        )
    )
    respx.get(f"{API}/v1/agents/{OTHER}/spec").mock(
        return_value=httpx.Response(200, json=_exported(NEW))
    )
    io = FakeIo(
        files={
            PATH: OLD,
            "b.json": OLD,
            MANIFEST_FILE: _tracked((PATH, AGENT, OLD), ("b.json", OTHER, OLD)),
        }
    )
    assert run_agents(["agents", "sync"], io) == EXIT_FAILED
    assert io.files["b.json"] == NEW
    assert f"{PATH}: This agent has no live version." in io.lines


def test_sync_with_nothing_tracked_explains_how_to_start() -> None:
    io = FakeIo()
    assert run_agents(["agents", "sync"], io) == EXIT_FAILED
    assert "hiro agents export" in io.lines[-1]


def test_sync_takes_no_argument() -> None:
    io = FakeIo()
    assert run_agents(["agents", "sync", PATH], io) == EXIT_USAGE


@respx.mock
def test_a_custom_manifest_path() -> None:
    respx.get(f"{API}/v1/agents/{AGENT}/spec").mock(
        return_value=httpx.Response(200, json=_exported(NEW))
    )
    io = FakeIo(files={PATH: OLD, "config/agents.json": _tracked((PATH, AGENT, OLD))})
    assert run_agents(["agents", "sync", "--manifest", "config/agents.json"], io) == EXIT_OK
    assert io.files[PATH] == NEW
    assert MANIFEST_FILE not in io.files


@respx.mock
def test_deploy_tracks_a_new_agent_and_reuses_it_next_time() -> None:
    imported = respx.post(f"{API}/v1/agent-specs/import").mock(
        return_value=httpx.Response(201, json={"agent": {"id": AGENT, "name": "Summarizer"}})
    )
    saved = respx.put(f"{API}/v1/agents/{AGENT}/spec/draft").mock(
        return_value=httpx.Response(200, json={"content_hash": "sha256:two", "warnings": []})
    )
    io = FakeIo(files={PATH: OLD})
    assert run_agents(["agents", "deploy", PATH], io) == EXIT_OK
    assert _manifest(io)[PATH]["agent"] == AGENT
    assert _manifest(io)[PATH]["sha256"] == content_sha256(OLD)

    io.files[PATH] = NEW
    assert run_agents(["agents", "deploy", PATH], io) == EXIT_OK
    assert imported.call_count == 1
    assert saved.call_count == 1
    assert _manifest(io)[PATH] == {
        "agent": AGENT,
        "content_hash": "sha256:two",
        "sha256": content_sha256(NEW),
    }


def test_an_unreadable_manifest_is_explained() -> None:
    io = FakeIo(files={MANIFEST_FILE: "{not json"})
    assert run_agents(["agents", "sync"], io) == EXIT_FAILED
    assert MANIFEST_FILE in io.lines[-1]


@pytest.mark.parametrize("flag", ["--check", "--force"])
def test_sync_only_flags_are_refused_elsewhere(flag: str) -> None:
    io = FakeIo()
    assert run_agents(["agents", "export", AGENT, flag], io) == EXIT_USAGE


@respx.mock
@pytest.mark.parametrize(
    ("source", "label"), [("live", "the published version"), ("draft", "the draft")]
)
def test_an_export_without_a_version_number_says_which_one_it_is(source: str, label: str) -> None:
    respx.get(f"{API}/v1/agents/{AGENT}/spec").mock(
        return_value=httpx.Response(200, json={**_exported(NEW), "source": source, "version": None})
    )
    io = FakeIo(files={PATH: OLD, MANIFEST_FILE: _tracked((PATH, AGENT, OLD))})
    assert run_agents(["agents", "sync", "--source", source], io) == EXIT_OK
    assert f"Updated {PATH} from {label}." in io.lines
