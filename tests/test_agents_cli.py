"""``hiro agents export | import | validate`` against a fake filesystem and a mocked API."""

from __future__ import annotations

import json

import httpx
import pytest
import respx

from hiro_ai.agents_cli.run import EXIT_FAILED, EXIT_OK, EXIT_USAGE, run_agents
from hiro_ai.cli import main
from tools_cli_support import API, FakeIo

AGENT = "11111111-0000-4000-8000-000000000001"
DOCUMENT = "apiVersion: hiro.ai/v1\nkind: Agent\n"
EXPORTED = {
    "document": DOCUMENT,
    "format": "yaml",
    "content_hash": "sha256:abc",
    "source": "draft",
    "version": None,
    "filename": "a.agent.yaml",
    "warnings": [],
}
SEALED = {
    "error": {
        "code": "agent_sealed",
        "message": "This agent came from the Marketplace, so it can't be exported.",
        "details": {"kind": "agent"},
    }
}


@pytest.mark.parametrize(
    "argv",
    [
        ["agents"],
        ["agents", "explode"],
        ["agents", "export"],
        ["agents", "export", AGENT, "--format", "xml"],
        ["agents", "import", "a.yaml", "--format", "json"],
        ["agents", "validate", "a", "b"],
    ],
)
def test_bad_command_lines_print_usage(argv: list[str]) -> None:
    io = FakeIo()
    assert run_agents(argv, io) == EXIT_USAGE
    assert "hiro agents" in io.lines[-1]


def test_a_missing_key_is_explained() -> None:
    io = FakeIo(env={})
    assert run_agents(["agents", "validate", "a.yaml"], io) == EXIT_FAILED
    assert "HIRO_API_KEY" in io.lines[0]


@respx.mock(assert_all_mocked=True)
def test_a_key_without_a_host_is_refused_and_sends_nothing() -> None:
    io = FakeIo(env={"HIRO_API_KEY": "hiro_sk_secret"})
    assert run_agents(["agents", "validate", "a.yaml"], io) == EXIT_FAILED
    assert "HIRO_API_BASE" in io.lines[0]
    assert "hiro_sk_secret" not in "".join(io.lines)
    assert not respx.calls


@respx.mock
def test_a_refused_import_names_the_field() -> None:
    respx.post(f"{API}/v1/agent-specs/import").mock(
        return_value=httpx.Response(
            422,
            json={
                "error": {
                    "code": "agent_spec_rejected",
                    "message": "Name must start with a letter.",
                    "details": {
                        "findings": [{"path": "metadata.name", "reason": "Name must start."}]
                    },
                }
            },
        )
    )
    io = FakeIo(files={"a.yaml": DOCUMENT})
    assert run_agents(["agents", "import", "a.yaml"], io) == EXIT_FAILED
    assert "metadata.name: Name must start." in io.lines


@respx.mock
def test_export_to_a_file_and_to_stdout() -> None:
    route = respx.get(f"{API}/v1/agents/{AGENT}/spec").mock(
        return_value=httpx.Response(200, json=EXPORTED)
    )
    io = FakeIo()
    assert run_agents(["agents", "export", AGENT, "--out", "a.agent.yaml"], io) == EXIT_OK
    assert io.files["a.agent.yaml"] == DOCUMENT
    assert "sha256:abc" in io.lines[-2]
    stdout = FakeIo()
    assert run_agents(["agents", "export", AGENT, "--format", "json"], stdout) == EXIT_OK
    assert stdout.lines[-1] == DOCUMENT.rstrip("\n")
    assert route.calls[-1].request.url.params["format"] == "json"


@respx.mock
def test_a_sealed_agent_prints_the_refusal() -> None:
    respx.get(f"{API}/v1/agents/{AGENT}/spec").mock(return_value=httpx.Response(403, json=SEALED))
    io = FakeIo()
    assert run_agents(["agents", "export", AGENT], io) == EXIT_FAILED
    assert io.lines[0] == SEALED["error"]["message"]


@respx.mock
def test_import_prints_the_agent_link_and_checklist() -> None:
    route = respx.post(f"{API}/v1/agent-specs/import").mock(
        return_value=httpx.Response(
            201,
            json={
                "agent": {"id": AGENT, "name": "Support"},
                "tools": [{"key": "lookup"}],
                "dev_projects": [],
                "skills": [],
                "checklist": [{"label": "Add the Authorization header", "detail": "On the tool."}],
                "warnings": ["A tool was bought on the Marketplace."],
            },
        )
    )
    io = FakeIo(files={"a.yaml": DOCUMENT})
    assert run_agents(["agents", "import", "a.yaml", "--no-sample-documents"], io) == EXIT_OK
    assert json.loads(route.calls[0].request.content)["include_sample_documents"] is False
    assert f"http://console.test/agents/{AGENT}" in "\n".join(io.lines)
    assert "- Add the Authorization header: On the tool." in io.lines
    assert io.lines[-1] == "A tool was bought on the Marketplace."


@respx.mock
def test_validate_prints_issues_and_findings() -> None:
    respx.post(f"{API}/v1/agent-specs/validate").mock(
        return_value=httpx.Response(
            200,
            json={
                "valid": False,
                "issues": [{"path": "metadata.name", "message": "Field required"}],
                "findings": [{"path": "agent.instructions", "reason": "Looks like a key."}],
                "warnings": [],
            },
        )
    )
    io = FakeIo(files={"a.yaml": DOCUMENT})
    assert run_agents(["agents", "validate", "a.yaml"], io) == EXIT_FAILED
    assert io.lines == [
        "metadata.name: Field required",
        "agent.instructions: Looks like a key.",
    ]


def test_main_dispatches_agents(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HIRO_API_KEY", raising=False)
    assert main(["agents", "validate", "missing.yaml"]) == EXIT_FAILED
