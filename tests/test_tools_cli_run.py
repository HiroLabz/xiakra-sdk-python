"""``hiro tools run``: local runs with secrets from the environment or .env, and --remote."""

from __future__ import annotations

import json

import httpx
import pytest
import respx

from hiro_ai.tools_cli.run import EXIT_FAILED, EXIT_OK, EXIT_USAGE, run_tools
from tools_cli_support import (
    BASE,
    MAIN,
    PID,
    FakeIo,
    error_response,
    file_entry,
    synced,
)


def test_run_locally_passes_arguments_and_secrets_from_env_and_dotenv() -> None:
    io = FakeIo(
        {"t/main.py": MAIN, "t/.env": "API_TOKEN=from-file\nOTHER=o\n"},
        env={"HIRO_TOOL_SECRET_API_TOKEN": "from-env"},
    )
    io.run_result = {
        "ok": True,
        "result": {"n": 1},
        "logs": [{"level": "info", "message": "hello"}],
        "calls": [],
        "duration_ms": 3,
    }

    assert run_tools(["tools", "run", "--dir", "t", "--args", '{"city": "Manila"}'], io) == 0

    assert io.runs == [("t", {"city": "Manila"}, {"API_TOKEN": "from-env", "OTHER": "o"})]
    assert "standard-library-only import rule" in io.lines[0]
    assert "[info] hello" in io.output


def test_run_reads_an_args_file_and_fails_when_the_tool_fails() -> None:
    io = FakeIo({"main.py": MAIN, "args.json": '{"a": 1}'}, env={})
    io.run_result = {"ok": False, "error": {"kind": "tool_error", "message": "bad city"}}
    assert run_tools(["tools", "run", "--args-file", "args.json"], io) == EXIT_FAILED
    assert io.runs[0][1] == {"a": 1}
    assert "Failed (tool_error): bad city" in io.output


@pytest.mark.parametrize("value", ["{nope", "[1, 2]"])
def test_run_refuses_arguments_that_are_not_a_json_object(value: str) -> None:
    io = FakeIo({"main.py": MAIN})
    assert run_tools(["tools", "run", "--args", value], io) == EXIT_USAGE
    assert io.runs == []


@respx.mock
def test_run_remote_pushes_then_runs_on_hiro() -> None:
    io = synced({"main.py": MAIN})
    io.files["main.py"] = "edited\n"
    changed = [{**file_entry("main.py", "edited\n", 5), "change": "updated", "size_bytes": 7}]
    push = respx.post(f"{BASE}/projects/{PID}/push").mock(
        return_value=httpx.Response(200, json={"revision": 5, "changed": changed})
    )
    test = respx.post(f"{BASE}/projects/{PID}/test").mock(
        return_value=httpx.Response(
            200,
            json={
                "ok": True,
                "result": "ok",
                "logs": [],
                "calls": [{"seq": 1, "method": "GET", "url": "https://h.test", "status": 200}],
                "duration_ms": 50,
                "timed_out": False,
            },
        )
    )

    assert run_tools(["tools", "run", "--remote", "--args", '{"q": "x"}'], io) == EXIT_OK

    assert push.call_count == 1
    assert json.loads(test.calls[0].request.content) == {"arguments": {"q": "x"}}
    assert "1. GET https://h.test -> 200" in io.output
    assert io.runs == []


@respx.mock
def test_run_remote_shows_manifest_issues_from_the_server() -> None:
    io = synced({"main.py": MAIN})
    issues = [{"path": "main.py", "line": 2, "column": 1, "message": "requests is not allowed."}]
    respx.post(f"{BASE}/projects/{PID}/test").mock(
        return_value=error_response(
            422, "dev_manifest_invalid", "Fix these first.", {"issues": issues}
        )
    )
    assert run_tools(["tools", "run", "--remote"], io) == EXIT_FAILED
    assert "  main.py:2:1: requests is not allowed." in io.output
