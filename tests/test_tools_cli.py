"""``hiro tools init | pull | run | push`` against a fake filesystem and a mocked API."""

from __future__ import annotations

import json

import httpx
import pytest
import respx

from hiro_ai.cli import main
from hiro_ai.tools_cli.run import EXIT_FAILED, EXIT_OK, EXIT_USAGE, parse_args, run_tools
from hiro_ai.tools_cli.state import STATE_FILE, ProjectState, content_sha256
from tools_cli_support import (
    API,
    BASE,
    HELPER,
    MAIN,
    PID,
    FakeIo,
    error_response,
    file_entry,
    project_detail,
    state_of,
    synced,
)


@pytest.mark.parametrize(
    "argv",
    [
        ["tools"],
        ["tools", "explode"],
        ["tools", "init"],
        ["tools", "init", "a", "--project", PID],
        ["tools", "push", "extra"],
        ["tools", "pull", "--remote"],
        ["tools", "run", "--args"],
        ["tools", "run", "--args", "{}", "--args-file", "a.json"],
    ],
)
def test_bad_command_lines_are_usage_errors(argv: list[str]) -> None:
    io = FakeIo()
    assert run_tools(argv, io) == EXIT_USAGE
    assert io.lines


def test_parse_args_reads_flags() -> None:
    args = parse_args(["tools", "init", "Weather", "--template", "web_api", "--dir", "w"])
    assert (args.command, args.name, args.directory) == ("init", "Weather", "w")
    assert args.options["--template"] == "web_api"
    assert parse_args(["tools", "push", "--force"]).force is True
    assert parse_args(["tools", "run", "--remote"]).remote is True


def test_the_console_script_dispatches_tools(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["tools"]) == EXIT_USAGE
    assert "hiro tools init" in capsys.readouterr().out


@respx.mock
def test_init_creates_the_project_and_writes_files_and_state() -> None:
    created = respx.post(f"{BASE}/projects").mock(
        return_value=httpx.Response(201, json={"id": PID, "name": "Weather Tool", "revision": 1})
    )
    respx.get(f"{BASE}/projects/{PID}/files").mock(
        return_value=httpx.Response(
            200, json={"revision": 1, "files": [file_entry("main.py", MAIN, 1)]}
        )
    )
    io = FakeIo()

    code = run_tools(["tools", "init", "Weather Tool", "--template", "web_api"], io)

    assert code == EXIT_OK
    assert json.loads(created.calls[0].request.content)["template"] == "web_api"
    assert io.files["weather-tool/main.py"] == MAIN
    state = ProjectState.from_json(io.files["weather-tool/.hiro/project.json"])
    assert (state.project_id, state.base_url, state.revision) == (PID, API, 1)
    assert state.files["main.py"].sha256 == content_sha256(MAIN)
    assert io.files["weather-tool/.hiro/.gitignore"] == "*\n"
    assert ".env" in io.files["weather-tool/.gitignore"]
    assert f"http://console.test/dev-space/{PID}" in io.output


@respx.mock
def test_init_attaches_an_existing_project_and_keeps_differing_local_files() -> None:
    respx.get(f"{BASE}/projects/{PID}").mock(
        return_value=httpx.Response(200, json={"id": PID, "name": "Weather"})
    )
    listing = {
        "revision": 6,
        "files": [file_entry("main.py", MAIN, 6), file_entry("util.py", HELPER, 3)],
    }
    respx.get(f"{BASE}/projects/{PID}/files").mock(return_value=httpx.Response(200, json=listing))
    io = FakeIo({"w/util.py": "mine\n", "w/.gitignore": "keep\n"})

    assert run_tools(["tools", "init", "--project", PID, "--dir", "w"], io) == EXIT_OK

    assert io.files["w/main.py"] == MAIN
    assert io.files["w/util.py"] == "mine\n"
    assert io.files["w/.gitignore"] == "keep\n"
    assert "Kept your local util.py" in io.output


def test_init_refuses_a_folder_that_is_already_a_project_before_calling_the_api() -> None:
    io = FakeIo({"w/.hiro/project.json": "{}"})
    assert run_tools(["tools", "init", "x", "--dir", "w"], io) == EXIT_FAILED
    assert "already a Dev space folder" in io.output
    io = FakeIo({"w/main.py": "x"})
    assert run_tools(["tools", "init", "x", "--dir", "w"], io) == EXIT_FAILED


def test_a_missing_key_says_which_scope_to_create() -> None:
    io = FakeIo(env={})
    assert run_tools(["tools", "init", "x"], io) == EXIT_FAILED
    assert "devspace:write" in io.output


@respx.mock
def test_a_key_without_the_scope_prints_the_servers_403() -> None:
    respx.post(f"{BASE}/projects").mock(
        return_value=error_response(
            403, "permission_denied", "This API key needs the 'devspace:write' scope."
        )
    )
    io = FakeIo()
    assert run_tools(["tools", "init", "x"], io) == EXIT_FAILED
    assert io.lines[-1] == "This API key needs the 'devspace:write' scope."


@respx.mock
def test_push_sends_changes_with_bases_and_records_the_new_revisions() -> None:
    io = synced({"main.py": MAIN, "old.py": HELPER})
    io.files["main.py"] = MAIN + "# edited\n"
    del io.files["old.py"]
    io.files["new.py"] = "N = 1\n"
    io.files[".env"] = "API_TOKEN=abc\n"
    io.files["notes.rst"] = "local"
    changed = [
        {**file_entry("main.py", MAIN + "# edited\n", 5), "change": "updated", "size_bytes": 1},
        {**file_entry("new.py", "N = 1\n", 5), "change": "added", "size_bytes": 1},
        {"path": "old.py", "change": "deleted", "revision": 5, "sha256": None, "size_bytes": 0},
    ]
    push = respx.post(f"{BASE}/projects/{PID}/push").mock(
        return_value=httpx.Response(200, json={"revision": 5, "changed": changed})
    )
    respx.get(f"{BASE}/projects/{PID}").mock(return_value=project_detail())

    assert run_tools(["tools", "push"], io) == EXIT_OK

    body = json.loads(push.calls[0].request.content)
    assert [(f["path"], f["base_revision"]) for f in body["files"]] == [
        ("main.py", 2),
        ("new.py", None),
    ]
    assert body["delete"] == [{"path": "old.py", "base_revision": 2}]
    assert body["force"] is False
    assert ".env" not in json.dumps(body)
    state = state_of(io)
    assert state.revision == 5 and "old.py" not in state.files
    assert state.files["new.py"].revision == 5
    assert "Stays on this machine" in io.output and "notes.rst" in io.output
    assert f"http://console.test/dev-space/{PID}" in io.lines[-1]


@respx.mock
def test_push_reports_every_conflict_and_changes_nothing() -> None:
    io = synced({"main.py": MAIN})
    io.files["main.py"] = "edited\n"
    before = io.files[STATE_FILE]
    conflicts = [{"path": "main.py", "current_revision": 9, "current_sha256": "ab"}]
    respx.post(f"{BASE}/projects/{PID}/push").mock(
        return_value=error_response(409, "dev_push_conflict", "Changed.", {"conflicts": conflicts})
    )

    assert run_tools(["tools", "push"], io) == EXIT_FAILED

    assert "  main.py: changed on the server (now at revision 9)" in io.lines
    assert io.lines[-1] == "Nothing was pushed. Run hiro tools pull, merge, then push again."
    assert io.files[STATE_FILE] == before
    assert io.files["main.py"] == "edited\n"


@respx.mock
def test_push_force_overrides_and_nothing_to_push_sends_nothing() -> None:
    push = respx.post(f"{BASE}/projects/{PID}/push").mock(
        return_value=httpx.Response(200, json={"revision": 5, "changed": []})
    )
    respx.get(f"{BASE}/projects/{PID}").mock(
        return_value=project_detail([{"path": "main.py", "line": 1, "message": "No @tool."}])
    )
    io = synced({"main.py": MAIN})
    assert run_tools(["tools", "push"], io) == EXIT_OK
    assert push.call_count == 0 and "Nothing to push" in io.output

    io.files["main.py"] = "x\n"
    assert run_tools(["tools", "push", "--force"], io) == EXIT_OK
    assert json.loads(push.calls[0].request.content)["force"] is True
    assert "  main.py:1: No @tool." in io.lines


def test_commands_outside_a_project_folder_say_so() -> None:
    for command in ("push", "pull"):
        io = FakeIo()
        assert run_tools(["tools", command], io) == EXIT_FAILED
        assert "Run hiro tools init first" in io.output


def test_a_corrupt_state_file_is_reported() -> None:
    io = FakeIo({STATE_FILE: "not json"})
    assert run_tools(["tools", "push"], io) == EXIT_FAILED
    assert "unreadable" in io.output


@respx.mock
def test_pull_writes_and_deletes_server_changes_and_advances_the_state() -> None:
    io = synced({"main.py": MAIN, "gone.py": HELPER}, revision=4)
    changes = [
        {**file_entry("main.py", "new\n", 7), "change": "updated", "size_bytes": 4},
        {"path": "gone.py", "change": "deleted", "revision": 6, "sha256": None, "size_bytes": 0},
        {**file_entry("lib/a.py", "A\n", 5), "change": "added", "size_bytes": 2},
    ]
    route = respx.get(f"{BASE}/projects/{PID}/changes").mock(
        return_value=httpx.Response(200, json={"revision": 7, "changes": changes})
    )

    assert run_tools(["tools", "pull"], io) == EXIT_OK

    assert route.calls[0].request.url.params["since"] == "4"
    assert io.files["main.py"] == "new\n" and io.files["lib/a.py"] == "A\n"
    assert "gone.py" not in io.files
    state = state_of(io)
    assert state.revision == 7 and set(state.files) == {"main.py", "lib/a.py"}
    assert "2 written, 1 deleted" in io.output


@respx.mock
def test_pull_refuses_to_overwrite_local_edits_unless_forced() -> None:
    io = synced({"main.py": MAIN})
    io.files["main.py"] = "my edit\n"
    changes = [{**file_entry("main.py", "theirs\n", 7), "change": "updated", "size_bytes": 7}]
    respx.get(f"{BASE}/projects/{PID}/changes").mock(
        return_value=httpx.Response(200, json={"revision": 7, "changes": changes})
    )

    assert run_tools(["tools", "pull"], io) == EXIT_FAILED
    assert io.files["main.py"] == "my edit\n" and "  main.py" in io.lines
    assert state_of(io).revision == 4

    assert run_tools(["tools", "pull", "--force"], io) == EXIT_OK
    assert io.files["main.py"] == "theirs\n" and state_of(io).revision == 7


@respx.mock
def test_pull_with_nothing_new_says_up_to_date() -> None:
    respx.get(f"{BASE}/projects/{PID}/changes").mock(
        return_value=httpx.Response(200, json={"revision": 4, "changes": []})
    )
    io = synced({"main.py": MAIN})
    assert run_tools(["tools", "pull"], io) == EXIT_OK
    assert io.lines == ["Already up to date at revision 4."]
