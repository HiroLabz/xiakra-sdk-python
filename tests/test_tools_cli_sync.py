"""The rules behind ``hiro tools``: state file, push and pull planning, secrets, output."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import pytest

from hiro_ai.cli import ProcessIo
from hiro_ai.errors import HiroError
from hiro_ai.tools_cli.output import console_link, console_url, error_lines, run_lines
from hiro_ai.tools_cli.state import FileState, ProjectState, StateError, content_sha256
from hiro_ai.tools_cli.sync import (
    apply_push,
    conflict_lines,
    is_project_path,
    local_secrets,
    parse_dotenv,
    plan_pull,
    plan_push,
    split_paths,
)

MAIN = "print('hi')\n"


def _state(**files: str) -> ProjectState:
    state = ProjectState("p1", "https://api.test", 5)
    for index, (name, content) in enumerate(sorted(files.items()), start=1):
        state.record(name.replace("__", "."), index, content_sha256(content))
    return state


def test_the_state_file_round_trips() -> None:
    state = _state(main__py=MAIN)
    again = ProjectState.from_json(state.to_json())
    assert again == state
    assert again.files["main.py"] == FileState(1, content_sha256(MAIN))


@pytest.mark.parametrize("text", ["", "[]", '{"project_id": "p"}', '{"files": 3}'])
def test_a_broken_state_file_is_refused_with_a_way_out(text: str) -> None:
    with pytest.raises(StateError, match="hiro tools init --project"):
        ProjectState.from_json(text)


def test_the_digest_matches_the_servers_utf8_sha256() -> None:
    assert content_sha256("é") == hashlib.sha256("é".encode()).hexdigest()


@pytest.mark.parametrize(
    ("path", "kept"),
    [
        ("main.py", True),
        ("lib/util.py", True),
        ("README.md", True),
        ("data/config.json", True),
        (".env", False),
        (".hiro/project.json", False),
        ("__pycache__/main.cpython-312.pyc", False),
        ("venv/lib/x.py", False),
        ("notes.rst", False),
        ("a/b/c/d/e.py", False),
        ("-bad.py", False),
    ],
)
def test_only_paths_the_server_accepts_are_synced(path: str, kept: bool) -> None:
    assert is_project_path(path) is kept


def test_hidden_files_are_not_even_mentioned_but_odd_visible_ones_are() -> None:
    kept, skipped = split_paths(["main.py", ".env", ".hiro/project.json", "notes.rst"])
    assert (kept, skipped) == (["main.py"], ["notes.rst"])


def test_push_sends_changed_and_new_files_with_bases_and_deletes_removed_ones() -> None:
    state = _state(main__py=MAIN, helper__py="x = 1\n", gone__py="y = 2\n")
    local = {"main.py": MAIN, "helper.py": "x = 2\n", "new.py": "z = 3\n"}

    plan = plan_push(local, state)

    assert plan.files == [
        {
            "path": "helper.py",
            "content": "x = 2\n",
            "base_revision": state.files["helper.py"].revision,
        },
        {"path": "new.py", "content": "z = 3\n", "base_revision": None},
    ]
    assert plan.delete == [{"path": "gone.py", "base_revision": state.files["gone.py"].revision}]
    assert plan_push({"main.py": MAIN}, _state(main__py=MAIN)).empty


def test_a_push_advances_the_revision_only_when_nobody_else_wrote_in_between() -> None:
    changed = [{"path": "a.py", "change": "added", "revision": 6, "sha256": "s", "size_bytes": 1}]
    alone = _state()
    apply_push(alone, {"revision": 6, "changed": changed})
    assert alone.revision == 6 and alone.files["a.py"] == FileState(6, "s")

    raced = _state()
    apply_push(raced, {"revision": 9, "changed": [dict(changed[0], revision=9)]})
    assert raced.revision == 5 and raced.files["a.py"].revision == 9


def _change(path: str, content: str | None, change: str = "updated") -> dict[str, object]:
    return {"path": path, "change": change, "revision": 8, "content": content}


def test_pull_writes_server_changes_to_untouched_files_and_blocks_local_edits() -> None:
    state = _state(main__py=MAIN, edited__py="a\n", gone__py="b\n")
    changes = [
        _change("main.py", "new main\n"),
        _change("edited.py", "server\n"),
        _change("gone.py", None, "deleted"),
        _change("fresh.py", "c\n", "added"),
    ]
    local = {"main.py": MAIN, "edited.py": "mine\n", "gone.py": "b\n", "fresh.py": None}

    plan = plan_pull(changes, local, state)

    assert plan.writes == {"main.py": "new main\n", "fresh.py": "c\n"}
    assert plan.deletes == ["gone.py"]
    assert plan.blocked == ["edited.py"]
    forced = plan_pull(changes, local, state, force=True)
    assert forced.blocked == [] and forced.writes["edited.py"] == "server\n"


def test_pulling_your_own_change_is_never_a_conflict() -> None:
    state = _state(main__py=MAIN)
    plan = plan_pull([_change("main.py", "mine\n")], {"main.py": "mine\n"}, state)
    assert plan.blocked == [] and plan.writes == {"main.py": "mine\n"}


def test_a_local_file_the_server_deleted_blocks_when_edited() -> None:
    state = _state(main__py=MAIN)
    plan = plan_pull([_change("main.py", None, "deleted")], {"main.py": "edited\n"}, state)
    assert plan.blocked == ["main.py"]


def test_conflict_lines_name_every_path_and_what_happened() -> None:
    details = {
        "conflicts": [
            {"path": "main.py", "current_revision": 12, "current_sha256": "x"},
            {"path": "old.py", "current_revision": None, "current_sha256": None},
        ]
    }
    assert conflict_lines(details) == [
        "  main.py: changed on the server (now at revision 12)",
        "  old.py: was deleted on the server",
    ]
    assert conflict_lines({"path": "a.py", "current_revision": 2}) == [
        "  a.py: changed on the server (now at revision 2)"
    ]


def test_dotenv_parsing_and_the_environment_winning() -> None:
    dotenv = parse_dotenv(
        "# local only\nexport WEATHER_KEY='abc=1'\nHIRO_TOOL_SECRET_OTHER=\"x\"\n\nnot a line\n"
    )
    assert dotenv == {"WEATHER_KEY": "abc=1", "HIRO_TOOL_SECRET_OTHER": "x"}
    environ = {"HIRO_TOOL_SECRET_WEATHER_KEY": "from-env", "PATH": "/bin", "HIRO_TOOL_SECRET_": "z"}
    assert local_secrets(environ, dotenv) == {"WEATHER_KEY": "from-env", "OTHER": "x"}


def test_console_link_prefers_the_setting_then_derives_from_the_api_host() -> None:
    assert (
        console_url({"HIRO_CONSOLE_URL": "http://localhost:3001/"}, "x") == "http://localhost:3001"
    )
    assert console_url({}, "https://api.xiakra.com") == "https://console.xiakra.com"
    assert console_url({}, "http://127.0.0.1:8001") == "https://console.hiro.ai"
    assert (
        console_link({}, "https://api.acme.test", "p1") == "https://console.acme.test/dev-space/p1"
    )


def test_error_lines_carry_issues_and_conflicts() -> None:
    issues = {"issues": [{"path": "main.py", "line": 3, "column": 1, "message": "No requests."}]}
    error = HiroError(422, "dev_manifest_invalid", "Fix main.py.", details=issues)
    assert error_lines(error) == ["Fix main.py.", "  main.py:3:1: No requests."]


def test_run_lines_show_the_result_logs_and_calls() -> None:
    result = {
        "ok": True,
        "result": {"temp": 31},
        "logs": [{"level": "info", "message": "got 10 bytes"}],
        "calls": [
            {"seq": 1, "method": "GET", "url": "https://a.test/x", "status": 200, "duration_ms": 4}
        ],
        "duration_ms": 9,
    }
    text = "\n".join(run_lines(result))
    assert '"temp": 31' in text
    assert "[info] got 10 bytes" in text
    assert "1. GET https://a.test/x -> 200 in 4 ms" in text
    failed = run_lines({"ok": False, "error": {"kind": "tool_error", "message": "nope"}})
    assert failed[0] == "Failed (tool_error): nope"


def test_process_io_lists_project_files_and_skips_hidden_and_tool_folders(tmp_path: Path) -> None:
    for name in ("main.py", "lib/a.py", ".env", ".hiro/project.json", "__pycache__/m.pyc"):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text("x", encoding="utf-8")
    assert ProcessIo().list_files(tmp_path) == [".env", "main.py", "lib/a.py"]
    ProcessIo().remove(tmp_path / "main.py")
    ProcessIo().remove(tmp_path / "main.py")
    assert not (tmp_path / "main.py").exists()


def test_process_io_runs_locally_with_secrets_only_for_that_run(tmp_path: Path) -> None:
    (tmp_path / "main.py").write_text(
        "import os\n"
        "from hiro_ai.tools import Context, tool\n\n"
        "@tool(secrets=['API_TOKEN'])\n"
        "def peek(ctx: Context) -> str:\n"
        "    return os.environ.get('HIRO_TOOL_SECRET_API_TOKEN', '')\n",
        encoding="utf-8",
    )
    assert "HIRO_TOOL_SECRET_API_TOKEN" not in os.environ

    result = ProcessIo().run_local(str(tmp_path), {}, {"API_TOKEN": "t0k"})

    assert result["ok"] is True and result["result"] == "t0k"
    assert "HIRO_TOOL_SECRET_API_TOKEN" not in os.environ
