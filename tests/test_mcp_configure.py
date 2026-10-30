"""Contract for ``hiro mcp configure`` — the one command that installs Hiro into an agent.

Everything runs against a fake filesystem, so these tests never touch a real
``~/.claude.json``. That is the point of the injected IO: the files this command edits
belong to the developer, and a test that wrote to them for real would be unrunnable.
"""

from __future__ import annotations

import json
import pathlib
import tomllib

import pytest

from hiro_ai.constants import API_BASE_ENV, API_KEY_ENV
from hiro_ai.mcp.config_io import ConfigParseError, dump_toml, merge_entry, parse_json
from hiro_ai.mcp.install import (
    OUTCOME_ADDED,
    OUTCOME_FAILED,
    OUTCOME_SKIPPED,
    OUTCOME_UNCHANGED,
    OUTCOME_UPDATED,
    install_all,
    install_target,
)
from hiro_ai.mcp.run import EXIT_FAILED, EXIT_OK, EXIT_USAGE, run_mcp
from hiro_ai.mcp.spec import (
    McpServerSpec,
    MissingApiKeyError,
    mcp_url,
    resolve_spec,
)
from hiro_ai.mcp.targets import (
    HOST_TARGETS,
    KEY_BEARER_ENV,
    TARGETS_BY_KEY,
    HostTarget,
)

KEY = "hiro_sk_test_key"
BASE = "https://api.example.test"


class FakeIo:
    """A filesystem in a dict, plus a captured console and environment."""

    def __init__(self, files: dict[str, str] | None = None, env: dict[str, str] | None = None):
        self.files = dict(files or {})
        self.env = dict(env if env is not None else {API_KEY_ENV: KEY, API_BASE_ENV: BASE})
        self.lines: list[str] = []
        self.readonly: set[str] = set()

    def exists(self, path) -> bool:
        return str(path) in self.files

    def read(self, path) -> str:
        return self.files[str(path)]

    def write(self, path, text: str) -> None:
        if str(path) in self.readonly:
            raise OSError(f"permission denied: {path}")
        self.files[str(path)] = text

    def environ(self) -> dict[str, str]:
        return dict(self.env)

    def log(self, message: str) -> None:
        self.lines.append(message)

    @property
    def output(self) -> str:
        return "\n".join(self.lines)


def _target(key: str, *, detected: bool = True, path: str | None = None) -> HostTarget:
    """A real host target with detection forced, so tests do not depend on this machine.

    Every field is carried through deliberately: a helper that dropped ``embeds_secret``
    would make the synthetic Codex target claim it embeds a key, and the tests would then
    assert the wrong behaviour for the one host that differs.
    """
    base = TARGETS_BY_KEY[key]
    return HostTarget(
        key=base.key,
        display_name=base.display_name,
        config_path=(lambda: pathlib.Path(path)) if path else base.config_path,
        container_key=base.container_key,
        entry=base.entry,
        is_detected=lambda: detected,
        file_format=base.file_format,
        embeds_secret=base.embeds_secret,
        needs_env_var=base.needs_env_var,
    )


def _spec() -> McpServerSpec:
    return McpServerSpec(name="hiro", url=mcp_url(BASE), api_key=KEY)


# --- spec resolution -------------------------------------------------------------


def test_the_url_is_the_api_base_plus_the_mcp_path():
    assert mcp_url("https://api.xiakra.com") == "https://api.xiakra.com/v1/mcp"
    assert mcp_url("https://api.xiakra.com/") == "https://api.xiakra.com/v1/mcp"


def test_a_missing_key_explains_how_to_get_one_rather_than_failing_blankly():
    with pytest.raises(MissingApiKeyError) as error:
        resolve_spec({})

    assert API_KEY_ENV in str(error.value)
    assert "mcp:control:write" in str(error.value)


def test_the_key_is_read_from_the_environment_not_an_argument():
    """A key in argv lands in shell history and the process list."""
    spec = resolve_spec({API_KEY_ENV: KEY, API_BASE_ENV: BASE})

    assert spec.api_key == KEY
    assert spec.auth_headers == {"Authorization": f"Bearer {KEY}"}


# --- per-host config shapes ------------------------------------------------------


def test_claude_code_gets_an_http_entry_under_mcp_servers():
    io = FakeIo()

    result = install_target(_target("claude-code", path="/home/dev/.claude.json"), _spec(), io)

    assert result.outcome == OUTCOME_ADDED
    document = json.loads(io.files["/home/dev/.claude.json"])
    assert document["mcpServers"]["hiro"]["type"] == "http"
    assert document["mcpServers"]["hiro"]["url"] == f"{BASE}/v1/mcp"


def test_vscode_uses_servers_not_mcp_servers():
    """The one host that names the container differently; getting it wrong is silent."""
    io = FakeIo()

    install_target(_target("vscode", path="/home/dev/Code/User/mcp.json"), _spec(), io)

    document = json.loads(io.files["/home/dev/Code/User/mcp.json"])
    assert "servers" in document
    assert "mcpServers" not in document


def test_opencode_uses_the_remote_transport_and_an_explicit_enable():
    io = FakeIo()

    path = "/home/dev/.config/opencode/opencode.json"
    install_target(_target("opencode", path=path), _spec(), io)

    document = json.loads(io.files[path])
    entry = document["mcp"]["hiro"]
    assert entry["type"] == "remote"
    assert entry["enabled"] is True


def test_codex_is_written_as_toml():
    io = FakeIo()

    result = install_target(_target("codex", path="/home/dev/.codex/config.toml"), _spec(), io)

    assert result.outcome == OUTCOME_ADDED
    document = tomllib.loads(io.files["/home/dev/.codex/config.toml"])
    assert document["mcp_servers"]["hiro"]["url"] == f"{BASE}/v1/mcp"


def test_the_toml_result_admits_that_comments_were_lost():
    """The writer must not pretend the file survived unchanged."""
    io = FakeIo()

    result = install_target(_target("codex", path="/home/dev/.codex/config.toml"), _spec(), io)

    assert "comments were not preserved" in result.detail


# --- merging, not clobbering -----------------------------------------------------


def test_an_existing_unrelated_server_survives_the_write():
    io = FakeIo(
        {
            "/home/dev/.cursor/mcp.json": json.dumps(
                {"mcpServers": {"other-tool": {"url": "https://other.test/mcp"}}}
            )
        }
    )

    install_target(_target("cursor", path="/home/dev/.cursor/mcp.json"), _spec(), io)

    servers = json.loads(io.files["/home/dev/.cursor/mcp.json"])["mcpServers"]
    assert servers["other-tool"] == {"url": "https://other.test/mcp"}
    assert "hiro" in servers


def test_unrelated_top_level_settings_survive_the_write():
    """``~/.claude.json`` holds far more than MCP servers."""
    io = FakeIo(
        {"/home/dev/.claude.json": json.dumps({"theme": "dark", "projects": {"/repo": {}}})}
    )

    install_target(_target("claude-code", path="/home/dev/.claude.json"), _spec(), io)

    document = json.loads(io.files["/home/dev/.claude.json"])
    assert document["theme"] == "dark"
    assert document["projects"] == {"/repo": {}}


def test_an_existing_hiro_entry_is_replaced_and_reported_as_updated():
    io = FakeIo(
        {
            "/home/dev/.cursor/mcp.json": json.dumps(
                {"mcpServers": {"hiro": {"url": "https://stale.test/v1/mcp"}}}
            )
        }
    )

    result = install_target(_target("cursor", path="/home/dev/.cursor/mcp.json"), _spec(), io)

    assert result.outcome == OUTCOME_UPDATED
    entry = json.loads(io.files["/home/dev/.cursor/mcp.json"])["mcpServers"]["hiro"]
    assert entry["url"] == f"{BASE}/v1/mcp"


def test_re_running_writes_nothing_and_reports_unchanged():
    """Idempotent, so it is safe to put in a README as step one."""
    io = FakeIo()
    target = _target("cursor", path="/home/dev/.cursor/mcp.json")
    install_target(target, _spec(), io)
    written = io.files["/home/dev/.cursor/mcp.json"]

    result = install_target(target, _spec(), io)

    assert result.outcome == OUTCOME_UNCHANGED
    assert io.files["/home/dev/.cursor/mcp.json"] == written


# --- failure paths ---------------------------------------------------------------


def test_an_unparseable_config_is_reported_and_never_overwritten():
    io = FakeIo({"/home/dev/.cursor/mcp.json": "{ this is not json"})

    result = install_target(_target("cursor", path="/home/dev/.cursor/mcp.json"), _spec(), io)

    assert result.outcome == OUTCOME_FAILED
    assert io.files["/home/dev/.cursor/mcp.json"] == "{ this is not json"


def test_a_json_array_is_refused_rather_than_replaced():
    io = FakeIo({"/home/dev/.cursor/mcp.json": "[]"})

    result = install_target(_target("cursor", path="/home/dev/.cursor/mcp.json"), _spec(), io)

    assert result.outcome == OUTCOME_FAILED


def test_an_unwritable_file_is_a_failure_not_a_crash():
    io = FakeIo()
    io.readonly.add("/home/dev/.cursor/mcp.json")

    result = install_target(_target("cursor", path="/home/dev/.cursor/mcp.json"), _spec(), io)

    assert result.outcome == OUTCOME_FAILED


def test_an_absent_tool_is_skipped_not_failed():
    io = FakeIo()

    result = install_target(_target("cursor", detected=False), _spec(), io)

    assert result.outcome == OUTCOME_SKIPPED
    assert io.files == {}


def test_an_empty_config_file_is_treated_as_empty_not_broken():
    io = FakeIo({"/home/dev/.cursor/mcp.json": "\n  \n"})

    result = install_target(_target("cursor", path="/home/dev/.cursor/mcp.json"), _spec(), io)

    assert result.outcome == OUTCOME_ADDED


# --- the command ----------------------------------------------------------------


def test_configure_reports_every_target_and_warns_about_the_secret(monkeypatch):
    io = FakeIo()
    targets = (_target("cursor", path="/home/dev/.cursor/mcp.json"),)
    monkeypatch.setattr(
        "hiro_ai.mcp.run.install_all",
        lambda spec, io_, **_: install_all(spec, io_, targets),
    )

    assert run_mcp(["mcp", "configure"], io) == EXIT_OK
    assert "/home/dev/.cursor/mcp.json" in io.output
    assert "do not commit" in io.output
    assert "Restart your coding agent" in io.output


def test_configure_fails_without_a_key_and_says_what_to_set():
    io = FakeIo(env={})

    assert run_mcp(["mcp", "configure"], io) == EXIT_FAILED
    assert API_KEY_ENV in io.output


def test_configure_fails_when_no_coding_agent_is_detected(monkeypatch):
    io = FakeIo()
    monkeypatch.setattr(
        "hiro_ai.mcp.run.install_all",
        lambda spec, io_, **_: install_all(spec, io_, (_target("cursor", detected=False),)),
    )

    assert run_mcp(["mcp", "configure"], io) == EXIT_FAILED
    assert "No supported coding agent" in io.output


def test_status_never_prints_the_key():
    """It is the command whose output people paste into issues."""
    io = FakeIo()

    assert run_mcp(["mcp", "status"], io) == EXIT_OK
    assert KEY not in io.output


def test_an_unknown_subcommand_prints_usage():
    io = FakeIo()

    assert run_mcp(["mcp", "wat"], io) == EXIT_USAGE
    assert "usage: hiro mcp" in io.output


def test_mcp_with_no_subcommand_prints_usage():
    io = FakeIo()

    assert run_mcp(["mcp"], io) == EXIT_USAGE


# --- invariants across every target ---------------------------------------------


@pytest.mark.parametrize("target", HOST_TARGETS, ids=lambda t: t.key)
def test_every_target_can_actually_authenticate(target):
    """A registration without usable auth connects and then 401s on every call.

    Two styles, and the difference is not cosmetic. Most hosts take an inline
    ``Authorization`` header. Codex takes only ``bearer_token_env_var`` — writing headers
    there produced a server ``codex mcp list`` reported as ``Auth: Unsupported``: registered,
    unauthenticated, useless. This test asserts each target uses the style it declares.
    """
    entry = target.entry(_spec())

    assert entry["url"] == f"{BASE}/v1/mcp"
    if target.embeds_secret:
        assert entry["headers"]["Authorization"] == f"Bearer {KEY}", target.key
        assert target.needs_env_var is None, (
            f"{target.key} embeds the secret, so it must not also require an env var"
        )
    else:
        assert KEY not in json.dumps(entry), (
            f"{target.key} declares it does not embed the secret, but the key is in its entry"
        )
        assert entry[KEY_BEARER_ENV] == target.needs_env_var == API_KEY_ENV, target.key


def test_codex_uses_the_shape_codex_itself_writes():
    """Pinned against the real CLI: `codex mcp add --url … --bearer-token-env-var HIRO_API_KEY`
    writes exactly ``{url, bearer_token_env_var}`` and then reports ``Auth: Bearer token``."""
    entry = TARGETS_BY_KEY["codex"].entry(_spec())

    assert entry == {"url": f"{BASE}/v1/mcp", "bearer_token_env_var": "HIRO_API_KEY"}


def test_codex_is_not_named_in_the_secret_warning():
    """Its config holds no key, and a warning about a file that is safe teaches people to
    ignore warnings about files that are not."""
    io = FakeIo()
    target = _target("codex", path="/home/dev/.codex/config.toml")

    result = install_target(target, _spec(), io)

    written = io.files["/home/dev/.codex/config.toml"]
    assert result.changed is True
    assert result.wrote_secret is False
    assert KEY not in written, "the key VALUE must not reach the file"
    assert "HIRO_API_KEY" in written, "the variable NAME must, or Codex reads nothing"


def test_configure_tells_you_to_export_the_variable(monkeypatch):
    """Registered but inert is the failure mode this line prevents."""
    io = FakeIo()
    targets = (_target("codex", path="/home/dev/.codex/config.toml"),)
    monkeypatch.setattr(
        "hiro_ai.mcp.run.install_all",
        lambda spec, io_, **_: install_all(spec, io_, targets),
    )

    assert run_mcp(["mcp", "configure"], io) == EXIT_OK
    assert "$HIRO_API_KEY" in io.output
    assert "unauthenticated" in io.output
    assert "do not commit" not in io.output, "no file received a secret, so no warning is due"


@pytest.mark.parametrize("target", HOST_TARGETS, ids=lambda t: t.key)
def test_every_target_has_a_distinct_config_path(target):
    others = [other.config_path() for other in HOST_TARGETS if other.key != target.key]

    assert target.config_path() not in others


# --- the config primitives ------------------------------------------------------


def test_merge_entry_reports_whether_it_replaced_something():
    fresh, replaced = merge_entry({}, "mcpServers", "hiro", {"url": "u"})
    again, replaced_again = merge_entry(fresh, "mcpServers", "hiro", {"url": "v"})

    assert replaced is False
    assert replaced_again is True
    assert again["mcpServers"]["hiro"] == {"url": "v"}


def test_merge_entry_replaces_a_non_object_container():
    """A malformed container must not make the merge raise."""
    document, _ = merge_entry({"mcpServers": "nonsense"}, "mcpServers", "hiro", {"url": "u"})

    assert document["mcpServers"] == {"hiro": {"url": "u"}}


def test_parse_json_names_the_file_in_its_error():
    with pytest.raises(ConfigParseError) as error:
        parse_json("{oops", "/home/dev/.cursor/mcp.json")

    assert "/home/dev/.cursor/mcp.json" in str(error.value)


def test_dumped_toml_round_trips_through_the_parser():
    document = {"model": "gpt-5", "mcp_servers": {"hiro": {"url": "u", "headers": {"A": "b"}}}}

    assert tomllib.loads(dump_toml(document)) == document


# --- TOML fidelity: the writer must never silently alter what it did not touch --------


def test_an_existing_toml_array_survives_the_write():
    """Regression: the first writer stringified any list.

    A real Codex config carries arrays, so ``notify = ["say", "done"]`` became the *string*
    ``"['say', 'done']"`` — corrupting a file we were only asked to add one entry to.
    """
    io = FakeIo(
        {"/home/dev/.codex/config.toml": 'model = "gpt-5"\nnotify = ["say", "done"]\n'}
    )

    result = install_target(_target("codex", path="/home/dev/.codex/config.toml"), _spec(), io)

    assert result.outcome == OUTCOME_ADDED
    document = tomllib.loads(io.files["/home/dev/.codex/config.toml"])
    assert document["notify"] == ["say", "done"]
    assert document["model"] == "gpt-5"


def test_nested_toml_arrays_are_refused_rather_than_mangled():
    """An array of tables needs [[section]] syntax; guessing would rewrite the file."""
    io = FakeIo({"/home/dev/.codex/config.toml": "[[profiles]]\nname = \"a\"\n"})

    result = install_target(_target("codex", path="/home/dev/.codex/config.toml"), _spec(), io)

    assert result.outcome == OUTCOME_FAILED
    assert io.files["/home/dev/.codex/config.toml"] == '[[profiles]]\nname = "a"\n'


def test_dump_toml_round_trips_arrays_and_nested_tables():
    document = {
        "model": "gpt-5",
        "notify": ["say", "done"],
        "retries": 3,
        "verbose": True,
        "mcp_servers": {"hiro": {"url": "u", "headers": {"A": "b"}}},
    }

    assert tomllib.loads(dump_toml(document)) == document


def test_dump_toml_refuses_a_value_it_cannot_reproduce():
    with pytest.raises(ConfigParseError):
        dump_toml({"weird": {"nested": [[1, 2]]}}, "/home/dev/.codex/config.toml")


def test_status_does_not_report_configured_for_another_tools_server():
    """The substring check said "configured" whenever the word `mcp` appeared.

    This is the command someone runs when it is NOT working, so a false healthy reading is
    worse than no reading at all.
    """
    io = FakeIo(
        {
            "/home/dev/.cursor/mcp.json": json.dumps(
                {"mcpServers": {"some-other-tool": {"url": "https://elsewhere.test/mcp"}}}
            )
        }
    )
    monkey = _target("cursor", path="/home/dev/.cursor/mcp.json")

    from hiro_ai.mcp.run import _registration_state

    assert _registration_state(monkey, pathlib.Path("/home/dev/.cursor/mcp.json"), io) == (
        "detected, Hiro not registered"
    )


def test_status_reports_configured_with_the_url_when_hiro_is_present():
    io = FakeIo()
    target = _target("cursor", path="/home/dev/.cursor/mcp.json")
    install_target(target, _spec(), io)

    from hiro_ai.mcp.run import _registration_state

    state = _registration_state(target, pathlib.Path("/home/dev/.cursor/mcp.json"), io)

    assert state == f"configured ({BASE}/v1/mcp)"
    assert KEY not in state, "status must never surface the key"


def test_status_says_so_when_the_config_does_not_parse():
    io = FakeIo({"/home/dev/.cursor/mcp.json": "{ broken"})
    target = _target("cursor", path="/home/dev/.cursor/mcp.json")

    from hiro_ai.mcp.run import _registration_state

    assert "does not parse" in _registration_state(
        target, pathlib.Path("/home/dev/.cursor/mcp.json"), io
    )
